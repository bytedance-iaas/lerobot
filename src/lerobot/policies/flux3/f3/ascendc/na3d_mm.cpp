// Neighborhood attention for flux3's video VAE, as one MIX kernel on dav-3510.
// Verified 2026-11-25 on (1,2,7,128,1,64) = 28 items, one per AIC pair:
//   final output  max err 4.47e-03   mean 3.98e-04   nan 0
//   softmax wt    1.95e-03 (bf16 storage, ~1 ulp)    den 6.68e-06
//   QK 7.63e-06   PV single slice 3.81e-06           rmax 7.15e-07   Brcb 4.77e-07
// Two runs of one binary are bit-identical, so the earlier race is gone.
//
// Five real bugs got it here, and every one was an API semantic I had invented rather
// than read:
//   1. SetTensorB's transpose is its RUNTIME argument; the template parameter alone
//      does nothing (matmul.h:129).
//   2. AIC<->AIV is a 2:1 barrier: an AIV->AIC Wait needs BOTH sub-blocks to Set.
//   3. A UB->GM store needs V_MTE3 BEFORE the copy and MTE3_V after; only the second
//      half was present, so data was copied out before the vector op produced it. This
//      one also broke every dump, which sentenced three working reduce APIs to death.
//   4. Event ids must come from GetTPipePtr()->FetchEventID(HardEvent::X); sharing id 0
//      across four event types lets a Wait consume another type's Set.
//   5. SetOrgShape's five arguments are orgM, B's N extent, A's K size, B's K size, and
//      C's N "only when B's N and C's N differ" (matmul.h:89-103). Three were wrong for
//      PV, and QK never exposed it because there B's N and C's N are both STRIP.
//
// Still open: subcore 1 idles, so the protocol is asymmetric and half the vector
// throughput is unused. Per the flag-protocol notes, no performance number may be
// reported until both sub-blocks participate.
// 5x5x5 neighborhood attention for FLUX3's VAE, causal in time, on Ascend 950PR.
//
// The point of writing this in C rather than Triton is the strip crop: a tile of
// TILE_M queries needs only TILE_M + (KS-1) = 68 key columns, rounded to 80 for the
// BF16 fractal, where Triton must take a power of two and so reads all 128. The
// measured PipeUtilization says that is what to attack -- aic_mte2_ratio 0.525 is the
// highest occupancy in the Triton kernel, above aic_mac_ratio 0.463 and
// aiv_vec_ratio 0.639 -- and cropping 128 to 80 scales MTE2, MAC, MTE1 and fixpipe all
// by 0.625 together.
//
// Both matmuls go through matmul::Matmul, not hand-written Mmad. Owning the fractal
// layout, the transpose convention and the L0C accumulation by hand produced a PV that
// matched none of three candidate products; the high-level API got it right first try.
// The strided operands are expressed with SetOrgShape, so nothing is copied to make it
// contiguous.
//
// Phases per work item, three rendezvous:
//   AIC  QK, 25 slices  -> scores in GM
//   AIV  softmax        -> BF16 weights + denominators in GM
//   AIC  PV, 25 slices accumulated by enAtomic
//   AIV  divide by the denominator, cast, store
#include "kernel_operator.h"
#define ASCENDC_CUBE_ONLY
#include "lib/matmul_intf.h"

using namespace AscendC;

namespace na3d {

constexpr uint32_t D = 64;         // head_dim
constexpr uint32_t KS = 5;         // window per axis
constexpr uint32_t SLICES = 25;    // KS (time) * KS (height)
// TM is a build knob so the M dimension can be measured too. Efficiency was measured
// to rise monotonically with the per-call N (43.7 -> 73.1 -> 97.5 TFLOP/s at N =
// 80 / 128 / 512), and Triton reaches 119.6 at M=128/N=128 -- so M is the one axis
// never tested. PH=1 is the right place to test it: the vector side returns
// immediately there, so the UB budget (which cannot hold M=128) does not apply.
constexpr uint32_t TILE_M = TM;    // queries per work item
// NV exists so the per-call work can be varied without changing the call count:
// PH=1 issues 23040 * 25 = 576,000 one-tile Matmul calls either way, and at NV=80
// each call's arithmetic floor is 1.96 ns against a measured 15.0 ns, i.e. 87%
// looks like fixed per-call cost. Raising NV to 128 makes each call 1.6x the work;
// if the time barely moves, that reading is right and the lever is fewer, larger
// calls rather than anything inside one call (DB=2 already measured as a no-op).
constexpr uint32_t STRIP = NV;     // TILE_M + (KS-1) = 68, up to a 16-wide fractal

// The column chunk the vector side works in. This is UB algebra, not taste: the fixed
// buffers (rmax/rsum/bc, outf/obf, red) take 94,208 of the 192 KB, which leaves 102,400
// for mask+tile+weights -- and those three together need 10 * TILE_M * CH bytes. So
// CH <= 80 at TILE_M=128, and 64 is the largest power of two under it. TILE_M=128 with
// the whole 128-wide strip in one chunk needs 252 KB and does not build.
//
// CHUNK defaults to STRIP, which makes the chunk loop run exactly once and the whole
// refactor a no-op -- that is the point. The old kernel must reproduce bit for bit at
// CHUNK=STRIP before CHUNK=64 is allowed to mean anything.
constexpr uint32_t CH  = CHUNK;
constexpr uint32_t NCH = (STRIP + CH - 1u) / CH;
static_assert(STRIP % CH == 0, "CHUNK must divide STRIP: a ragged last chunk would need its own extent");
// ---------------------------------------------------------------------------
// BANDFULL: do the softmax on the band, not on the padded rectangle.
//
// Per query row only KS=5 of the STRIP columns are in-window -- 25.6x redundancy at
// STRIP=128, 16x at 80. The rectangle path pays that redundancy on the VECTOR unit,
// which is where 58% of the kernel's time goes (38.68 ms of 66.54 at TM=64, measured
// as full minus VMATH=0). Triton pays the same redundancy on the MATMUL unit, which
// is why it wins: see flux3_neighborhood_cube.py's note on the deleted strip kernel.
//
// Band layout is [rows][SLOT_N * SLOT_W] floats: slot s holds row i's KS in-window
// values at [s*SLOT_W, s*SLOT_W+KS), and SLOT_W=8 pads that to one 32 B UB block so
// the extract needs no sub-block destination stride. SLOT_N=32 pads SLICES=25 up to
// a power of two so the broadcast Sub walks 256 in four clean 64-element steps
// (fp32's repeat limit; see the rectangle path's identical constraint).
//
// Measured budget for this path (dose-response probe, TM=64):
//   copies only                 27.83 ms
//   + one band softmax pass     27.88 ms   (intrinsic 1.13 ms, HIDDEN)
//   + 5 passes                  27.93 ms
//   + 25 passes                 50.62 ms   (1.134 ms/pass once exposed)
// The AIV has ~5.6 ms of idle time waiting on MTE2/MTE3 and CrossCore flags; one
// band pass costs 1.13 ms and fits inside it, so the arithmetic becomes free. The
// rectangle's 38.68 ms does not fit and is paid almost in full.
// SLOT_W is 16, not 8, and the reason is a measured hardware constraint: a UB->GM
// DataCopyPad faults (aicore error 507015) unless the UB source address is 32 B
// aligned. A BF16 slot of 8 elements is 16 B, so every odd slot landed on a 16 B
// boundary. Probe: scattering only the even slots ran clean, all slots faulted.
// At 16 elements a slot is 64 B in FP32 and 32 B in BF16 -- both aligned -- and the
// FP32 -> BF16 Cast stays a flat 1:1 op because the element counts still match.
// What this generalises to, since "band" sounds more general than it is. Neighborhood
// attention takes kernel_size, stride, dilation and causal masking per axis; the band
// is the W axis only, while T and H are the SLICES loop. So:
//   kernel_size W   constant (SLOT_W must be >= KS and a whole 32 B block)
//   kernel_size T/H change SLICES
//   stride      W   one constant: lo(i) advances by s, so the diagonal stride on the
//                   extract becomes STRIP + s instead of STRIP + 1
//   stride      T/H change the slice enumeration
//   dilation    W   DEGRADES 5x: in-window columns become lo, lo+d, ... so the one
//                   KS-element burst splits into KS single-element bursts, and burst
//                   count is the cost that binds here (measured, not assumed)
//   dilation    T/H free -- it only changes which slices are taken
//   causal          one constant: the window becomes [i-KS+1, i], i.e. another lo(i).
//                   Time is already causal in production; g.nSlices/g.first carry it.
// flux3's VAE pins kernel_size=(5,5,5), is_causal=(True,False,False) and never plumbs
// stride or dilation at all -- see try_na3d_cube's early-out.
constexpr uint32_t SLOT_W = 16;
constexpr uint32_t SLOT_N = SLICES;             // 25; no need to pad, Sub walks a tail
constexpr uint32_t BAND_W = SLOT_N * SLOT_W;    // 400 floats per row
constexpr uint32_t OUTN = 256;     // PV's C shares B's leading dim; see SetOrgShape below
constexpr uint32_t FP32_BLK = 8;   // FP32 elements in a 32 B block
constexpr float NEG = -3.0e38f;    // std::numeric_limits is a host function here

constexpr uint16_t FLAG_QK = 0;
constexpr uint16_t FLAG_SM = 1;
constexpr uint16_t FLAG_PV = 2;
// The scratch (sc, wt, acc, den) is one set per core, reused by every item that core
// takes. A three-flag ping-pong is not enough for that: nothing stops the Cube side
// from accumulating item i+1 into acc before the vector side has finished normalising
// item i. Measured signature -- each core's LAST item is correct and every earlier one
// is corrupted by its successor, which is why a shape with one item per core passed.
// deformable_conv2d_v2 solves the same problem with a pair of flags per reused buffer,
// COL_READY from the producer and COL_FREE from the consumer, and skips the wait on a
// slot's first use. FLAG_FREE is that second half.
constexpr uint16_t FLAG_FREE = 3;
// SUB2 turns on symmetric subcores. Mode 0x2 is chosen over 0x4 deliberately:
// deformable_conv2d_v2.cpp:399,449,478,560 has both subcores share ONE flag id with
// AND semantics -- each subcore sets exactly once, the Cube waits exactly once -- so
// the entire AIC side stays untouched. Mode 0x4 (sparse_conv3d_grad.cpp:210-231)
// would need per-subcore channels (sub1FlagId = sub0FlagId + 16) and a second wait
// on the Cube, which is more surface for the same 2x.
#if SUB2
constexpr uint8_t  XMODE = 0x2;    // both subcores share a flag id, AND semantics
#else
constexpr uint8_t  XMODE = 0x4;    // set and wait MUST use the same modeId
#endif

constexpr MatmulConfig NA_CFG = GetNormalConfig();
// Transposition is a template parameter of MatmulType, not a LoadData flag. QK's B is
// the key strip, stored as [N=STRIP][K=D] -- the transpose of the B that q @ k^T wants,
// hence true. PV's B is the value strip, stored as [K=STRIP][N=D], already the right
// way round, hence false.
using QkA = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
using QkB = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
using QkC = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>;
// QKL1 的绕道臂专用:C 落 A1(L1)而不是 GM。依据 matmul_client.h:997
//     ASSERT((PhyPosIsL1(C_TYPE::pos)) && "IterateAll LocalTensor only supports L1 Buffer(A1/B1)")
// —— 参数名叫 ubCmatrix 而断言说只支持 L1,两者矛盾,所以这条路必须实测。
using QkCL1 = matmul::MatmulType<TPosition::A1, CubeFormat::ND, float>;
using PvA = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
using PvB = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
using PvC = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>;

__aicore__ inline uint32_t clampU(int32_t v, int32_t lo, int32_t hi)
{
    return static_cast<uint32_t>(v < lo ? lo : (v > hi ? hi : v));
}

// A base tile covers the whole product, so every step is 1 and there is nothing to
// iterate. TCubeTiling is a plain struct with zero defaults, which is why a shape this
// small needs no host-side tiling API.
__aicore__ inline void fillTiling(TCubeTiling &t, uint32_t m, uint32_t n, uint32_t kk)
{
    t.usedCoreNum = 1;
    t.M = m;           t.N = n;           t.Ka = kk;         t.Kb = kk;
    t.singleCoreM = m; t.singleCoreN = n; t.singleCoreK = kk;

    // baseN cannot just be n. The output base tile lives in L0C (128 KB) and B's base
    // tile in L0B (64 KB), per the design reference's capacity table:
    //     L1 512 KB | L0A/L0B 64 KB each | L0C 128 KB | UB 192 KB
    // so at m = 64, kk = 64:
    //     L0C: baseN <= 128K / (64 * 4) = 512        (C is fp32)
    //     L0B: baseN <= 64K  / (64 * 2) = 512        (B is bf16)
    // n = 640 -- one call spanning all five kh planes -- therefore cannot be a single
    // base tile, and IterateAll has to split it. That split is the whole question: the
    // 15 ns/call measured at n = 80 is worth chasing only if the cost is per CALL and
    // not per BASE TILE. Capping here keeps the tiling legal so the answer means
    // something; before this, baseN = 640 was simply illegal.
    // BN overrides baseN independently of n, which is what isolates the real question.
    // Varying n changes the arithmetic AND the bytes written, so it cannot separate
    // per-call cost from per-base-tile cost. Holding n = 512 and sweeping BN over
    // 512 / 256 / 128 keeps both fixed and changes only how many base tiles one call
    // covers: flat means the cost is per call and merging the five kh planes into one
    // n = 640 call removes 5x the calls; doubling with BN means the cost is per base
    // tile and merging buys nothing at all.
    uint32_t bn = (BN != 0u ? (uint32_t)BN : n);
    while (m * bn * 4u > 128u * 1024u || kk * bn * 2u > 64u * 1024u) {
        bn >>= 1;
    }
    // A tiling that silently exceeded a buffer is exactly the failure that reads like a
    // clean run, so fail loudly instead.
    ASSERT(bn >= 16 && (n % bn) == 0);
    t.baseM = m;       t.baseN = bn;      t.baseK = kk;
    t.stepM = 1;       t.stepN = 1;       t.stepKa = 1;      t.stepKb = 1;
    // Build-time switch so the two settings can be measured back to back. The
    // performance manual's pipeline section says a single buffer leaves the unit at
    // roughly 33% utilisation, and PH=1 measured 43.6 TFLOP/s against Triton's 119.6
    // on the same work -- 36.5%, which is suspiciously close to that figure.
    //
    // The counter-argument is that baseM/baseN/baseK equal M/N/K here, so one
    // IterateAll covers exactly one base tile and has no second iteration to overlap
    // with. If DB turns out to change nothing, that is the explanation, and the real
    // cost is the 576,000 one-tile Matmul calls rather than the buffer depth.
    t.depthA1 = DB;    t.depthB1 = DB;
    t.isBias = 0;      t.iterateOrder = 0;
    t.dbL0A = DB;      t.dbL0B = DB;
}

struct Geom {
    uint32_t t, h, w, head;
    uint32_t tBegin, hBegin, nSlices, first;
    int32_t cOffset;        // row_start(0) - first; negative at the left edge
};

__aicore__ inline Geom geometry(uint32_t item, uint32_t lenT, uint32_t lenH,
                                uint32_t lenW, uint32_t heads)
{
    Geom g;
    uint32_t groups = lenW / TILE_M;
    g.head = item % heads;
    g.w = item / heads % groups * TILE_M;
    g.h = item / (heads * groups) % lenH;
    g.t = item / (heads * groups * lenH);
    g.tBegin = g.t >= (KS - 1) ? g.t - (KS - 1) : 0;
    g.nSlices = (g.t - g.tBegin + 1) * KS;
    g.hBegin = clampU(static_cast<int32_t>(g.h) - 2, 0, static_cast<int32_t>(lenH) - KS);
    g.first = clampU(static_cast<int32_t>(g.w) - 2, 0,
                     static_cast<int32_t>(lenW) - static_cast<int32_t>(STRIP));
    // Signed on purpose: at w = 0 the strip base is 0 and the offset is -2. Unsigned
    // wraps it and the band lands outside the tile.
    g.cOffset = static_cast<int32_t>(g.w) - 2 - static_cast<int32_t>(g.first);
    return g;
}

__aicore__ inline void na3dBody(
    GM_ADDR qGm, GM_ADDR kGm, GM_ADDR vGm, GM_ADDR oGm,
    GM_ADDR scoreGm, GM_ADDR weightGm, GM_ADDR accGm, GM_ADDR denomGm,
    GM_ADDR maskGm,
    uint32_t lenT, uint32_t lenH, uint32_t lenW, uint32_t heads,
    // Q/K and V do not share a width stride in production. video_vae.py:386-392 does
    //     q, k, v = qkv.reshape(b,t,h,w,3,heads,dim).unbind(4)
    //     q = q_norm(q); k = k_norm(k); q, k = rope(q, k)
    // so q_norm/k_norm and rope materialise fresh contiguous Q and K (width stride
    // heads*dim = 256 in the traced layout) while V stays the unbound view of the packed
    // tensor (3*heads*dim = 768). One stride cannot express that, and a harness that
    // builds all three contiguously can never expose it.
    uint32_t strideQk, uint32_t strideV, float scale,
    float kAbsMax)
{
    GlobalTensor<bfloat16_t> q, k, v, o, wt;
    GlobalTensor<float> sc, acc, den, mk;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qGm));
    k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kGm));
    v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(vGm));
    o.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(oGm));
    wt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weightGm));
    sc.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scoreGm));
    acc.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(accGm));
    den.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(denomGm));
    mk.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(maskGm));

    // Both working MIX kernels barrier here, before touching any CrossCore flag.
    SyncAll<false>();

    uint32_t groups = lenW / TILE_M;
    uint32_t items = lenT * lenH * groups * heads;
    uint32_t cores = GetBlockNum();
    // The vector side's block index runs over twice the Cube side's range while
    // GetBlockNum() keeps reporting the Cube count, and GetSubBlockIdx() equals
    // blockIdx % 2 -- measured. So the paired Cube core, which is what indexes this
    // item's scratch, is blockIdx / 2 there and blockIdx here.
    // ASCEND_IS_AIV expands to `constexpr(g_coreType == AIV)`, so it is only usable
    // after `if` -- not as a ternary condition.
    uint32_t core = GetBlockIdx();
    uint32_t sub = 0;
    if ASCEND_IS_AIV {
        core = GetBlockIdx() / 2;
        sub = GetSubBlockIdx();
        // Subcore 1 returning costs half the vector throughput, and the reason written
        // here before was wrong, so do not trust it again: it claimed sparse_matmul's
        // AIC_FLAG_OFFSET proves AIC -> AIV cannot broadcast. That file's +16 separates
        // two independent task streams (taskAiv0/taskAiv1), not two subcores.
        //
        // Both symmetric protocols are real, each with a reference:
        //
        //   mode 0x2  deformable_conv2d_v2.cpp:399,449,478,560
        //     Both subcores work (`sub = GetSubBlockIdx() * halfRows`) and share ONE
        //     flag id. AIV -> AIC is an AND: each subcore sets exactly once on exactly
        //     one path, and the Cube waits once for both. The `|| rows == paddedRows`
        //     at :449 is not about visibility -- it routes subcore 1's single set to
        //     the later site when it still owes padding work.
        //
        //   mode 0x4  sparse_conv3d_grad.cpp:210-231
        //     Per-subcore channels. AIV sets the bare id from both subcores; the Cube
        //     waits on `sub0FlagId = kIdx % 8` AND on `sub1FlagId = sub0FlagId + 16`,
        //     so here +16 IS the subcore offset. Note `if (sub1Used)`: when subcore 1
        //     has no work the Cube must not wait for it, or it hangs. This kernel has
        //     no such case -- TILE_M is 64 for every item, so both subcores always own
        //     32 rows -- which is why the guard is absent below rather than forgotten.
        //
        // Reading those two files is also where the cross-core visibility rule turned
        // up: sparse_conv3d_grad.cpp:214 issues DataCacheCleanAndInvalid<..,
        // CACHELINE_OUT> before GetValue on a workspace slot the vector side wrote.
        // Nothing here needs it yet, because the Cube reads `wt` through Matmul's
        // MTE/L1 path rather than the scalar cache -- but a GetValue across cores would.
#if !SUB2
        // Half the AIV subcores idling is a straight 2x on the vector side, which the
        // phase split measured at 59.7 of 69.0 ms. SUB2 removes this.
        if (sub != 0) { return; }
#endif
    }

#if PHASE == 0
    // Settle the one measured fact the whole pairing rests on: how far the vector
    // side's block index actually runs. The earlier SetValue probe lost most of its
    // slots to false sharing (several cores writing one cache line, then each writing
    // the whole line back), so this one owns a full 32-byte block per core.
    if ASCEND_IS_AIC { return; }
    {
        TPipe pp;
        TBuf<TPosition::VECCALC> pb;
        pp.InitBuffer(pb, 32);
        LocalTensor<float> pt = pb.Get<float>();
        pt.SetValue(0, static_cast<float>(GetBlockIdx()));
        pt.SetValue(1, static_cast<float>(GetBlockNum()));
        pt.SetValue(2, static_cast<float>(GetSubBlockIdx()));
        for (uint32_t i = 3; i < 8; ++i) { pt.SetValue(i, 7.0f); }
        SetFlag<HardEvent::S_MTE3>(evSM3);
        WaitFlag<HardEvent::S_MTE3>(evSM3);
        DataCopy(den[static_cast<uint64_t>(GetBlockIdx()) * 8], pt, 8);
        SetFlag<HardEvent::MTE3_S>(evM3S);
        WaitFlag<HardEvent::MTE3_S>(evM3S);
    }
    return;
#endif

#if PHASE == 1
    // Phase 1 makes no CrossCore call on either side. A hang reports nothing at all, so
    // the only way to localise one is to compile a kernel that does less. If phase 1
    // hangs, the rendezvous is not the problem and the Matmul loop is.
    if ASCEND_IS_AIV { return; }
#endif
    if ASCEND_IS_AIC {
        TPipe pipe;
#if QKL1
        // 这个 TBuf 必须是本侧**第一个**分配的 UB 缓冲。AIC 自己没有 UB,
        // CopyCbufToUbuf 要的是 AIV 地址空间里的偏移;两侧 buffer 集合完全不同
        // (AIC 只有 matmul,AIV 有八个),所以靠"同序分配"对不齐 ——
        // 靠"两侧都第一个分配"才对齐,那它在两边都在偏移 0,与后面分配什么无关。
        TBuf<TPosition::VECCALC> detMirrorB;
        pipe.InitBuffer(detMirrorB, TILE_M * STRIP * sizeof(float));      // 20 KB
        LocalTensor<float> detMirror = detMirrorB.Get<float>();
        TBuf<TPosition::A1> scL1B;
        pipe.InitBuffer(scL1B, TILE_M * STRIP * sizeof(float));           // 20 KB,L1 共 512 KB
        LocalTensor<float> scL1 = scL1B.Get<float>();
        matmul::Matmul<QkA, QkB, QkCL1, QkCL1, NA_CFG> mmQkL1;
#endif
        matmul::Matmul<QkA, QkB, QkC, QkC, NA_CFG> mmQk;
        matmul::Matmul<PvA, PvB, PvC, PvC, NA_CFG> mmPv;
        TCubeTiling tQk, tPv;
        fillTiling(tQk, TILE_M, STRIP, D);
        fillTiling(tPv, TILE_M, D, STRIP);
        mmQk.Init(&tQk, &pipe);
        mmPv.Init(&tPv, &pipe);
#if QKL1
        mmQkL1.Init(&tQk, &pipe);   // 和 mmQk 同一份 tiling,只有 C 的落点不同
#endif

        // Loop invariants, hoisted out of both loops. Both fit in uint32 at the
        // production shape (kElems = 94,371,840 and need = 20,288 at STRIP = 80), so the
        // inner loop never does 64-bit arithmetic.
        const uint32_t kMaxOff =
            lenT * lenH * lenW * strideQk - ((STRIP - 1u) * strideQk + D);

        for (uint32_t item = core; item < items; item += cores) {
            // Skip it on this core's first item -- there is no previous consumer to
            // wait for, exactly as the reference guards a slot's first use.
            //
            // Guarded by PHASE because the vector side returns immediately below
            // PHASE 3, so nothing would ever set this and the Cube would wait for a
            // partner that does not exist. PHASE 1 did exactly that and the device
            // reported `timeout or trap error`, aicore error, from a kernel whose
            // Matmul loop was fine -- the staging predates FLAG_FREE and was never
            // rechecked against it.
#if PHASE >= 3
            if (item != core) {
                CrossCoreWaitFlag<XMODE>(FLAG_FREE);
            }
#endif
            Geom g = geometry(item, lenT, lenH, lenW, heads);
            uint64_t base = static_cast<uint64_t>(core) * SLICES * TILE_M * STRIP;
            uint32_t qOff = ((g.t * lenH + g.h) * lenW + g.w) * strideQk + g.head * D;

            for (uint32_t s = 0; s < g.nSlices; ++s) {
                uint32_t kt = g.tBegin + s / KS;
                uint32_t kh = g.hBegin + s % KS;
                uint32_t kOff = ((kt * lenH + kh) * lenW + g.first) * strideQk + g.head * D;
                // One 32-bit compare against a hoisted bound. The first version computed
                // lenT*lenH*lenW*strideQk in uint64 right here, 576,000 times: the kernel
                // got slow enough to trip the device sync timeout, which reports 507014
                // `timeout or trap error` -- byte for byte what a deadlock reports. A
                // bounds guard that cannot be told apart from a hang is worse than none.
                if (kOff > kMaxOff) { kOff = kMaxOff; }
                // orgKa and orgKb are the leading dimensions of q and of the key strip,
                // both heads*D, which is how one head's columns are selected without
                // copying anything. orgN is the score tile's width.
#if QKL1
                // 绕道臂:只有第 0 片走 C->L1->UB,其余片保持 GM 原路,下游完全不变。
                // 一个 Matmul 实例的 IterateAll 重载由 QkC::pos 固定,**不能**一片去
                // L1、一片去 GM,所以 L1 那条路要独立的实例 mmQkL1。
                // 这一跳不需要新旗标:它发生在 FLAG_QK **之前**,AIV 在之后才读。
                if (s == 0) {
                    mmQkL1.SetOrgShape(TILE_M, STRIP, strideQk, strideQk);
                    mmQkL1.SetTensorA(q[qOff]);
                    mmQkL1.SetTensorB(k[kOff], true);
                    mmQkL1.SetSingleShape(TILE_M, STRIP, D);
                    mmQkL1.template IterateAll<false>(scL1);
                    // FIX_MTE1:Fixpipe 把 L0C 写进 L1,MTE1 才能读它。
                    // 枚举里确有这个事件(HardEvent 与 HardEventAic 都有),不是编的。
                    const int32_t eFM = GetTPipePtr()->FetchEventID(HardEvent::FIX_MTE1);
                    SetFlag<HardEvent::FIX_MTE1>(eFM);
                    WaitFlag<HardEvent::FIX_MTE1>(eFM);
                    // 整块拷给**两个**子核:每个子核只写自己那几行,但它从整块里取,
                    // 这样不必假设 r0 怎么算出来的,也没有跨子核竞争。
                    CopyCbufToUbuf<float, 0>(
                        reinterpret_cast<__ubuf__ float*>(detMirror.GetPhyAddr()),
                        reinterpret_cast<__cbuf__ float*>(scL1.GetPhyAddr()),
                        1, TILE_M * STRIP * sizeof(float) / 32, 0, 0);
                    CopyCbufToUbuf<float, 1>(
                        reinterpret_cast<__ubuf__ float*>(detMirror.GetPhyAddr()),
                        reinterpret_cast<__cbuf__ float*>(scL1.GetPhyAddr()),
                        1, TILE_M * STRIP * sizeof(float) / 32, 0, 0);
#if QKDUMP == 0
                    continue;   // 正常绕道:第 0 片只走 L1
#endif
                    // QKDUMP 下不 continue —— 第 0 片两条路都算一遍:
                    // GM 原路落到 sc(参考),L1 绕道落到 mk(待查)。host 逐元素对拍,
                    // 一次分开三种可能:值对位置乱=NZ 布局;全垃圾=没落地;一半对=残余竞态。
                }
#endif
                mmQk.SetOrgShape(TILE_M, STRIP, strideQk, strideQk);
                mmQk.SetTensorA(q[qOff]);
                // The transpose is selected by SetTensorB's RUNTIME argument. Measured:
                // template isTrans=true with the runtime arg left default gives max err
                // 5.1e+01; the runtime arg alone (template false) gives 4.8e-06. The
                // template parameter on its own does nothing -- it is at most a
                // capability declaration. PV wants no transpose, so it keeps the default.
                mmQk.SetTensorB(k[kOff], true);
                mmQk.SetSingleShape(TILE_M, STRIP, D);
                mmQk.template IterateAll<false>(sc[base + static_cast<uint64_t>(s) * TILE_M * STRIP]);
            }
#if QKL1
            // 绕道的 L1->UB 走 PIPE_MTE1,而下面这个旗标是 PIPE_FIX 发的 ——
            // FIX 不排 MTE1,旗标可以在拷贝落地**之前**就发出去,AIV 于是读到
            // 还没填的镜像区。我插了 FIX_MTE1 却漏了反向的 MTE1_FIX:
            // 和今晚 Duplicate/提取那次是同一类错(旗标只排它自己那条流水)。
            const int32_t eMF = GetTPipePtr()->FetchEventID(HardEvent::MTE1_FIX);
            SetFlag<HardEvent::MTE1_FIX>(eMF);
            WaitFlag<HardEvent::MTE1_FIX>(eMF);
#endif
#if PHASE >= 2
            CrossCoreSetFlag<XMODE, PIPE_FIX>(FLAG_QK);
            CrossCoreWaitFlag<XMODE>(FLAG_SM);
#endif
#if PHASE < 3
            continue;
#endif

            // BANDFULL writes only the KS in-window columns of each row and leaves every
            // other column alone, so those columns must be zero -- and with one item per
            // core they were, because the caller allocates the buffer zeroed. With 822
            // items per core they are not: lo(i) = clamp(cOffset + i, 0, loMax) depends
            // only on the w group, the groups' column runs are disjoint, so the previous
            // item of the OTHER group left nonzero weights exactly where this item needs
            // zeros, and PV summed both. Measured: bit-identical to the rectangle path at
            // 28 items (1/core), max err 6.36 at 23040 items (822/core).
            //
            // The fix is one scratch region per (core, w group) instead of per core. It
            // costs a factor of `groups` in weight memory (7.2 -> 14.3 MB at W=128) and
            // nothing at runtime. Zeroing the other group's run on each group change was
            // the alternative, and it would pay 25 x 3 extra stores every `heads` items.
            //
            // The stale slices beyond g.nSlices need no such care: PV loops s < nSlices.
#if BANDFULL
            uint64_t wBase = (static_cast<uint64_t>(core) * groups + g.w / TILE_M)
                             * SLICES * TILE_M * STRIP;
#else
            uint64_t wBase = static_cast<uint64_t>(core) * SLICES * TILE_M * STRIP;
#endif
            uint64_t aBase = static_cast<uint64_t>(core) * TILE_M * OUTN;
            // PHASE 28 跳过 PV 的本体(连它从 GM 读权重的流量一起),但照常发 FLAG_PV ——
            // AIV 在 1074 行等这个旗标,直接 continue 会死锁。PH=3 减 PH=28
            // 因此恰好是「PV matmul + PV 读权重」这一项,别的全相同。
            for (uint32_t s = 0; s < (PHASE == 28 ? 0u : g.nSlices); ++s) {
                uint32_t vt = g.tBegin + s / KS;
                uint32_t vh = g.hBegin + s % KS;
                uint32_t vOff = ((vt * lenH + vh) * lenW + g.first) * strideV + g.head * D;
                // matmul.h:89-103 defines these as: orgN = B's N-axis extent,
                // orgKa / orgKb = A's and B's K-axis sizes, and orgKc = C's N-axis
                // "only when B matrix's N and C matrix's N are different".
                //
                //   A = wt, [64][80] contiguous           -> orgKa = STRIP
                //   B = v,  [80][64], width rows `stride` apart
                //                                         -> orgN = D, orgKb = strideV
                //   C = acc,[64][256] with 64 live columns -> orgKc = OUTN
                //
                // Three of these were wrong before: C's row stride had been passed as
                // B's N, A's K stride as B's, and orgKc left at 0. QK never exposed it
                // because there B's N and C's N are both STRIP, so orgKc = 0 holds.
                // orgN is B's row stride, not B's logical N. CANN's own flash attention
                // sets it per layout (detect_flash_attention_score_s1s2_bn2gs1.h:511-529):
                //   BSH  (strided) mm2Kb = n2D      <- the row stride
                //   BNSD (packed)  mm2Kb = dSize    <- equal to the stride, hence degenerate
                // and passes it as both orgN and orgKb:
                //   bmm2.SetOrgShape(s1Size, mm2Kb, s2AlignedSize, mm2Kb, dSize)
                // I had orgN = D, which is only right when strideV == D -- true for every
                // test until the harness started building V the way production does.
                mmPv.SetOrgShape(TILE_M, strideV, STRIP, strideV, OUTN);
                mmPv.SetTensorA(wt[wBase + static_cast<uint64_t>(s) * TILE_M * STRIP]);
                mmPv.SetTensorB(v[vOff]);
                mmPv.SetSingleShape(TILE_M, D, STRIP);
                // enAtomic is built into IterateAll, so summing the 25 slices needs no
                // L0C bookkeeping: the vector side zeroes the accumulator beforehand.
                mmPv.template IterateAll<false>(acc[aBase], /*enAtomic=*/1);
            }
            CrossCoreSetFlag<XMODE, PIPE_FIX>(FLAG_PV);
        }
        mmQk.End();
        mmPv.End();
#if QKL1
        mmQkL1.End();
#endif
        return;
    }

    // ---- vector side ----
// A UB -> GM store needs BOTH halves of the handshake: V_MTE3 BEFORE the copy, so the
// transfer waits for the vector op that produced the data, and MTE3_V after it, so the
// next vector op does not overwrite the buffer mid-transfer. Every store below had only
// the second half, which is why the weights were copied out before Cast had finished and
// the final output read as zeros -- and why six rounds of "this reduce API writes
// nothing" were measuring the dump path, not the API. PipeBarrier<PIPE_V> does not help:
// it orders V against V, never V against MTE2/MTE3.

    TPipe pipe;
#if QKL1
    // 和 AIC 侧的 detMirrorB 一样,必须是本侧**第一个**分配的 UB 缓冲 ——
    // 两边都在偏移 0,AIC 的 CopyCbufToUbuf 才落在这里。
    // UB 账(BANDFULL=1, TM=64, SUB2=1):rowB+sumB+bcB 6,144 + outB+obfB 24,576
    // + redB 65,536 + bandB+bandbfB 76,800 = 173,056 B,192 KB 里余 23 KB,
    // 这块要 20 KB —— 装得下,剩 3 KB。超了的表现是 aicore 异常 507015。
    TBuf<TPosition::VECCALC> detB;
    pipe.InitBuffer(detB, TILE_M * STRIP * sizeof(float));
    LocalTensor<float> det = detB.Get<float>();
#endif
#if !BANDFULL
    // 矩形那条路专用。BANDFULL 下它们一个字节都用不到,而三个加起来 50 KB:
    // 留着会把 UB 顶到 192 KB 的上限上,表现就是 aicore 异常 507015。
    TBuf<TPosition::VECCALC> maskB; pipe.InitBuffer(maskB, TILE_M * CH * sizeof(float));
    TBuf<TPosition::VECCALC> tileB; pipe.InitBuffer(tileB, TILE_M * CH * sizeof(float));
    TBuf<TPosition::VECCALC> wB;    pipe.InitBuffer(wB, TILE_M * CH * sizeof(bfloat16_t));
#endif
    TBuf<TPosition::VECCALC> rowB;  pipe.InitBuffer(rowB, TILE_M * FP32_BLK * sizeof(float));
    TBuf<TPosition::VECCALC> sumB;  pipe.InitBuffer(sumB, TILE_M * FP32_BLK * sizeof(float));
    TBuf<TPosition::VECCALC> bcB;   pipe.InitBuffer(bcB, TILE_M * FP32_BLK * sizeof(float));
    TBuf<TPosition::VECCALC> outB;  pipe.InitBuffer(outB, TILE_M * D * sizeof(float));
    TBuf<TPosition::VECCALC> obfB;  pipe.InitBuffer(obfB, TILE_M * D * sizeof(bfloat16_t));
    // 带状的 Pattern 规约形状是 [rows][BAND_W=256],比矩形的 [rows][CH=80] 宽 3.2 倍,
    // 工作区要跟着放宽。不够就是越界写,而越界写在这里的表现正是 aicore 异常 507015。
#if BANDFULL
    TBuf<TPosition::VECCALC> redB;  pipe.InitBuffer(redB, 64 * 1024);
#else
    TBuf<TPosition::VECCALC> redB;  pipe.InitBuffer(redB, 32 * 1024);
#endif
#if BANDFULL
    TBuf<TPosition::VECCALC> bandB;   pipe.InitBuffer(bandB,   TILE_M * BAND_W / (SUB2 ? 2 : 1) * sizeof(float));
    TBuf<TPosition::VECCALC> bandbfB; pipe.InitBuffer(bandbfB, TILE_M * BAND_W / (SUB2 ? 2 : 1) * sizeof(bfloat16_t));
    LocalTensor<float>      band   = bandB.Get<float>();
    LocalTensor<bfloat16_t> bandbf = bandbfB.Get<bfloat16_t>();
#endif
#if !BANDFULL
    LocalTensor<float> mask = maskB.Get<float>();
    LocalTensor<float> tile = tileB.Get<float>();
#endif
#if !BANDFULL
    LocalTensor<bfloat16_t> wbf = wB.Get<bfloat16_t>();
#endif
    LocalTensor<float> rmax = rowB.Get<float>();
    LocalTensor<float> rsum = sumB.Get<float>();
    LocalTensor<float> bc = bcB.Get<float>();
    // bc 的别名。广播用的那个块展开缓冲,两条路(矩形 / 带状)和归一化段共用,
    // 所以声明要在任何 #if 之外。
    LocalTensor<float> brc = bc;
    LocalTensor<float> outf = outB.Get<float>();
    LocalTensor<bfloat16_t> obf = obfB.Get<bfloat16_t>();
    LocalTensor<uint8_t> red = redB.Get<uint8_t>();

    // One event id per event type, fetched rather than hardcoded -- sync-control-api.md:
    // "eventID 需通过 AllocEventID() 或 FetchEventID() 获取". Sharing id 0 across four
    // event types lets a Wait consume another type's Set. These must sit at the scope of
    // their uses and after the TPipe exists, since GetTPipePtr() reads the current pipe.
    const int32_t evVM3 = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
    const int32_t evM3V = GetTPipePtr()->FetchEventID(HardEvent::MTE3_V);
    const int32_t evM2V = GetTPipePtr()->FetchEventID(HardEvent::MTE2_V);
    const int32_t evVM2 = GetTPipePtr()->FetchEventID(HardEvent::V_MTE2);
    const int32_t evSM3 = GetTPipePtr()->FetchEventID(HardEvent::S_MTE3);
    const int32_t evM3S = GetTPipePtr()->FetchEventID(HardEvent::MTE3_S);

#if SUB2
    // Each subcore owns a contiguous half of the rows. The reductions here are all
    // row-wise (rmax / rsum per query row), so a row split needs no cross-subcore
    // combination at all -- and `tile` is row-major TILE_M x STRIP, so a row range is
    // a contiguous flat range. TILE_M is 64 or 128, both even, so neither subcore is
    // ever empty and mode 0x2's AND semantics always sees both sets.
    const uint32_t r0   = sub * (TILE_M / 2u);
    const uint32_t rows = TILE_M / 2u;
#else
    const uint32_t r0   = 0;
    const uint32_t rows = TILE_M;
#endif
    // The reduce shape describes THIS subcore's row range, not the whole tile.
    uint32_t shapeS[2] = {rows, CH};
    // One chunk's worth of GM->UB and UB->GM extents. Strides are in BYTES and sit on
    // the side that is strided: the score tile is row-major TILE_M x STRIP, so a
    // CH-wide window skips (STRIP - CH) elements between rows.
    DataCopyExtParams chExt;
    chExt.blockCount = rows; chExt.blockLen = CH * sizeof(float);
    chExt.srcStride = (STRIP - CH) * sizeof(float); chExt.dstStride = 0; chExt.rsv = 0;
    DataCopyPadExtParams<float> chPad;
    DataCopyExtParams wExt;
    wExt.blockCount = rows; wExt.blockLen = CH * sizeof(bfloat16_t);
    wExt.srcStride = 0; wExt.dstStride = (STRIP - CH) * sizeof(bfloat16_t); wExt.rsv = 0;
    // The rendezvous is not symmetric, which is what deadlocked the first version.
    // AIC -> AIV is a broadcast: the Cube side sets once and BOTH vector cores wait, so
    // both must consume every such flag or a stale set satisfies the next iteration's
    // wait and the halves drift apart. AIV -> AIC is one-to-one: exactly one vector
    // core may set it. (DrivingSDK deformable_conv2d_v2.cpp:449 does the same, gating
    // its set on GetSubBlockIdx().)
    //
    // So subcore 0 does the whole tile and subcore 1 only consumes the broadcasts.
    // That wastes half the vector throughput, and the measured aiv_vec_ratio of 0.639
    // says there is room for it; splitting the rows across the pair needs an intra-pair
    // sync before the set, which is a separate problem and not this one.

    for (uint32_t item = core; item < items; item += cores) {
        Geom g = geometry(item, lenT, lenH, lenW, heads);
        uint64_t base = static_cast<uint64_t>(core) * SLICES * TILE_M * STRIP;
        uint64_t aBase = static_cast<uint64_t>(core) * TILE_M * OUTN;

        // Phase 2 is the bare rendezvous: no vector instruction at all between the wait
        // and the set, so a hang there is the protocol and not the softmax body.
#if PHASE != 2
        // The band mask -- 0 on the KS columns row i admits, -INF elsewhere -- depends
        // only on the width group and the tensor width, so the host builds one per
        // group and this reads the right one. Building it here meant 64 writes of KS
        // floats at offsets i*STRIP + lo, and lo is not a multiple of 8: every vector
        // instruction needs a 32 B aligned UB address, so it faulted with aivec error
        // 340, "the address for VEC to access UB is not aligned".
        //
        // (A clamped row cannot borrow its neighbour's band either way -- they share
        // COLUMNS, but q differs per row, so the scores differ.)
        // Mask moved into each chunk loop below: it is invariant across slices but not
        // across chunks, and the UB buffer now holds one chunk, not the whole strip.
        // Loading TILE_M * STRIP into a TILE_M * CH buffer is how this first overflowed.
        SetFlag<HardEvent::MTE2_V>(evM2V);
        WaitFlag<HardEvent::MTE2_V>(evM2V);
        // Zero the accumulator the Cube side will atomically add into.
        Duplicate(outf[r0 * D], 0.0f, rows * D);
        PipeBarrier<PIPE_V>();
        {
            DataCopyExtParams ez;
            ez.blockCount = rows; ez.blockLen = D * sizeof(float);
            ez.srcStride = 0; ez.dstStride = (OUTN - D) * sizeof(float); ez.rsv = 0;
            SetFlag<HardEvent::V_MTE3>(evVM3);
            WaitFlag<HardEvent::V_MTE3>(evVM3);
            DataCopyPad(acc[aBase + static_cast<uint64_t>(r0) * OUTN], outf[r0 * D], ez);
            SetFlag<HardEvent::MTE3_V>(evM3V);
            WaitFlag<HardEvent::MTE3_V>(evM3V);
        }
        Duplicate(rmax[r0], NEG, rows);
        Duplicate(rsum[r0], 0.0f, rows);
        PipeBarrier<PIPE_V>();
#endif

        CrossCoreWaitFlag<XMODE>(FLAG_QK);
#if QKL1
        // 第 0 片的分数是经 L1->UB 绕道来的,这里写回 GM 的老位置,下游一个字不用改 ——
        // 所以现有的数值门禁直接就是这条通路的验证:绕道坏了,第 0 片就错。
        // 每个子核只写自己那几行(r0/rows,见上面的定义),互不重叠,没有跨子核竞争。
#if QKDUMP == 4
        // 臂 D:和 C 完全相同,只多一道数据缓存维护。
        // 线索:det 逐位正确 + max err 三次一致 + mean 每次都变 + den 有限(不是 nan,
        // 所以写不是完全不可见) => AIV 的写是"部分可见"。MTE3_MTE2 排的是流水,
        // 排不了 GM 这一跳的可见性 —— 这一臂就是验这句话。
        DataCopy(sc[base + static_cast<uint64_t>(r0) * STRIP],
                 det[static_cast<uint64_t>(r0) * STRIP], rows * STRIP);
        DataCacheCleanAndInvalid<float, CacheLine::ENTIRE_DATA_CACHE>(sc);
#elif QKDUMP == 2
        // 判别臂:两条路都算过,sc 里已经是正确的 GM 数据,这里用 det 再盖一遍 ——
        // 盖的是**一模一样的值**,所以这一臂只测搬运、不测数值:
        // 坏 => 病在这个 DataCopy;好 => 搬运没问题,病在"GM 路被 skip 了"本身。
        DataCopy(sc[base + static_cast<uint64_t>(r0) * STRIP],
                 det[static_cast<uint64_t>(r0) * STRIP], rows * STRIP);
#elif QKDUMP == 1
        // 只让核 0 写:mk 是单块缓冲,28 个核都写就是互相覆盖,读出来无法归因。
        if (core == 0) {
            DataCopy(mk[static_cast<uint64_t>(r0) * STRIP],
                     det[static_cast<uint64_t>(r0) * STRIP], rows * STRIP);
        }
#else
        DataCopy(sc[base + static_cast<uint64_t>(r0) * STRIP],
                 det[static_cast<uint64_t>(r0) * STRIP], rows * STRIP);
#endif
        // MTE3 写完,下面带状提取用 MTE2 读 —— 要跨流水排序,不是 PipeBarrier<PIPE_V>
        // 能管的(今晚已经在 Duplicate/提取那里踩过一次同样的坑)。
        const int32_t eM32 = GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2);
        SetFlag<HardEvent::MTE3_MTE2>(eM32);
        WaitFlag<HardEvent::MTE3_MTE2>(eM32);
#endif

#if PHASE == 2
        CrossCoreSetFlag<XMODE, PIPE_MTE3>(FLAG_SM);
        continue;
#endif
#if BANDFULL
        // ---- Band softmax. Replaces both rectangle passes. ----
        //
        // lo(i) = clamp(g.cOffset + i, 0, STRIP - KS) is the first in-window strip
        // column for row i. That matches run_mm.py's
        //     lo = min(max(w0 + i - 2, 0), W - KS) - first
        // term for term, with cOffset = (w0 - 2) - first carrying the left-edge
        // negative. Do not re-derive it: kernel and host must agree exactly, or the
        // band holds the wrong columns and the scatter puts them back wrong.
        //
        // lo advances by one per row EXCEPT where the clamp binds, so the source is
        // not one diagonal but three runs: a flat low-clamped head, the diagonal, and
        // a flat high-clamped tail. Three DataCopyPads instead of one costs three
        // instruction issues, not three times the data -- blockCount still sums to
        // `rows`, and the band probe established that the binding cost is burst count,
        // not call count (16x fewer bytes bought only 1.5 ms).
        {
            const int32_t co    = g.cOffset;
            const int32_t loMax = static_cast<int32_t>(STRIP - KS);
            const int32_t a     = static_cast<int32_t>(r0);
            const int32_t b     = a + static_cast<int32_t>(rows);
            // Rows [0, iLoEnd) are low-clamped (lo = 0); [iHiBeg, TILE_M) are
            // high-clamped (lo = loMax). iHiBeg >= iLoEnd always, since loMax >= 0.
            const int32_t iLoEnd = co < 0 ? -co : 0;
            const int32_t iHiBeg = loMax - co + 1;
            const int32_t c1e = iLoEnd < a ? a : (iLoEnd > b ? b : iLoEnd);
            const int32_t c3b = iHiBeg < a ? a : (iHiBeg > b ? b : iHiBeg);
            const uint32_t n1 = static_cast<uint32_t>(c1e - a);
            const uint32_t n3 = static_cast<uint32_t>(b - c3b);
            const uint32_t n2 = rows - n1 - n3;

            // Slots >= nSlices are never written by the extract, so pre-fill the band
            // with NEG: one op, and it is what makes a short slice list safe.
            Duplicate(band, NEG, rows * BAND_W);
            // PipeBarrier<PIPE_V> 只在 V 流水内部排序。这个 Duplicate 走 PIPE_V,
            // 下面的提取走 PIPE_MTE2 —— 没有跨流水的 flag,Duplicate 可以在提取**之后**
            // 才落地,把刚写进去的分数重新刷成 NEG。实测症状:槽 0 整个是 NEG 而槽 1
            // 有真值(部分重叠),分母因此等于 lane 总数 400。
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(evVM2);
            WaitFlag<HardEvent::V_MTE2>(evVM2);

            // GM-side stride is in BYTES, UB-side in 32 B BLOCKS, and both are the GAP
            // between bursts, not the pitch. Straight out of dav_3510's
            // CopyGmToUbufAlignV2: srcStride310 = srcStride*unit + burstLength and
            // dstStride310 = AlignUp(dstStride*32 + burst + pad, 32).
            // The pad lanes (j >= KS) must hold NEG so that exp() drives them to zero --
            // otherwise they would join the row's max and sum, and the scatter would
            // hand PV garbage. DataCopyPad fills them itself: rightPadding counts the
            // elements and paddingValue is what goes in them. That is what the
            // parameter is for, and it is why this path needs no mask buffer at all
            // (the w-direction clamp is already absorbed into lo(i)).
            //
            // dstStride310 = AlignUp(dstStride*32 + burstLength + padLength, 32), so
            // for a BAND_W*4 = 1600 B row pitch with a 20 B burst and 44 B of padding:
            // dstStride = (1600 - 64) / 32 = 48, exactly.
            // PAD_N fills the REMAINDER OF THE LAST 32 B BLOCK, nothing more: burst 20 B
            // + pad 12 B = 32 B exactly. Asking for SLOT_W - KS = 11 elements (44 B)
            // faults with aicore error 507015 -- measured, with the no-padding arm of
            // the same bisect running clean. Lanes KS..7 get NEG from this padding and
            // lanes 8..15 keep the NEG that Duplicate wrote before the extract, so
            // every pad lane is NEG either way and exp() drives them all to zero.
            constexpr uint32_t PAD_N   = FP32_BLK - KS;                     // 3
            static_assert(KS * sizeof(float) + PAD_N * sizeof(float) == 32u,
                          "burst + padding must be exactly one 32 B block");
            constexpr uint32_t DST_GAP = (BAND_W * sizeof(float)
                                          - KS * sizeof(float)
                                          - PAD_N * sizeof(float)) / 32u;   // 49
            static_assert((DST_GAP * 32u + KS * sizeof(float) + PAD_N * sizeof(float)
                           + 31u) / 32u * 32u == BAND_W * sizeof(float),
                          "band row pitch must land on 32 B after AlignUp");
            DataCopyExtParams e1, e2, e3;
            e1.blockCount = n1; e1.blockLen = KS * sizeof(float);
            e1.srcStride  = static_cast<int64_t>(STRIP - KS) * sizeof(float);
            e1.dstStride  = DST_GAP; e1.rsv = 0;
            e2 = e1; e2.blockCount = n2;
            e2.srcStride = static_cast<int64_t>(STRIP + 1u - KS) * sizeof(float);
            e3 = e1; e3.blockCount = n3;
            DataCopyPadExtParams<float> bPad(true, 0, PAD_N, NEG);

            for (uint32_t sl = 0; sl < (BFSTAGE >= 2 ? g.nSlices : 0u); ++sl) {
                const uint64_t s0 = base + static_cast<uint64_t>(sl) * TILE_M * STRIP;
                if (n1) DataCopyPad(band[sl * SLOT_W],
                                    sc[s0 + static_cast<uint64_t>(a) * STRIP], e1, bPad);
                if (n2) DataCopyPad(band[static_cast<uint32_t>(c1e - a) * BAND_W + sl * SLOT_W],
                                    sc[s0 + static_cast<uint64_t>(c1e) * STRIP
                                       + static_cast<uint64_t>(co + c1e)], e2, bPad);
                if (n3) DataCopyPad(band[static_cast<uint32_t>(c3b - a) * BAND_W + sl * SLOT_W],
                                    sc[s0 + static_cast<uint64_t>(c3b) * STRIP
                                       + static_cast<uint64_t>(loMax)], e3, bPad);
            }
            SetFlag<HardEvent::MTE2_V>(evM2V);
            WaitFlag<HardEvent::MTE2_V>(evM2V);

            // Eleven vector ops for the whole item, against the rectangle path's
            // 25 slices x NCH chunks x 14 = 700. Both reductions are a single op here
            // because [rows][BAND_W] puts one query's slots on its own row, so
            // Pattern::Reduce::AR already reduces the right axis.
            #if VMATH
            Muls(band, band, scale, rows * BAND_W);
            #endif
            PipeBarrier<PIPE_V>();
            uint32_t shapeB[2] = {rows, BAND_W};
#if SHIFT && VMATH
            // AR 的输出是打包的:每行一个 float,和矩形路径的 ReduceMax(bc[r0], ...) 一样。
            ReduceMax<float, Pattern::Reduce::AR, false>(rmax[r0], band, red, shapeB, true);
#else
            Duplicate(rmax[r0], 0.0f, rows);
#endif
            PipeBarrier<PIPE_V>();
            // 广播前必须 Brcb:Sub 的 src1BlkStride=0 让一个 repeat 的八个块读同一个块,
            // 而那个块要装着该行最大值的八份拷贝。打包的 rmax 直接喂进去是错的 ——
            // 照矩形路径第 818 行的写法,一个字不改。
            #if VMATH
            Brcb(bc[r0 * FP32_BLK], rmax[r0], rows / FP32_BLK, {1, FP32_BLK});
            #endif
            PipeBarrier<PIPE_V>();
            #if VMATH
            for (uint32_t col = 0; col < BAND_W; col += 64u) {
                // 64 elements per repeat is fp32's limit -- the same one the rectangle
                // path hits. BAND_W = 400 leaves a 16-wide tail, handled like the
                // rectangle path's own `cur`.
                const uint64_t cur = BAND_W - col < 64u ? BAND_W - col : 64u;
                Sub(band[col], band[col], bc[r0 * FP32_BLK], cur, rows,
                    BinaryRepeatParams(1, 1, 0, BAND_W / FP32_BLK, BAND_W / FP32_BLK, 1));
            }
            #endif
            PipeBarrier<PIPE_V>();
            #if VMATH
            Exp(band, band, rows * BAND_W);
            #endif
            PipeBarrier<PIPE_V>();
            #if VMATH
            ReduceSum<float, Pattern::Reduce::AR, false>(rsum[r0], band, red, shapeB, true);
            #endif
            PipeBarrier<PIPE_V>();
            #if VMATH
            Cast(bandbf, band, RoundMode::CAST_RINT, rows * BAND_W);
            #endif
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(evVM3);
            WaitFlag<HardEvent::V_MTE3>(evVM3);

            // Scatter back into the rectangle the Cube side reads for PV. Out-of-window
            // columns must be zero, and they are, for two separate reasons: the weight
            // buffer is allocated zeroed by the caller and the scatter never writes
            // those columns, while the SLOT_W - KS pad lanes inside each written burst
            // carry exp(NEG) = 0. Both together reproduce exactly what the rectangle
            // path put there. A caller that hands this kernel a dirty weight buffer
            // breaks the first half of that and nothing will report it.
            //
            // The UB-side srcStride is in 32 B blocks AND is force-aligned:
            // srcStride310 = DivCeil(srcStride*32 + burst, 32) * 32. With a 16 B burst
            // and a 512 B row pitch, 15 gives 15*32 + 16 = 496 -> 512 exactly. That
            // rounding is documented in CopyUbufToGmAlignV2 ("srcstride should be 32B
            // aligned"); the static_assert below is what keeps it from going silent.
            // srcStride310 = DivCeil(srcStride*32 + burst, 32) * 32. Row pitch is
            // BAND_W*2 = 800 B and the burst is 10 B, so 24 gives 24*32 + 10 = 778,
            // which DivCeil lifts to 800 exactly.
            constexpr uint32_t SRC_GAP = BAND_W * sizeof(bfloat16_t) / 32u - 1u;   // 24
            static_assert((SRC_GAP * 32u + KS * sizeof(bfloat16_t) + 31u) / 32u * 32u
                              == BAND_W * sizeof(bfloat16_t),
                          "bandbf row pitch must land on 32 B after the forced align");
            static_assert(SLOT_W * sizeof(bfloat16_t) % 32u == 0,
                          "a BF16 slot must be a whole 32 B block: UB->GM faults otherwise");
            DataCopyExtParams w1, w2, w3;
            w1.blockCount = n1; w1.blockLen = KS * sizeof(bfloat16_t);
            w1.srcStride  = SRC_GAP;
            w1.dstStride  = static_cast<int64_t>(STRIP - KS) * sizeof(bfloat16_t);
            w1.rsv = 0;
            w2 = w1; w2.blockCount = n2;
            w2.dstStride = static_cast<int64_t>(STRIP + 1u - KS) * sizeof(bfloat16_t);
            w3 = w1; w3.blockCount = n3;

            // 权重 scratch 按 (核, w 组) 分区 —— 见 AIC 侧 wBase 处的说明。
            // 分数读继续用 base:分数每项都被 Cube 全量重写,不存在残留问题。
            const uint64_t wbase = (static_cast<uint64_t>(core) * groups + g.w / TILE_M)
                                   * SLICES * TILE_M * STRIP;
            for (uint32_t sl = 0; sl < (BFSTAGE >= 3 ? g.nSlices : 0u); sl += BFALIGN ? 2u : 1u) {
                const uint64_t s0 = wbase + static_cast<uint64_t>(sl) * TILE_M * STRIP;
                if (n1) DataCopyPad(wt[s0 + static_cast<uint64_t>(a) * STRIP],
                                    bandbf[sl * SLOT_W], w1);
                if (n2) DataCopyPad(wt[s0 + static_cast<uint64_t>(c1e) * STRIP
                                       + static_cast<uint64_t>(co + c1e)],
                                    bandbf[static_cast<uint32_t>(c1e - a) * BAND_W + sl * SLOT_W], w2);
                if (n3) DataCopyPad(wt[s0 + static_cast<uint64_t>(c3b) * STRIP
                                       + static_cast<uint64_t>(loMax)],
                                    bandbf[static_cast<uint32_t>(c3b - a) * BAND_W + sl * SLOT_W], w3);
            }
        }
#endif  // BANDFULL
#if !BANDFULL
        // Pass one: the exact row maximum. The strip is 80 wide, not 128, and one
        // Pattern reduce handles the whole tile, so there is no reason to fall back on
        // a Cauchy-Schwarz upper bound the way the Triton kernel has to.
#if SHIFT
        // Chunk-outer / slice-inner. Mask is loaded once per chunk here; rmax and
        // rsum stay correct because every chunk of every slice completes before the
        // next pass starts. Body indentation is left as-is to keep the diff readable.
        for (uint32_t c = 0; c < NCH; ++c) {
            DataCopyPad(mask[r0 * CH],
                        mk[static_cast<uint64_t>(g.w / TILE_M) * TILE_M * STRIP
                           + static_cast<uint64_t>(r0) * STRIP + c * CH],
                        chExt, chPad);
            SetFlag<HardEvent::MTE2_V>(evM2V);
            WaitFlag<HardEvent::MTE2_V>(evM2V);
        for (uint32_t s = 0; s < g.nSlices; ++s) {
            // The chunk is a CH-wide window into a STRIP-wide row-major tile, so this
            // is a strided 2D copy, not a flat one. MTE2 either way, so the existing
            // MTE2_V flag below still covers it.
            // L2PROBE pins the slice index to 0 so every read hits the same 64 KB and
            // cannot leave L2. Results are garbage; this prices GM round-trip traffic
            // against transaction count, which the band probe could not separate.
            DataCopyPad(tile[r0 * CH], sc[base + static_cast<uint64_t>(L2PROBE ? 0u : s) * TILE_M * STRIP
                       + static_cast<uint64_t>(r0) * STRIP + c * CH],
                        chExt, chPad);
            SetFlag<HardEvent::MTE2_V>(evM2V);
            WaitFlag<HardEvent::MTE2_V>(evM2V);
            #if VMATH
            Muls(tile[r0 * CH], tile[r0 * CH], scale, rows * CH);
            #endif
            PipeBarrier<PIPE_V>();
            #if VMATH
            Add(tile[r0 * CH], tile[r0 * CH], mask[r0 * CH], rows * CH);
            #endif
            PipeBarrier<PIPE_V>();
            // The third template parameter is isReuseSource, not anything to do with
            // padding: true lets the API clobber the source as scratch. Pass two reads
            // tile again after its reduce to build the BF16 weights, so it must be false.
            #if VMATH
            ReduceMax<float, Pattern::Reduce::AR, false>(bc[r0], tile[r0 * CH], red, shapeS, true);
            #endif
            PipeBarrier<PIPE_V>();
            #if VMATH
            Max(rmax[r0], rmax[r0], bc[r0], rows);
            #endif
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(evVM2);
            WaitFlag<HardEvent::V_MTE2>(evVM2);
        }
        }
#else
        // Cauchy-Schwarz bound in place of the exact row maximum.
        //
        // The softmax shift cancels exactly between numerator and denominator, so ANY
        // per-row upper bound gives the SAME result. It is not an approximation; a loose
        // bound only costs mantissa bits. And
        //     |q_i . k_j| <= ||q_i|| ||k_j|| <= ||q_i|| * sqrt(D) * max|k|,  sqrt(64) = 8.
        // Masking only ever lowers a score, so a bound taken before the mask still bounds
        // the masked scores.
        //
        // Cost: ONE reduction over TILE_M x D per item, against 25 * NCH reductions over
        // the score tile above. This is also the ONLY form that removes the pass while PV
        // stays a single matmul over all 25 slices: a running maximum would have slice s
        // use m_s and later slices raise it, leaving a correction exp(m_s(i) - m_fin(i))
        // that depends on BOTH row and slice -- an elementwise rescale of the weights,
        // which cannot be hoisted out of one matmul. Flash's running max needs PV
        // accumulated per slice, i.e. 25 cross-core round trips instead of one.
        //
        // obf (TILE_M x D bf16) and outf (TILE_M x D fp32) are both dead at this point --
        // outf is only read after pass 2 writes it -- so neither needs a new buffer.
        {
            uint32_t qOff = ((g.t * lenH + g.h) * lenW + g.w) * strideQk + g.head * D;
            DataCopyExtParams qe;
            qe.blockCount = rows; qe.blockLen = D * sizeof(bfloat16_t);
            qe.srcStride = (strideQk - D) * sizeof(bfloat16_t); qe.dstStride = 0; qe.rsv = 0;
            DataCopyPadExtParams<bfloat16_t> qpad;
            DataCopyPad(obf[r0 * D],
                        q[qOff + static_cast<uint64_t>(r0) * strideQk], qe, qpad);
            SetFlag<HardEvent::MTE2_V>(evM2V);
            WaitFlag<HardEvent::MTE2_V>(evM2V);
            Cast(outf[r0 * D], obf[r0 * D], RoundMode::CAST_NONE, rows * D);
            PipeBarrier<PIPE_V>();
            Mul(outf[r0 * D], outf[r0 * D], outf[r0 * D], rows * D);
            PipeBarrier<PIPE_V>();
            uint32_t shapeQ[2] = {rows, D};
            ReduceSum<float, Pattern::Reduce::AR, false>(rmax[r0], outf[r0 * D], red, shapeQ, true);
            PipeBarrier<PIPE_V>();
            Sqrt(rmax[r0], rmax[r0], rows);
            PipeBarrier<PIPE_V>();
            Muls(rmax[r0], rmax[r0], 8.0f * kAbsMax * scale, rows);
            PipeBarrier<PIPE_V>();
        }
#endif

#if PHASE == 26
        // Is the row maximum itself right? An inf downstream means some row of rmax is
        // still at its NEG initialiser, which would mean ReduceMax<AR> does not land
        // where this code assumes.
        SetFlag<HardEvent::V_MTE3>(evVM3);
        WaitFlag<HardEvent::V_MTE3>(evVM3);
        DataCopy(den[static_cast<uint64_t>(core) * TILE_M + r0], rmax[r0], rows);
        SetFlag<HardEvent::MTE3_V>(evM3V);
        WaitFlag<HardEvent::MTE3_V>(evM3V);
        CrossCoreSetFlag<XMODE, PIPE_MTE3>(FLAG_SM);
        continue;
#endif
        // Pass two: exp, the denominator, and the BF16 weights the Cube side reads.
        #if VMATH
        Brcb(brc[r0 * FP32_BLK], rmax[r0], rows / FP32_BLK, {1, FP32_BLK});
        #endif
        PipeBarrier<PIPE_V>();
#if PHASE == 27
        // brc[j] should be rmax[j / 8] for the first 64 slots: Brcb expands eight source
        // elements per repeat into eight whole 32-byte blocks.
        SetFlag<HardEvent::V_MTE3>(evVM3);
        WaitFlag<HardEvent::V_MTE3>(evVM3);
        DataCopy(den[static_cast<uint64_t>(core) * TILE_M + r0], brc[r0 * FP32_BLK], rows);
        SetFlag<HardEvent::MTE3_V>(evM3V);
        WaitFlag<HardEvent::MTE3_V>(evM3V);
        CrossCoreSetFlag<XMODE, PIPE_MTE3>(FLAG_SM);
        continue;
#endif
        // Chunk-outer / slice-inner. Mask is loaded once per chunk here; rmax and
        // rsum stay correct because every chunk of every slice completes before the
        // next pass starts. Body indentation is left as-is to keep the diff readable.
        for (uint32_t c = 0; c < NCH; ++c) {
            DataCopyPad(mask[r0 * CH],
                        mk[static_cast<uint64_t>(g.w / TILE_M) * TILE_M * STRIP
                           + static_cast<uint64_t>(r0) * STRIP + c * CH],
                        chExt, chPad);
            SetFlag<HardEvent::MTE2_V>(evM2V);
            WaitFlag<HardEvent::MTE2_V>(evM2V);
        for (uint32_t s = 0; s < g.nSlices; ++s) {
            // The chunk is a CH-wide window into a STRIP-wide row-major tile, so this
            // is a strided 2D copy, not a flat one. MTE2 either way, so the existing
            // MTE2_V flag below still covers it.
#if BAND
            // Band-extraction TRAFFIC PROBE. Row i's in-window columns are
            // [c0(i), c0(i)+5) with c0(i) = i + cOffset in the affine interior, so the
            // band element (i, dw) sits at i*(STRIP+1) + cOffset + dw: for a fixed row
            // the five are contiguous, and consecutive rows are (STRIP+1) floats apart.
            // One strided copy per slice therefore fetches the whole band.
            //
            // blockLen is 32 B, not 20 B: five floats are the useful payload but MTE2's
            // granule is 32 B, so 3 floats per row are paid for and thrown away. That
            // 1.6x waste is the thing this probe exists to price -- the paper saving is
            // 1.6 MB -> 100 KB per item (16x), and the question is how much of it the
            // granule gives back.
            //
            // cOffset is pinned to 0 and the clamped end rows are ignored: this measures
            // TRAFFIC ONLY and its outputs are not checked. It must never run with
            // VMATH=1 and be read as a result.
            {
                DataCopyExtParams be;
                be.blockCount = rows; be.blockLen = 8 * sizeof(float);
                be.srcStride = (STRIP + 1) * sizeof(float) - 8 * sizeof(float);
                be.dstStride = 0; be.rsv = 0;
                DataCopyPad(tile[r0 * 8],
                            sc[base + static_cast<uint64_t>(s) * TILE_M * STRIP
                               + static_cast<uint64_t>(r0) * (STRIP + 1)],
                            be, chPad);
            }
#else
            // L2PROBE pins the slice index to 0 so every read hits the same 64 KB and
            // cannot leave L2. Results are garbage; this prices GM round-trip traffic
            // against transaction count, which the band probe could not separate.
            DataCopyPad(tile[r0 * CH], sc[base + static_cast<uint64_t>(L2PROBE ? 0u : s) * TILE_M * STRIP
                       + static_cast<uint64_t>(r0) * STRIP + c * CH],
                        chExt, chPad);
#endif
            SetFlag<HardEvent::MTE2_V>(evM2V);
            WaitFlag<HardEvent::MTE2_V>(evM2V);
            #if VMATH
            Muls(tile[r0 * CH], tile[r0 * CH], scale, rows * CH);
            #endif
            PipeBarrier<PIPE_V>();
            #if VMATH
            Add(tile[r0 * CH], tile[r0 * CH], mask[r0 * CH], rows * CH);
            #endif
            PipeBarrier<PIPE_V>();
            // One value per row broadcast across the row: src1BlkStride 0 makes all
            // eight blocks of a repeat read the same block, and that block holds eight
            // copies of the row's maximum thanks to Brcb.
            // fp32 fits 8 blocks x 8 floats = 64 elements in one repeat, so a mask of
            // STRIP=80 is out of range and the columns must be walked in chunks of 64
            // (api-repeat-limits.md's SubWithBroadcast does exactly this). src1 is not
            // offset by col: the row's maximum does not depend on the column.
            for (uint32_t col = 0; col < CH; col += 64) {
                uint32_t cur = (CH - col) < 64 ? (CH - col) : 64;
                #if VMATH
                Sub(tile[r0 * CH + col], tile[r0 * CH + col], brc[r0 * FP32_BLK], cur, rows,
                    BinaryRepeatParams(1, 1, 0, CH / FP32_BLK, CH / FP32_BLK, 1));
                #endif
            }
            PipeBarrier<PIPE_V>();
#if PHASE == 30
            Adds(rmax, tile, 0.0f, TILE_M);
            PipeBarrier<PIPE_V>();
#endif
            #if VMATH
            Exp(tile[r0 * CH], tile[r0 * CH], rows * CH);
            #endif
            PipeBarrier<PIPE_V>();
            LocalTensor<float> part = outf;   // reused: the accumulator is zeroed again below
            #if VMATH
            ReduceSum<float, Pattern::Reduce::AR, false>(part[r0], tile[r0 * CH], red, shapeS, true);
            #endif
            PipeBarrier<PIPE_V>();
            #if VMATH
            Add(rsum[r0], rsum[r0], part[r0], rows);
            #endif
            PipeBarrier<PIPE_V>();
            #if VMATH
            Cast(wbf[r0 * CH], tile[r0 * CH], RoundMode::CAST_RINT, rows * CH);
            #endif
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(evVM3);
            WaitFlag<HardEvent::V_MTE3>(evVM3);
            DataCopyPad(wt[base + static_cast<uint64_t>(s) * TILE_M * STRIP
                           + static_cast<uint64_t>(r0) * STRIP + c * CH],
                        wbf[r0 * CH], wExt);
            SetFlag<HardEvent::MTE3_V>(evM3V);
            WaitFlag<HardEvent::MTE3_V>(evM3V);
            // The next slice's MTE2 load must not overwrite tile while this slice's Exp
            // and Cast are still reading it. Pass one got this barrier; pass two did not,
            // and the symptom was non-deterministic: the inf positions and counts moved
            // between two runs of the same binary, which an addressing bug cannot do.
            SetFlag<HardEvent::V_MTE2>(evVM2);
            WaitFlag<HardEvent::V_MTE2>(evVM2);
        }
        }
#if PHASE == 30
        SetFlag<HardEvent::V_MTE3>(evVM3);
        WaitFlag<HardEvent::V_MTE3>(evVM3);
        DataCopy(den[static_cast<uint64_t>(core) * TILE_M + r0], rmax[r0], rows);
        SetFlag<HardEvent::MTE3_V>(evM3V);
        WaitFlag<HardEvent::MTE3_V>(evM3V);
        CrossCoreSetFlag<XMODE, PIPE_MTE3>(FLAG_SM);
        continue;
#endif
#endif  // !BANDFULL
        CrossCoreSetFlag<XMODE, PIPE_MTE3>(FLAG_SM);
#if PHASE < 3
        SetFlag<HardEvent::V_MTE3>(evVM3);
        WaitFlag<HardEvent::V_MTE3>(evVM3);
        DataCopy(den[static_cast<uint64_t>(core) * TILE_M + r0], rsum[r0], rows);
        SetFlag<HardEvent::MTE3_V>(evM3V);
        WaitFlag<HardEvent::MTE3_V>(evM3V);
        continue;
#endif
        CrossCoreWaitFlag<XMODE>(FLAG_PV);

        // Normalise. The division is deferred to here because PV is linear in the
        // weights, so dividing its output by the denominator is the same as dividing
        // the weights -- and this way it costs one pass over [TILE_M][D] instead of 25
        // passes over [TILE_M][STRIP].
        {
            DataCopyExtParams er;
            er.blockCount = rows; er.blockLen = D * sizeof(float);
            er.srcStride = (OUTN - D) * sizeof(float); er.dstStride = 0; er.rsv = 0;
            DataCopyPad(outf[r0 * D], acc[aBase + static_cast<uint64_t>(r0) * OUTN], er,
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(evM2V);
            WaitFlag<HardEvent::MTE2_V>(evM2V);
        }
        #if VMATH
        Brcb(brc[r0 * FP32_BLK], rsum[r0], rows / FP32_BLK, {1, FP32_BLK});
        #endif
        PipeBarrier<PIPE_V>();
        Div(outf[r0 * D], outf[r0 * D], brc[r0 * FP32_BLK], D, rows,
            BinaryRepeatParams(1, 1, 0, D / FP32_BLK, D / FP32_BLK, 1));
        PipeBarrier<PIPE_V>();
        Cast(obf[r0 * D], outf[r0 * D], RoundMode::CAST_RINT, rows * D);
        PipeBarrier<PIPE_V>();
        {
            // The output is this kernel's own contiguous allocation, so its width stride is
            // heads*D by construction -- it must not be tied to an input's stride, which
            // production sets independently (Q/K 256 vs V 768 in the traced layout).
            uint32_t oOff = ((g.t * lenH + g.h) * lenW + g.w + r0) * (heads * D) + g.head * D;
            DataCopyExtParams eo;
            eo.blockCount = rows; eo.blockLen = D * sizeof(bfloat16_t);
            eo.srcStride = 0;
            eo.dstStride = (heads * D - D) * sizeof(bfloat16_t);
            eo.rsv = 0;
            SetFlag<HardEvent::V_MTE3>(evVM3);
            WaitFlag<HardEvent::V_MTE3>(evVM3);
            DataCopyPad(o[oOff], obf[r0 * D], eo);
            SetFlag<HardEvent::MTE3_V>(evM3V);
            WaitFlag<HardEvent::MTE3_V>(evM3V);
        }
        SetFlag<HardEvent::V_MTE3>(evVM3);
        WaitFlag<HardEvent::V_MTE3>(evVM3);
        DataCopy(den[static_cast<uint64_t>(core) * TILE_M + r0], rsum[r0], rows);
        SetFlag<HardEvent::MTE3_V>(evM3V);
        WaitFlag<HardEvent::MTE3_V>(evM3V);
        // This core is done with its scratch; the Cube side may take the next item.
#if PHASE >= 3
        CrossCoreSetFlag<XMODE, PIPE_MTE3>(FLAG_FREE);
#endif
    }
}

}  // namespace na3d

extern "C" __global__ __aicore__ void na3d_mm(
    GM_ADDR qGm, GM_ADDR kGm, GM_ADDR vGm, GM_ADDR oGm,
    GM_ADDR scoreGm, GM_ADDR weightGm, GM_ADDR accGm, GM_ADDR denomGm, GM_ADDR maskGm,
    uint32_t lenT, uint32_t lenH, uint32_t lenW, uint32_t heads,
    uint32_t strideQk, uint32_t strideV, float scale, float kAbsMax)
{
    // One Cube core paired with two vector cores. Without this the launch does not
    // schedule the halves together and every CrossCoreSetFlag waits for a partner that
    // was never created -- a hang with no fault code. It has to sit in the __global__
    // entry, which is why the entry is not simply inside the namespace.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    na3d::na3dBody(qGm, kGm, vGm, oGm, scoreGm, weightGm, accGm, denomGm, maskGm,
                   lenT, lenH, lenW, heads, strideQk, strideV, scale, kAbsMax);
}

extern "C" void na3d_mm_launch(uint32_t blockDim, void *stream, uint8_t *qp, uint8_t *kp,
                               uint8_t *vp, uint8_t *op, uint8_t *scp, uint8_t *wp,
                               uint8_t *ap, uint8_t *dp, uint8_t *mp, uint32_t lenT,
                               uint32_t lenH, uint32_t lenW, uint32_t heads,
                               uint32_t strideQk, uint32_t strideV, float scale,
    float kAbsMax)
{
    na3d_mm<<<blockDim, nullptr, stream>>>(qp, kp, vp, op, scp, wp, ap, dp, mp,
                                           lenT, lenH, lenW, heads, strideQk, strideV,
                                           scale, kAbsMax);
}
