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

extern "C" __global__ __aicore__ void na3d_mm(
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
    uint32_t strideQk, uint32_t strideV, float scale)
{
    // One Cube core paired with two vector cores. Without this the launch does not
    // schedule the halves together and every CrossCoreSetFlag waits for a partner that
    // was never created -- a hang with no fault code.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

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
        matmul::Matmul<QkA, QkB, QkC, QkC, NA_CFG> mmQk;
        matmul::Matmul<PvA, PvB, PvC, PvC, NA_CFG> mmPv;
        TCubeTiling tQk, tPv;
        fillTiling(tQk, TILE_M, STRIP, D);
        fillTiling(tPv, TILE_M, D, STRIP);
        mmQk.Init(&tQk, &pipe);
        mmPv.Init(&tPv, &pipe);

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
#if PHASE >= 2
            CrossCoreSetFlag<XMODE, PIPE_FIX>(FLAG_QK);
            CrossCoreWaitFlag<XMODE>(FLAG_SM);
#endif
#if PHASE < 3
            continue;
#endif

            uint64_t wBase = static_cast<uint64_t>(core) * SLICES * TILE_M * STRIP;
            uint64_t aBase = static_cast<uint64_t>(core) * TILE_M * OUTN;
            for (uint32_t s = 0; s < g.nSlices; ++s) {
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
    TBuf<TPosition::VECCALC> maskB; pipe.InitBuffer(maskB, TILE_M * STRIP * sizeof(float));
    TBuf<TPosition::VECCALC> tileB; pipe.InitBuffer(tileB, TILE_M * STRIP * sizeof(float));
    TBuf<TPosition::VECCALC> wB;    pipe.InitBuffer(wB, TILE_M * STRIP * sizeof(bfloat16_t));
    TBuf<TPosition::VECCALC> rowB;  pipe.InitBuffer(rowB, TILE_M * FP32_BLK * sizeof(float));
    TBuf<TPosition::VECCALC> sumB;  pipe.InitBuffer(sumB, TILE_M * FP32_BLK * sizeof(float));
    TBuf<TPosition::VECCALC> bcB;   pipe.InitBuffer(bcB, TILE_M * FP32_BLK * sizeof(float));
    TBuf<TPosition::VECCALC> outB;  pipe.InitBuffer(outB, TILE_M * D * sizeof(float));
    TBuf<TPosition::VECCALC> obfB;  pipe.InitBuffer(obfB, TILE_M * D * sizeof(bfloat16_t));
    TBuf<TPosition::VECCALC> redB;  pipe.InitBuffer(redB, 32 * 1024);
    LocalTensor<float> mask = maskB.Get<float>();
    LocalTensor<float> tile = tileB.Get<float>();
    LocalTensor<bfloat16_t> wbf = wB.Get<bfloat16_t>();
    LocalTensor<float> rmax = rowB.Get<float>();
    LocalTensor<float> rsum = sumB.Get<float>();
    LocalTensor<float> bc = bcB.Get<float>();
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
    uint32_t shapeS[2] = {rows, STRIP};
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
        DataCopy(mask, mk[static_cast<uint64_t>(g.w / TILE_M) * TILE_M * STRIP],
                 TILE_M * STRIP);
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

#if PHASE == 2
        CrossCoreSetFlag<XMODE, PIPE_MTE3>(FLAG_SM);
        continue;
#endif
        // Pass one: the exact row maximum. The strip is 80 wide, not 128, and one
        // Pattern reduce handles the whole tile, so there is no reason to fall back on
        // a Cauchy-Schwarz upper bound the way the Triton kernel has to.
        for (uint32_t s = 0; s < g.nSlices; ++s) {
            DataCopy(tile[r0 * STRIP],
                     sc[base + static_cast<uint64_t>(s) * TILE_M * STRIP + r0 * STRIP],
                     rows * STRIP);
            SetFlag<HardEvent::MTE2_V>(evM2V);
            WaitFlag<HardEvent::MTE2_V>(evM2V);
            #if VMATH
            Muls(tile[r0 * STRIP], tile[r0 * STRIP], scale, rows * STRIP);
            #endif
            PipeBarrier<PIPE_V>();
            #if VMATH
            Add(tile[r0 * STRIP], tile[r0 * STRIP], mask[r0 * STRIP], rows * STRIP);
            #endif
            PipeBarrier<PIPE_V>();
            // The third template parameter is isReuseSource, not anything to do with
            // padding: true lets the API clobber the source as scratch. Pass two reads
            // tile again after its reduce to build the BF16 weights, so it must be false.
            #if VMATH
            ReduceMax<float, Pattern::Reduce::AR, false>(bc[r0], tile[r0 * STRIP], red, shapeS, true);
            #endif
            PipeBarrier<PIPE_V>();
            #if VMATH
            Max(rmax[r0], rmax[r0], bc[r0], rows);
            #endif
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(evVM2);
            WaitFlag<HardEvent::V_MTE2>(evVM2);
        }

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
        LocalTensor<float> brc = bc;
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
        for (uint32_t s = 0; s < g.nSlices; ++s) {
            DataCopy(tile[r0 * STRIP],
                     sc[base + static_cast<uint64_t>(s) * TILE_M * STRIP + r0 * STRIP],
                     rows * STRIP);
            SetFlag<HardEvent::MTE2_V>(evM2V);
            WaitFlag<HardEvent::MTE2_V>(evM2V);
            #if VMATH
            Muls(tile[r0 * STRIP], tile[r0 * STRIP], scale, rows * STRIP);
            #endif
            PipeBarrier<PIPE_V>();
            #if VMATH
            Add(tile[r0 * STRIP], tile[r0 * STRIP], mask[r0 * STRIP], rows * STRIP);
            #endif
            PipeBarrier<PIPE_V>();
            // One value per row broadcast across the row: src1BlkStride 0 makes all
            // eight blocks of a repeat read the same block, and that block holds eight
            // copies of the row's maximum thanks to Brcb.
            // fp32 fits 8 blocks x 8 floats = 64 elements in one repeat, so a mask of
            // STRIP=80 is out of range and the columns must be walked in chunks of 64
            // (api-repeat-limits.md's SubWithBroadcast does exactly this). src1 is not
            // offset by col: the row's maximum does not depend on the column.
            for (uint32_t col = 0; col < STRIP; col += 64) {
                uint32_t cur = (STRIP - col) < 64 ? (STRIP - col) : 64;
                #if VMATH
                Sub(tile[r0 * STRIP + col], tile[r0 * STRIP + col], brc[r0 * FP32_BLK], cur, rows,
                    BinaryRepeatParams(1, 1, 0, STRIP / FP32_BLK, STRIP / FP32_BLK, 1));
                #endif
            }
            PipeBarrier<PIPE_V>();
#if PHASE == 30
            Adds(rmax, tile, 0.0f, TILE_M);
            PipeBarrier<PIPE_V>();
#endif
            #if VMATH
            Exp(tile[r0 * STRIP], tile[r0 * STRIP], rows * STRIP);
            #endif
            PipeBarrier<PIPE_V>();
            LocalTensor<float> part = outf;   // reused: the accumulator is zeroed again below
            #if VMATH
            ReduceSum<float, Pattern::Reduce::AR, false>(part[r0], tile[r0 * STRIP], red, shapeS, true);
            #endif
            PipeBarrier<PIPE_V>();
            #if VMATH
            Add(rsum[r0], rsum[r0], part[r0], rows);
            #endif
            PipeBarrier<PIPE_V>();
            #if VMATH
            Cast(wbf[r0 * STRIP], tile[r0 * STRIP], RoundMode::CAST_RINT, rows * STRIP);
            #endif
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(evVM3);
            WaitFlag<HardEvent::V_MTE3>(evVM3);
            DataCopy(wt[base + static_cast<uint64_t>(s) * TILE_M * STRIP + r0 * STRIP],
                     wbf[r0 * STRIP], rows * STRIP);
            SetFlag<HardEvent::MTE3_V>(evM3V);
            WaitFlag<HardEvent::MTE3_V>(evM3V);
            // The next slice's MTE2 load must not overwrite tile while this slice's Exp
            // and Cast are still reading it. Pass one got this barrier; pass two did not,
            // and the symptom was non-deterministic: the inf positions and counts moved
            // between two runs of the same binary, which an addressing bug cannot do.
            SetFlag<HardEvent::V_MTE2>(evVM2);
            WaitFlag<HardEvent::V_MTE2>(evVM2);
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

extern "C" void na3d_mm_launch(uint32_t blockDim, void *stream, uint8_t *qp, uint8_t *kp,
                               uint8_t *vp, uint8_t *op, uint8_t *scp, uint8_t *wp,
                               uint8_t *ap, uint8_t *dp, uint8_t *mp, uint32_t lenT,
                               uint32_t lenH, uint32_t lenW, uint32_t heads,
                               uint32_t strideQk, uint32_t strideV, float scale)
{
    na3d_mm<<<blockDim, nullptr, stream>>>(qp, kp, vp, op, scp, wp, ap, dp, mp,
                                           lenT, lenH, lenW, heads, strideQk, strideV,
                                           scale);
}
