// 验证 MIX 重构的第一步:Matmul 的 C 能不能落在 L1,然后经 L1->UB 交给向量核。
// 依据是 matmul_client.h:997 的断言
//     ASSERT((PhyPosIsL1(C_TYPE::pos)) && "IterateAll LocalTensor only supports L1 Buffer(A1/B1)")
// 参数名叫 ubCmatrix,断言说只支持 L1 —— 名字和断言矛盾,所以必须实测。
//
// 形状用真实 tile:M=64(TILE_M) N=80(STRIP) K=64(D),分数块 20 KB。
// L1 共 512 KB(二分实测 + fillTiling 注释里的设计参考,两个来源一致),
// 所以这 20 KB 要和 Matmul 自己的 L1 暂存共存 —— 这也是本次要测的。
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
using namespace AscendC;

namespace mml1 {

constexpr uint32_t M = 64, N = 80, K = 64;
constexpr uint32_t CELLS = M * N;                       // 5120 float = 20 KB
constexpr uint32_t CBLK  = CELLS * sizeof(float) / 32;  // 640 个 32B 块
constexpr float    SENT  = -7777.0f;
constexpr uint16_t FLAG_READY = 0, FLAG_DONE = 1;
constexpr uint8_t  XMODE = 0x2;

constexpr MatmulConfig CFG = GetNormalConfig();
using AT = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
using BT = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
// 这一行是整个验证的主题:C 声明在 A1(L1)而不是 GM。
using CT = matmul::MatmulType<L1DST ? TPosition::A1 : TPosition::GM, CubeFormat::ND, float>;

__aicore__ inline void tiling(TCubeTiling &t)
{
    t.usedCoreNum = 1;
    t.M = M; t.N = N; t.Ka = K; t.Kb = K;
    t.singleCoreM = M; t.singleCoreN = N; t.singleCoreK = K;
    uint32_t bn = N;
    while (M * bn * 4u > 128u * 1024u || K * bn * 2u > 64u * 1024u) { bn >>= 1; }
    ASSERT(bn >= 16 && (N % bn) == 0);
    t.baseM = M; t.baseN = bn; t.baseK = K;
    t.stepM = 1; t.stepN = 1; t.stepKa = 1; t.stepKb = 1;
    // 字段集与 na3d_mm.cpp 的 fillTiling 一字不差。TCubeTiling 是未初始化的栈内存,
    // 所以"多设"和"少设"都会出事:我第一版漏了 isBias(未初始化的 bias 标志)、
    // 又自己发明了 dbL0C / shareMode / shareL1Size / shareL0CSize 四个,
    // 结果连 C 落 GM 的对照臂都一个字没写出来(哨兵 5120/5120 全残留)。
    t.depthA1 = 1; t.depthB1 = 1;
    t.isBias = 0;  t.iterateOrder = 0;
    t.dbL0A = 1;   t.dbL0B = 1;
}

__aicore__ inline void body(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR oGm, GM_ADDR scGm)
{
    GlobalTensor<bfloat16_t> a, b;
    GlobalTensor<float> o, sc;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(aGm));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bGm));
    o.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(oGm));
    sc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scGm));

    if ASCEND_IS_AIV {
        TPipe pipe;
        TBuf<TPosition::VECCALC> ubB; pipe.InitBuffer(ubB, CELLS * sizeof(float));
        LocalTensor<float> ub = ubB.Get<float>();
        Duplicate(ub, SENT, CELLS);            // 哨兵:没传成功就会原样出现在输出里
        PipeBarrier<PIPE_V>();
        CrossCoreSetFlag<XMODE, PIPE_V>(FLAG_READY);
        CrossCoreWaitFlag<XMODE>(FLAG_DONE);
        if (GetSubBlockIdx() == 0) { DataCopy(o, ub, CELLS); }
        return;
    }

    if ASCEND_IS_AIC {
        TPipe pipe;
        // AIC 没有自己的 UB,但 CopyCbufToUbuf 要一个 UB 地址 —— 那是 AIV 地址空间里的
        // 偏移。l1probe 实测:两侧按同序各分配同样的 TBuf,偏移就精确对齐(图案落在 0,
        // 不是落在别处)。所以这里必须先分配 ubB,顺序和大小都与 AIV 侧一致,再建 Matmul。
        TBuf<TPosition::VECCALC> ubB; pipe.InitBuffer(ubB, CELLS * sizeof(float));
        LocalTensor<float> ubMirror = ubB.Get<float>();
        matmul::Matmul<AT, BT, CT, CT, CFG> mm;
        TCubeTiling t; tiling(t);
        mm.Init(&t, &pipe);
        // 分数块的 L1 落点。必须在 Matmul 自己的 L1 暂存之外还放得下。
        TBuf<TPosition::A1> scoreB; pipe.InitBuffer(scoreB, CELLS * sizeof(float));
        LocalTensor<float> scoreL1 = scoreB.Get<float>();

        CrossCoreWaitFlag<XMODE>(FLAG_READY);
        // 正控制:我一直在推断"AIC 走到了 matmul 而 matmul 没写出来",没验过。
        // 这个标量写出现 => AIC 到了且 sc 可写,病在 matmul;不出现 => AIC 没跑到这儿。
        sc.SetValue(1, 4242.0f);
        DataCacheCleanAndInvalid<float, CacheLine::ENTIRE_DATA_CACHE>(sc);
        mm.SetOrgShape(M, N, K, K);
        mm.SetTensorA(a);
        mm.SetTensorB(b, true);              // 转置由运行期实参选,不是模板参数(见 na3d 注释)
        mm.SetSingleShape(M, N, K);
#if L1DST
        mm.template IterateAll<false>(scoreL1);
        const int32_t e = GetTPipePtr()->FetchEventID(HardEvent::FIX_MTE1);
        SetFlag<HardEvent::FIX_MTE1>(e);
        WaitFlag<HardEvent::FIX_MTE1>(e);
        // FIX_MTE1:Fixpipe 把 L0C 写进 L1,MTE1 才能读它。枚举里确有这个事件
        // (HardEvent 与 HardEventAic 都有),不是我编的。
        CopyCbufToUbuf<float, 0>(reinterpret_cast<__ubuf__ float*>(ubMirror.GetPhyAddr()),
                                 reinterpret_cast<__cbuf__ float*>(scoreL1.GetPhyAddr()),
                                 1, CBLK, 0, 0);
#else
        // 对照臂:老路径,C 落 GM。证明 host 侧的参考值和搬运链本身是对的。
        mm.template IterateAll<false>(sc);
#endif
        mm.End();
        CrossCoreSetFlag<XMODE, PIPE_MTE1>(FLAG_DONE);
        return;
    }
}

}  // namespace mml1

extern "C" __global__ __aicore__ void mml1k(GM_ADDR a, GM_ADDR b, GM_ADDR o, GM_ADDR sc)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    mml1::body(a, b, o, sc);
}

extern "C" void mml1k_launch(uint32_t blockDim, void *stream,
                             uint8_t *a, uint8_t *b, uint8_t *o, uint8_t *sc)
{
    mml1k<<<blockDim, nullptr, stream>>>(a, b, o, sc);
}
