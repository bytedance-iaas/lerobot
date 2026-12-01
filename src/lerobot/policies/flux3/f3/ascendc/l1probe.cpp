// L1 跨核可见性探针。回答三个问题,每个都带正负控制:
//   Q1  AIC 发起的 CopyCbufToUbuf 有没有落进 AIV 的 UB
//   Q2  AIV 发起的 CopyUbufToCbuf 有没有落进 AIC 看得见的 L1
//   Q3  AIC 手里的 UB 偏移,和 AIV 看到的同一个偏移,是不是同一个地方
//
// Q3 是关键:AIC 自己没有 UB,它给出的地址必然是 AIV 地址空间里的偏移,而"两边偏移
// 对齐"纯粹是假设。所以 UB 探测区开 4 倍大、全填哨兵、AIV 把整个区倒出来 ——
// host 据此报出图案落在哪个偏移(0 = 如所想,别处 = 不对齐,没有 = 根本没传)。
#include "kernel_operator.h"
using namespace AscendC;

namespace l1p {

// 这里原来是 static_assert(__MIX_CORE_AIC_RATION__ != 1, ...),编不过:
//   error: use of undeclared identifier '__MIX_CORE_AIC_RATION__'
// 这个失败本身就是结果。那个宏在默认编译下根本不存在,而头文件的门写的是
//   DataCopyUB2L1Impl:  #if KFC_C310_SSBUF == 1 || __MIX_CORE_AIC_RATION__ != 1
//   DataCopyL12UBImpl:  #if __MIX_CORE_AIC_RATION__ != 1
// 预处理器里未定义的宏求值为 0,于是 0 != 1 恒真 —— 直通一直在编,而这
// **完全不能**说明 AIC:AIV 比例是对的。那句 "unsupported ... when AIC:AIV
// ratio is 1:1" 的保护在默认编译下是空的。CANN 自己也不一致:
// kernel_operator_sync_impl.h:163 那处写的是 #if defined(...) && ... == 1。
//
// 所以这里只报告状态,不断言。能不能真的跨核看见,由下面五个运行期臂回答。
#ifdef __MIX_CORE_AIC_RATION__
#  if __MIX_CORE_AIC_RATION__ == 1
#    error "AIC:AIV = 1:1 —— L1<->UB 直通不存在"
#  endif
#  pragma message("__MIX_CORE_AIC_RATION__ 已定义且不等于 1")
#else
#  pragma message("__MIX_CORE_AIC_RATION__ 未定义 -> 头文件的 #if ...!=1 恒真,直通照编")
#endif
#ifdef KFC_C310_SSBUF
#  pragma message("KFC_C310_SSBUF 已定义")
#endif
static_assert(SUBID < 2, "AIC:AIV = 1:2 时 subBlockId 只能是 0 或 1");

constexpr uint32_t PAT_N  = 256;                  // 图案 256 float = 1 KB
constexpr uint32_t PAT_B  = PAT_N * 4 / 32;       // 32 个 32B 块(blockLen 的单位)
constexpr uint32_t ZONE_N = PAT_N * 4;            // UB 探测区 = 4 倍图案
constexpr float    SENT   = -7777.0f;

constexpr uint16_t FLAG_UB_READY = 0;   // AIV -> AIC:哨兵已填好
constexpr uint16_t FLAG_DONE     = 1;   // AIC -> AIV:拷贝已做
constexpr uint8_t  XMODE = 0x2;         // 两个子核共享 flag id,AND 语义(照 na3d)

__aicore__ inline void body(GM_ADDR patGm, GM_ADDR outGm)
{
    GlobalTensor<float> pat, out;
    pat.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(patGm));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outGm));

    TPipe pipe;
    // 两侧按同一顺序分配同样大小的 buffer,好让 UB 偏移对齐。这是假设,Q3 要测它。
    TBuf<TPosition::VECCALC> ubB;  pipe.InitBuffer(ubB, ZONE_N * sizeof(float));
    // L1KB 用来问硬件 L1 有多大 —— 头文件里只有 GetUBSizeInBytes(),没有 L1 的对应物,
    // 而 MIX 的设计取决于 25 片分数(每片 64x80 fp32 = 20.5 KB,共 512 KB)装不装得下。
    TBuf<TPosition::A1>      l1B;  pipe.InitBuffer(l1B, L1KB * 1024u);
    static_assert(L1KB * 1024u >= PAT_N * sizeof(float), "L1 区至少要装得下图案");
    LocalTensor<float> ub = ubB.Get<float>();
    LocalTensor<float> l1 = l1B.Get<float>();

    if ASCEND_IS_AIV {
        const uint32_t sub = GetSubBlockIdx();
        Duplicate(ub, SENT, ZONE_N);
        PipeBarrier<PIPE_V>();
        CrossCoreSetFlag<XMODE, PIPE_V>(FLAG_UB_READY);
#if ARM == 4
        // 反向(Q2):AIV 把图案写进 L1,再让 AIC 推回来。先放图案进 UB 的后半区。
        // 用 Duplicate 而不是 SetValue:SetValue 走 PIPE_S,屏障就得是 S_MTE3 而不是
        // V_MTE3。换成向量填充,流水关系没有歧义。
        Duplicate(ub[ZONE_N / 2], 2000.0f, PAT_N);
        PipeBarrier<PIPE_V>();
        const int32_t ev = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
        SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
        CopyUbufToCbuf<float>(reinterpret_cast<__cbuf__ float*>(l1.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ float*>(ub[ZONE_N / 2].GetPhyAddr()),
                              1, PAT_B, 0, 0);
        CrossCoreSetFlag<XMODE, PIPE_MTE3>(FLAG_UB_READY);
#endif
        CrossCoreWaitFlag<XMODE>(FLAG_DONE);
        DataCopy(out[static_cast<uint64_t>(sub) * ZONE_N], ub, ZONE_N);
        return;
    }

    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<XMODE>(FLAG_UB_READY);
#if ARM == 4
        CrossCoreWaitFlag<XMODE>(FLAG_UB_READY);   // 等 AIV 的 UB->L1 落地
#endif
#if ARM != 3 && ARM != 4
        // GM -> L1 是已知可用的路径,作为 L1 写入侧的正控制。
        // L1TAIL=1 时写到 L1 区的**尾部**。只碰头部的话,InitBuffer 要多大都"通过" ——
        // 越界那部分从来没被行使。实测:不加这个,64..1024 KB 八档全过。
        DataCopy(l1[L1TAIL ? (L1KB * 256u - PAT_N) : 0u], pat, PAT_N);
        const int32_t e = GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE1);
        SetFlag<HardEvent::MTE2_MTE1>(e);
        WaitFlag<HardEvent::MTE2_MTE1>(e);
#endif
#if ARM != 2
        // 直接调低层,绕开那个会悄悄改走 GM 的包装器。blockLen 单位是 32B 块。
        CopyCbufToUbuf<float, SUBID>(
            reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr()),
            reinterpret_cast<__cbuf__ float*>(l1[L1TAIL ? (L1KB * 256u - PAT_N) : 0u].GetPhyAddr()),
            1, PAT_B, 0, 0);
#endif
        CrossCoreSetFlag<XMODE, PIPE_MTE1>(FLAG_DONE);
        return;
    }
}

}  // namespace l1p

extern "C" __global__ __aicore__ void l1probe(GM_ADDR pat, GM_ADDR out)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    l1p::body(pat, out);
}

extern "C" void l1probe_launch(uint32_t blockDim, void *stream, uint8_t *pat, uint8_t *out)
{
    l1probe<<<blockDim, nullptr, stream>>>(pat, out);
}
