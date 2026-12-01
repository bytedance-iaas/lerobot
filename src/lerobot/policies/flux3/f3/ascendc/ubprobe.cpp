// UB 容量二分。整晚我按 192 KB 算账,出处只是 na3d_mm.cpp 里 fillTiling 的一句注释;
// 而 TileKernels 的 config.py 写 get_max_ub_per_vector_core() = 216 KB(SIMT)/248 KB,
// 且 216 KB = 221184 B 正好等于 Triton 编译配置里的 shared_mem_dynamic_size。
// 三个来源两个数,而这个数现在是 MIX 窗口大小的约束主项 —— 必须实测。
//
// 关键教训(L1 那次):只碰缓冲区**头部**的探针是瞎的 —— 八个档位全"通过"到 1024 KB,
// 因为它只写了头 1 KB。所以这里必须写/读**尾部**,并带一个必挂的对照档。
#include "kernel_operator.h"
using namespace AscendC;

namespace ubp {
constexpr uint32_t PAT_N = 256;              // 1 KB 图案
constexpr float    SENT  = -7777.0f;

__aicore__ inline void body(GM_ADDR patGm, GM_ADDR outGm)
{
    GlobalTensor<float> pat, out;
    pat.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(patGm));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outGm));

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubB;
    pipe.InitBuffer(ubB, UBKB * 1024u);      // 待测容量
    LocalTensor<float> ub = ubB.Get<float>();

    const uint32_t cells = UBKB * 256u;      // float 个数
    static_assert(UBKB * 256u >= PAT_N, "UBKB 太小,放不下图案");

    // 整区填哨兵,再把图案写到**尾部**。只碰头部的话,超额分配也会"通过"。
    Duplicate(ub, SENT, cells);
    PipeBarrier<PIPE_V>();
    DataCopy(ub[cells - PAT_N], pat, PAT_N);
    const int32_t e = GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3);
    SetFlag<HardEvent::MTE2_MTE3>(e);
    WaitFlag<HardEvent::MTE2_MTE3>(e);
    // 读回尾部那 1 KB。它等于图案 => UBKB 真的可分配且可用。
    DataCopy(out, ub[cells - PAT_N], PAT_N);
}
}  // namespace ubp

extern "C" __global__ __aicore__ void ubprobe(GM_ADDR pat, GM_ADDR out)
{
    ubp::body(pat, out);
}
extern "C" void ubprobe_launch(uint32_t blockDim, void *stream, uint8_t *pat, uint8_t *out)
{
    ubprobe<<<blockDim, nullptr, stream>>>(pat, out);
}
