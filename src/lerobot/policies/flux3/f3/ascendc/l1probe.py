"""L1 跨核可见性探针的 host 侧。只报'图案落在哪',不报是/否 —— 偏移不对齐和
根本没传是两种不同的失败,布尔值分不开。"""
import ctypes, os, sys
import torch, torch_npu  # noqa: F401

PAT_N, ZONE_N, SENT = 256, 1024, -7777.0
ARM  = int(os.environ.get("ARM", "1"))
SUBID = int(os.environ.get("SUBID", "0"))
_SO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libl1probe.so")
if not os.path.exists(_SO):
    raise SystemExit(f"FATAL .so 不存在: {_SO}")
for dep in ("l1probe.cpp",):
    d = os.path.join(os.path.dirname(_SO), dep)
    if os.path.exists(d) and os.path.getmtime(d) > os.path.getmtime(_SO):
        raise SystemExit(f"FATAL {dep} 比 .so 新 —— 构建没成功。拒绝测量。")

lib = ctypes.CDLL(_SO)
lib.l1probe_launch.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

dev = "npu:0"
torch.npu.set_device(0)
# PATBASE 可换:换了之后 ARM=1 必须报出新值。L1 跨 kernel 启动不清零(ARM=3 实测),
# 所以"读到图案"必须能和"读到上一个臂留在 L1 里的旧图案"区分开。
PATBASE = float(os.environ.get("PATBASE", "1000"))
pat = (PATBASE + torch.arange(PAT_N, dtype=torch.float32)).to(dev)
out = torch.full((2 * ZONE_N,), float("nan"), device=dev, dtype=torch.float32)  # nan = DataCopy 没发生
st = torch_npu.npu.current_stream(0).npu_stream
lib.l1probe_launch(1, ctypes.c_void_p(st),
                   ctypes.c_void_p(pat.data_ptr()), ctypes.c_void_p(out.data_ptr()))
torch.npu.synchronize()

o = out.reshape(2, ZONE_N).cpu()
print(f"ARM={ARM} SUBID={SUBID}")
for sub in (0, 1):
    z = o[sub]
    nan = int(z.isnan().sum()); sent = int((z == SENT).sum())
    # 图案的第一个值是 1000.0(正向)或 2000.0(反向 ARM=4)
    needle = 2000.0 if ARM == 4 else PATBASE
    hit = (z == needle).nonzero().flatten().tolist()
    other = sorted(set(z[~z.isnan() & (z != SENT)].tolist()))[:4]
    print(f"  子核 {sub}: nan={nan:4d}  哨兵={sent:4d}  "
          f"图案首值({needle:.0f}) 出现在偏移 {hit if hit else '无'}")
    if not hit and other:
        print(f"           既非 nan 也非哨兵的值(前 4 个): {[f'{v:.1f}' for v in other]}")
