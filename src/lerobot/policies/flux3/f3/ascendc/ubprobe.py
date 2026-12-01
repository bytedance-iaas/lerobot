"""UB 容量二分。报"图案有没有出现在尾部",不报是/否。"""
import ctypes, os
import torch, torch_npu  # noqa: F401
PAT_N, SENT = 256, -7777.0
_SO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libubprobe.so")
if not os.path.exists(_SO):
    raise SystemExit("FATAL .so 不存在 —— 构建没成功,拒绝测量")
if os.path.getmtime("ubprobe.cpp") > os.path.getmtime(_SO):
    raise SystemExit("FATAL ubprobe.cpp 比 .so 新 —— 构建没成功,拒绝测量")
lib = ctypes.CDLL(_SO)
lib.ubprobe_launch.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
dev = "npu:0"; torch.npu.set_device(0)
pat = (torch.arange(PAT_N, dtype=torch.float32, device=dev) + 1000.0)
out = torch.full((PAT_N,), float("nan"), device=dev, dtype=torch.float32)  # nan=根本没写
st = torch_npu.npu.current_stream(0).npu_stream
lib.ubprobe_launch(1, ctypes.c_void_p(st),
                   ctypes.c_void_p(pat.data_ptr()), ctypes.c_void_p(out.data_ptr()))
torch.npu.synchronize()
o = out.cpu()
print(f"  UBKB={os.environ.get('UBKB','?'):>5}  nan={int(o.isnan().sum()):3d}  "
      f"哨兵={int((o==SENT).sum()):3d}  首值={o[0].item():.1f}(期望1000.0)  "
      f"{'✓ 尾部可用' if abs(o[0].item()-1000.0)<1e-3 else '✗'}")
