"""Matmul C 落 L1 的验证。L1DST=1 走新路(C->L1->UB),L1DST=0 走老路(C->GM)做对照。"""
import ctypes, os
import torch, torch_npu  # noqa: F401

M, N, K = 64, 80, 64
L1DST = os.environ.get("L1DST", "1") != "0"
SENT = -7777.0
_SO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libmml1.so")
if not os.path.exists(_SO):
    raise SystemExit(f"FATAL .so 不存在: {_SO}")
if os.path.getmtime("mml1.cpp") > os.path.getmtime(_SO):
    raise SystemExit("FATAL mml1.cpp 比 .so 新 —— 构建没成功。拒绝测量。")

lib = ctypes.CDLL(_SO)
lib.mml1k_launch.argtypes = [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_void_p] * 4
dev = "npu:0"; torch.npu.set_device(0); torch.manual_seed(0)
a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
b = torch.randn(N, K, device=dev, dtype=torch.bfloat16)      # B 转置由 kernel 运行期选
o  = torch.full((M * N,), SENT, device=dev, dtype=torch.float32)   # 哨兵
sc = torch.full((M * N,), SENT, device=dev, dtype=torch.float32)
st = torch_npu.npu.current_stream(0).npu_stream
lib.mml1k_launch(1, ctypes.c_void_p(st),
                 *[ctypes.c_void_p(x.data_ptr()) for x in (a, b, o, sc)])
torch.npu.synchronize()

ref = (a.float() @ b.float().T).cpu()                        # [M, N]
got = (o if L1DST else sc).reshape(M, N).cpu()
nsent = int((got == SENT).sum())
err = (got - ref).abs().max().item()
print(f"L1DST={int(L1DST)}  目标={'L1->UB' if L1DST else 'GM'}")
print(f"  哨兵残留 = {nsent}/{M*N}   max err = {err:.4e}   nan = {int(got.isnan().sum())}")
scv = sc.reshape(M, N).cpu()
print(f"  AIC 正控制 sc[0,1] = {scv[0,1].item():.1f}  (4242 = AIC 到了且 sc 可写)")
print(f"  参考首行前4 = {[f'{v:.3f}' for v in ref[0,:4].tolist()]}")
print(f"  实测首行前4 = {[f'{v:.3f}' for v in got[0,:4].tolist()]}")
print("  ✓ 通过" if nsent == 0 and err < 5e-2 else "  ✗ 不通过")
