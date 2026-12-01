"""na3d_mm 分相对拍。PH=1 查 QK 分数,PH=2 查 softmax 权重和分母,PH=3 查最终输出。

形状取 28 个工作项,刚好一核一项(core i 处理 item i),于是 scratch[core] 就是 item core
的数据 —— 省掉"这个核最后处理的是哪一项"的记账。
"""
import ctypes, os, subprocess, sys, time
import torch, torch_npu  # noqa: F401
# STRIP must follow the kernel's -DNV. It was hardcoded 80 while the kernel took NV
# from the build, so an NV=128 build wrote 64*128 floats per slice into a buffer sized
# for 64*80 -- 8.6 MB past the end of sc, over wt/acc/den. PH=1 reads none of those, so
# it neither faulted nor reported anything: the overrun looked exactly like a clean run.
STRIP = int(os.environ.get("NV", "80"))
TILE_M = int(os.environ.get("TM", "64"))   # 必须跟随 kernel 的 -DTM
D, KS, SLICES, OUTN = 64, 5, 25, 256

assert STRIP % 16 == 0, f"STRIP={STRIP} 必须是 16 的倍数(fractal)"
print(f"host 侧 STRIP={STRIP}(跟随 -DNV),sc = {28*SLICES*TILE_M*STRIP*4/2**20:.0f} MiB")
CORES = 28
# 默认是对拍用的小形状(28 项,刚好一核一项);生产形状是 [1,45,64,128,4,64],
# 由环境变量给:T=45 H=64 W=128 HEADS=4 -> 45*64*2*4 = 23040 项。
T = int(os.environ.get("T", "2")); H = int(os.environ.get("H", "7"))
W = int(os.environ.get("W", "128")); HEADS = int(os.environ.get("HEADS", "1"))
SHAPE = (1, T, H, W, HEADS, D)
SCALE = 0.125
PH = int(os.environ.get("PH", "3"))
BANDFULL = os.environ.get("BANDFULL", "0") != "0"
CHECKN = int(os.environ.get("CHECKN", "100000"))
card = None
for c in range(16):
    r = subprocess.run(["npu-smi","info","-t","usages","-i",str(c)],capture_output=True,text=True).stdout
    u = [l for l in r.splitlines() if "HBM Usage Rate" in l]
    if not u: sys.exit("ABORT 守卫读不到卡 %d" % c)
    if int(u[0].split(":")[1].strip()) <= 6: card = c; break
if card is None: sys.exit("ABORT 无空卡")
print(f"PH={PH} 用卡 {card}", flush=True); dev = torch.device(f"npu:{card}")
# set_device is not optional. na3d_mm_launch binds to the CALLING THREAD's current
# device, which defaults to 0, while current_stream(card) hands back card `card`'s
# stream. Pick anything but card 0 and the kernel runs on 0 while the tensors live on
# `card` -- sc stays at its initial NaN and every output element is NaN, with
# "max err = 0.0000e+00" printed next to it. Every measurement before this line was
# saved only by an outer guard pinning ASCEND_RT_VISIBLE_DEVICES=0, which made the
# harness see one card and choose 0. Remove that guard and the numbers go silently wrong.
torch_npu.npu.set_device(card)
assert torch_npu.npu.current_device() == card, (
    f"current device {torch_npu.npu.current_device()} != chosen card {card}")
# 这一行原来写死 /data/dongmao-dev/ascendc/libna3dmm.so,而所有构建都输出到
# ascendc_sv/ —— 于是每次 build 都没生效,跑的是另一个目录里的旧 .so。四个本该
# 不同的变体"行为完全一致",NV=80 和 NV=128"算术翻倍不要钱",全都出自这一行:
# 加载陈旧产物和加载新产物,读起来完全一样。
#
# 所以不只改路径,还要让陈旧加载无法静默通过:默认取脚本同目录,并检查 mtime。
_SO = os.environ.get("SO") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "libna3dmm.so")
if not os.path.exists(_SO):
    raise SystemExit(f"FATAL .so 不存在: {_SO}")
_age = time.time() - os.path.getmtime(_SO)
print(f".so = {_SO}  (构建于 {_age:.0f} 秒前)")
if _age > float(os.environ.get("SO_MAX_AGE", "900")):
    raise SystemExit(
        f"FATAL .so 已有 {_age:.0f} 秒,超过 SO_MAX_AGE —— 拒绝用陈旧产物测量。"
        f"\n  先重新构建,或显式放宽 SO_MAX_AGE。")
# 年龄只能判"老",判不了"不是这份源码"。实测过的失败形态:构建失败 -> 上一次的
# .so 还在 -> 四个 arm 各自打印了同一个旧二进制的时间,而它刚构建过、年龄门禁放行。
# 两条因果门禁:
#   a) .so 必须比源码和 build.sh 都新
_sodir = os.path.dirname(_SO) or "."
for _dep in ("na3d_mm.cpp", "build.sh"):
    _dp = os.path.join(_sodir, _dep)
    if os.path.exists(_dp) and os.path.getmtime(_dp) > os.path.getmtime(_SO):
        raise SystemExit(
            f"FATAL {_dep} 比 .so 新 —— 构建没成功,或根本没重新构建。拒绝测量。")
#   b) 调用者显式设过的旋钮,必须和 .so.flags 里记的一致。没设的不检查,
#      这样就不用在两处重复默认值(重复默认值本身是个 bug 农场)。
_fl = _SO + ".flags"
if os.path.exists(_fl):
    _built = dict(l.split("=", 1) for l in open(_fl).read().split() if "=" in l)
    _bad = {k: (os.environ[k], _built[k]) for k in _built
            if k in os.environ and os.environ[k] != _built[k]}
    if _bad:
        raise SystemExit("FATAL .so 的构建旗标和本次请求不一致 —— 测的不是你要的那个:\n  "
                         + "\n  ".join(f"{k}: 请求 {a}, .so 实为 {b}" for k, (a, b) in _bad.items()))
    print(f".so 旗标核对通过 ({len(_built)} 项)")
else:
    print("警告: 没有 .so.flags,无法核对构建旗标(旧 build.sh?)")
lib = ctypes.CDLL(_SO)
lib.na3d_mm_launch.argtypes = [ctypes.c_uint32, ctypes.c_void_p]+[ctypes.c_void_p]*9+[ctypes.c_uint32]*6+[ctypes.c_float]*2
torch.manual_seed(0)
groups = W // TILE_M
items = T*H*groups*HEADS
# 一核一项只是小形状的对拍约定:那时 scratch[core] 就是 item core 的数据。
# 生产形状每核处理多项,scratch 被复用,只剩各核最后一项 —— acc/den 的逐项校验
# 在那个形状下无效,但 out 是逐项独立的,仍然有效。
ONE_PER_CORE = (items == CORES)
if not ONE_PER_CORE:
    print(f"注意: {items} 项 / {CORES} 核 = 每核 {items//CORES} 项,中间量 scratch 复用,只校验最终输出")
with torch.no_grad():
    # 真实布局(video_vae.py:386-392):三者都来自 qkv.unbind(4),但 q_norm/k_norm 和
    # rope 会把 Q/K 物化成新的连续张量,V 留在打包视图里。所以 Q/K 的宽度跨步是
    # heads*D,V 的是 3*heads*D。harness 之前三者都连续,把这一整类错误屏蔽掉了。
    q,k = (torch.randn(SHAPE, device=dev, dtype=torch.bfloat16) for _ in range(2))
    packed = torch.randn((1, T, H, W, 3, HEADS, D), device=dev, dtype=torch.bfloat16)
    v = packed.unbind(4)[2]
    assert v.stride(3) == 3 * HEADS * D, (v.stride(), 3*HEADS*D)
    assert q.stride(3) == HEADS * D, (q.stride(), HEADS*D)
    out = torch.full(SHAPE, float("nan"), device=dev, dtype=torch.bfloat16)
    # 尾部填充 SLOT_W 个 float:BANDFULL 每槽读 8 个而窗口只有 KS=5,最后一行最多
    # 越读 3 个。值无所谓(bmask 把那几个 lane 打成 NEG -> exp = 0),但地址必须在界内 ——
    # 越界读在这类 kernel 上既不报错也不报告,直到某天报。
    sc  = torch.full((CORES*SLICES*TILE_M*STRIP + 8,), float("nan"), device=dev, dtype=torch.float32)
    # BANDFULL 下权重 scratch 按 (核, w 组) 分区:带状只写窗口内那 KS 列,窗口外必须
    # 是零,而同一个核上一项若属于另一个 w 组,就在"本项窗口外"留了非零权重。
    # 分区把两组隔开。乘数就是 groups,与 kernel 的 wBase 算式一致。
    wt  = torch.zeros((CORES*(groups if BANDFULL else 1)*SLICES*TILE_M*STRIP,),
                      device=dev, dtype=torch.bfloat16)
    ac  = torch.zeros((CORES*TILE_M*OUTN,), device=dev, dtype=torch.float32)
    dn  = torch.full((CORES*TILE_M,), float("nan"), device=dev, dtype=torch.float32)
    MASKV = float(os.environ.get("MASKV", "-1.0e4"))
    mk = torch.full((groups, TILE_M, STRIP), MASKV, dtype=torch.float32)
    for gi in range(groups):
        w0_ = gi*TILE_M; first_ = min(max(w0_-2,0), W-STRIP)
        for i in range(TILE_M):
            lo = min(max(w0_+i-2,0), W-KS) - first_
            mk[gi,i,lo:lo+KS] = 0.0
    if BANDFULL:
        # 带状形式下 mask 退化成常量:w 方向的钳位已经被 lo(i) 吸收进"这一行窗口内的
        # 那 5 个值"里了,所以每个 8 float 的槽位就是 [0,0,0,0,0,NEG,NEG,NEG] —— 与 w 组
        # 和行号都无关。kernel 每核读一次,不是每项。
        SLOT_W, SLOT_N = 8, 32
        band_mk = torch.full((TILE_M, SLOT_N*SLOT_W), MASKV, dtype=torch.float32)
        band_mk.view(TILE_M, SLOT_N, SLOT_W)[:, :, :KS] = 0.0
        mkd = band_mk.reshape(-1).to(dev)
    else:
        mkd = mk.reshape(-1).to(dev)
    strideQk = q.stride(3)
    strideV = v.stride(3)
    print(f"布局: strideQk={strideQk}  strideV={strideV}  (真实 trace 是 256 / 768)")
    KABS = k.abs().max().float().item()  # 上界用;SHIFT=1 时 kernel 不读
    st = torch_npu.npu.current_stream(card).npu_stream
    lib.na3d_mm_launch(CORES, ctypes.c_void_p(st),
        *[ctypes.c_void_p(x.data_ptr()) for x in (q,k,v,out,sc,wt,ac,dn,mkd)],
        T,H,W,HEADS,strideQk,strideV,SCALE,KABS)
    torch.npu.synchronize()
    # 计时模式。口径照 950PR skill §1:不开 profiler,跑 50 次丢掉前 10 次。
    # 这是内部参考数,用来判断这条路还值不值得继续重构 —— 协议还没对称,
    # 按 flag 协议文档的规矩它不进任何对比表。
    if PH == 30:
        # 定位用:kernel 在 PH=30 把 rmax 倒进 den、band 的头 rows 个值倒进 acc。
        dnc = dn.reshape(CORES, TILE_M).cpu(); acv = ac.reshape(CORES, TILE_M, OUTN).cpu()
        print(f"rmax[core0, 行0..7] = {[f'{x:.3e}' for x in dnc[0,:8].tolist()]}")
        print(f"band[core0, lane0..19] = {[f'{x:.3e}' for x in acv[0,0,:20].tolist()]}")
        print(f"band 头 {TILE_M} 个 lane 里 < -1e30 的比例 = "
              f"{float((acv[0,0,:TILE_M] < -1e30).float().mean()):.3f}")
        raise SystemExit(0)
    if os.environ.get("TIME") == "1":
        import time, statistics
        ptrs = [ctypes.c_void_p(x.data_ptr()) for x in (q,k,v,out,sc,wt,ac,dn,mkd)]
        for _ in range(10):
            lib.na3d_mm_launch(CORES, ctypes.c_void_p(st), *ptrs, T,H,W,HEADS,strideQk,strideV,SCALE,KABS)
        torch.npu.synchronize()
        ts = []
        for _ in range(50):
            t0 = time.perf_counter()
            lib.na3d_mm_launch(CORES, ctypes.c_void_p(st), *ptrs, T,H,W,HEADS,strideQk,strideV,SCALE,KABS)
            torch.npu.synchronize()
            ts.append(time.perf_counter() - t0)
        ss = sorted(ts)
        print(f"kernel 单次: mean {1e3*statistics.mean(ts):.4f} ms   "
              f"p50 {1e3*ss[25]:.4f} ms   min {1e3*ss[0]:.4f} ms   "
              f"p90 {1e3*ss[45]:.4f} ms   (50 次,丢前 10 次预热)")
        print(f"  形状 T={T} H={H} W={W} heads={HEADS} -> {CORES} 个 item,每核 1 个")
    qc,kc,vc = (x.float().cpu() for x in (q,k,v))

    def geom(it):
        hd = it % HEADS; wg = it // HEADS % groups; h = it // (HEADS*groups) % H
        t = it // (HEADS*groups*H)
        w0 = wg*TILE_M
        tB = max(0, t-(KS-1)); nS = (t-tB+1)*KS
        hB = min(max(h-2,0), H-KS); first = min(max(w0-2,0), W-STRIP)
        return t,h,w0,hd,tB,nS,hB,first

    if PH == 0:
        d = dn.float().cpu().view(-1, 8)
        seen = [(int(r[0]), int(r[1]), int(r[2])) for r in d if float(r[3]) == 7.0]
        print(f"AIV 写回 {len(seen)} 个槽位 (blockDim={CORES})")
        if seen:
            ix = [a for a, _, _ in seen]
            print(f"  blockIdx {min(ix)}..{max(ix)}   GetBlockNum={seen[0][1]}")
            bad = [t for t in seen if t[2] != t[0] % 2]
            print(f"  subBlockIdx != blockIdx%2 的反例: {len(bad)}")
            print("\n" + ("✓ PH0 blockIdx 跑到 2x,/2 配对正确"
                           if max(ix) >= CORES else
                           "✗ PH0 blockIdx 只到 1x -- core=blockIdx/2 是错的"))
        else:
            print("\n✗ PH0 一个槽位都没写回")
    elif PH == 1:
        scc = sc.float().cpu().view(CORES, SLICES, TILE_M, STRIP)
        worst = 0.0; nanc = 0
        for it in range(min(items, CHECKN)):
            t,h,w0,hd,tB,nS,hB,first = geom(it)
            qt = qc[0,t,h,w0:w0+TILE_M,hd,:]
            for s in range(nS):
                kt_ = tB + s//KS; kh_ = hB + s%KS
                ref = qt @ kc[0,kt_,kh_,first:first+STRIP,hd,:].T
                g = scc[it,s]
                nanc += int(torch.isnan(g).sum())
                worst = max(worst, (g-ref).abs().max().item())
        print(f"QK 分数:  28 项全查, max err = {worst:.4e}, nan = {nanc}")
        print("\n" + ("✓ PH1 (QK) 正确" if worst < 0.5 and nanc == 0 else "✗ PH1 有错"))
    elif PH in (26, 27):
        got = dn.float().cpu().view(CORES, TILE_M)
        worst, bad = 0.0, 0
        for it in range(min(items, CHECKN)):
            t_,h,w0,hd,tB,nS,hB,first = geom(it)
            qt = qc[0,t_,h,w0:w0+TILE_M,hd,:]
            allsc = torch.stack([
                qt @ kc[0,tB+s//KS,hB+s%KS,first:first+STRIP,hd,:].T * SCALE + mk[w0//TILE_M]
                for s in range(nS)])
            rmax = allsc.permute(1,0,2).reshape(TILE_M,-1).max(dim=1).values
            ref = rmax if PH == 26 else rmax[torch.arange(TILE_M)//8]
            d = (got[it] - ref).abs()
            bad += int((got[it] < -1e30).sum())
            worst = max(worst, d.max().item())
        name = "rmax" if PH == 26 else "Brcb 之后的 brc"
        print(f"{name}: max err = {worst:.4e}   还停在 NEG 的槽位 = {bad}")
        # 一个标量误差看不出形态。按核列出 NEG 个数,再把 0 号核的头 16 个值和参考并排。
        per = [int((got[i] < -1e30).sum()) for i in range(items)]
        print("每核 NEG 个数:", " ".join(str(x) for x in per))
        t_,h,w0,hd,tB,nS,hB,first = geom(0)
        qt = qc[0,t_,h,w0:w0+TILE_M,hd,:]
        a0 = torch.stack([qt @ kc[0,tB+s//KS,hB+s%KS,first:first+STRIP,hd,:].T * SCALE
                          + mk[w0//TILE_M] for s in range(nS)])
        r0 = a0.permute(1,0,2).reshape(TILE_M,-1).max(dim=1).values
        e0 = r0 if PH == 26 else r0[torch.arange(TILE_M)//8]
        print("核0 实测:", " ".join(f"{got[0,j]:8.3f}" if got[0,j] > -1e30 else "     NEG" for j in range(16)))
        print("核0 参考:", " ".join(f"{e0[j]:8.3f}" for j in range(16)))
        print("\n" + (f"✓ PH{PH} 正确" if worst < 0.05 and bad == 0 else f"✗ PH{PH} 有错"))
    elif PH in (2, 25):
        wtc = wt.float().cpu().view(CORES, SLICES, TILE_M, STRIP)
        dnc = dn.float().cpu().view(CORES, TILE_M)
        # 定位器。err=inf 是个标量,它分不开「kernel 写了 inf」「主机读到没写过的内存」
        # 和「QK 在 sc 里留了洞」。sc 预填 NaN、wt 预填 0、dn 预填 NaN,所以三者的
        # NaN/inf 计数本身就能把这三种情况分开。
        scc = sc.float().cpu().view(CORES, SLICES, TILE_M, STRIP)
        print("--- 定位 ---")
        holes = infw = nanw = infd = nand = 0
        firstinf = None
        for it in range(min(items, CHECKN)):
            t_,h,w0,hd,tB,nS,hB,first = geom(it)
            r = scc[it, :nS]
            holes += int(torch.isnan(r).sum())
            w = wtc[it, :nS]
            infw += int(torch.isinf(w).sum()); nanw += int(torch.isnan(w).sum())
            infd += int(torch.isinf(dnc[it]).sum()); nand += int(torch.isnan(dnc[it]).sum())
            if firstinf is None and bool(torch.isinf(w).any()):
                idx = torch.nonzero(torch.isinf(w))[0].tolist()
                firstinf = (it, idx, float(r[idx[0], idx[1], idx[2]]),
                            float(mk[w0//TILE_M][idx[1], idx[2]]))
        print(f"sc 读区里的 NaN(=QK 留的洞): {holes}")
        print(f"wt 里 inf {infw} / nan {nanw}      dn 里 inf {infd} / nan {nand}")
        print(f"sc 读区 |max| = {max(float(scc[i,:geom(i)[5]].abs().max()) for i in range(items)):.4e}")
        if firstinf:
            it, idx, scv, mkv = firstinf
            print(f"第一个 inf: item={it} slice={idx[0]} row={idx[1]} col={idx[2]}"
                  f"   该处 sc={scv:.4e}  mask={mkv:.4e}  scale*sc+mask={scv*SCALE+mkv:.4e}")
        # 6% 这个比例对不上任何整块的形状,所以要形态不要标量:按行、按列各出直方图,
        # 并且只在有限值上算误差 —— 如果有限的那些是对的,就说明数学没错,只有特定 lane 坏。
        t_,h,w0,hd,tB,nS,hB,first = geom(0)
        qt = qc[0,t_,h,w0:w0+TILE_M,hd,:]
        a0 = torch.stack([qt @ kc[0,tB+s//KS,hB+s%KS,first:first+STRIP,hd,:].T * SCALE
                          + mk[w0//TILE_M] for s in range(nS)])
        r0 = a0.permute(1,0,2).reshape(TILE_M,-1).max(dim=1).values
        ex0 = torch.exp(a0 - r0[None,:,None])          # [nS,64,80] 参考权重
        g0 = wtc[0, :nS]
        bad = torch.isinf(g0)
        print(f"item0: inf {int(bad.sum())}/{bad.numel()}  = {100.0*int(bad.sum())/bad.numel():.1f}%")
        pc = bad.sum(dim=(0,1)); pr = bad.sum(dim=(0,2))
        print("按列 inf 数(80 列):", " ".join(str(int(x)) for x in pc))
        print("按行 inf 数(64 行):", " ".join(str(int(x)) for x in pr))
        print("按片 inf 数:", " ".join(str(int(x)) for x in bad.sum(dim=(1,2))))
        fin = ~bad
        if int(fin.sum()):
            e = (g0[fin] - ex0[fin]).abs().max().item()
            print(f"仅有限值上的 err = {e:.4e}   ({int(fin.sum())} 个)")
        print("--- /定位 ---")
        we = 0.0; de = 0.0
        for it in range(min(items, CHECKN)):
            t,h,w0,hd,tB,nS,hB,first = geom(it)
            qt = qc[0,t,h,w0:w0+TILE_M,hd,:]
            allsc = []
            for s in range(nS):
                kt_ = tB + s//KS; kh_ = hB + s%KS
                allsc.append(qt @ kc[0,kt_,kh_,first:first+STRIP,hd,:].T * SCALE + mk[w0//TILE_M])
            allsc = torch.stack(allsc)                       # [nS, 64, 80]
            rmax = allsc.permute(1,0,2).reshape(TILE_M,-1).max(dim=1).values
            ex = torch.exp(allsc - rmax[None,:,None])
            ds = ex.permute(1,0,2).reshape(TILE_M,-1).sum(dim=1)
            we = max(we, (wtc[it,:nS] - ex).abs().max().item())
            de = max(de, (dnc[it] - ds).abs().max().item())
        print(f"softmax 权重: max err = {we:.4e}")
        print(f"分母 denom:   max err = {de:.4e}")
        print("\n" + (f"✓ PH{PH} (softmax) 正确" if we < 0.02 and de < 0.5 else f"✗ PH{PH} 有错"))
    else:
        got = out.float().cpu()
        # out 主机侧预填 NaN,所以全张量的 NaN 计数是个有效的全局检查:
        # 生产形状 23040 项有没有被 kernel 全部写到。
        nanc = int(torch.isnan(got).sum())
        nchk = min(items, CHECKN)
        # 只校验前 nchk 项,所以误差逐项累加 —— 未校验位置的 ref 是 0,
        # 拿整张张量相减会把它们算成巨大误差。
        emax = esum = 0.0; ecnt = 0; ea = ed = 0.0
        acv = ac.float().cpu().view(CORES, TILE_M, OUTN) if ONE_PER_CORE else None
        dnv = dn.float().cpu().view(CORES, TILE_M) if ONE_PER_CORE else None
        for it in range(nchk):
            t,h,w0,hd,tB,nS,hB,first = geom(it)
            qt = qc[0,t,h,w0:w0+TILE_M,hd,:]
            ks_ = torch.stack([kc[0,tB+s//KS,hB+s%KS,first:first+STRIP,hd,:] for s in range(nS)])
            vs_ = torch.stack([vc[0,tB+s//KS,hB+s%KS,first:first+STRIP,hd,:] for s in range(nS)])
            s_ = torch.einsum('md,swd->smw', qt, ks_) * SCALE + mk[w0//TILE_M][None]
            flat = s_.permute(1,0,2).reshape(TILE_M,-1)
            wg_ = torch.softmax(flat, dim=1).reshape(TILE_M,nS,STRIP)
            r = torch.einsum('msw,swd->md', wg_, vs_)
            d = (got[0,t,h,w0:w0+TILE_M,hd,:] - r).abs()
            emax = max(emax, d.max().item()); esum += d.sum().item(); ecnt += d.numel()
            if ONE_PER_CORE:
                rmx = flat.max(dim=1).values
                ex_ = torch.exp(flat - rmx[:,None]).reshape(TILE_M,nS,STRIP)
                ea = max(ea, (acv[it,:,:D] - torch.einsum('msw,swd->md', ex_, vs_)).abs().max().item())
                ed = max(ed, (dnv[it] - ex_.sum(dim=(1,2))).abs().max().item())
        if os.environ.get("QKDUMP") == "1":
            # 第 0 片两条路都算过:sc 是 GM 原路(参考),mkd 是 L1 绕道(待查)。
            N = TILE_M * STRIP
            ref  = sc[:N].reshape(TILE_M, STRIP).cpu()
            got_ = mkd[:N].reshape(TILE_M, STRIP).cpu()
            d = (got_ - ref).abs()
            print(f"[QKDUMP] 第 0 片对拍  max|绕道-参考| = {d.max().item():.4e}"
                  f"   nan(绕道) = {int(got_.isnan().sum())}")
            # 值对而位置乱 -> 排序后相等。这一条把 NZ 布局和"算错/没落地"分开。
            sa = torch.sort(got_.reshape(-1)).values
            sb = torch.sort(ref.reshape(-1)).values
            print(f"[QKDUMP] 排序后 max 差 = {(sa-sb).abs().max().item():.4e}"
                  f"   (≈0 => 值全对、只是位置不同 => NZ 分形布局)")
            idx = (d > 1e-3).nonzero()
            print(f"[QKDUMP] 不同的元素 {idx.shape[0]}/{N}")
            for r_, c_ in idx[:4].tolist():
                print(f"           [{r_:2d},{c_:2d}] 绕道={got_[r_,c_].item():+.4f} 参考={ref[r_,c_].item():+.4f}")
        print(f"最终输出: max err = {emax:.4e}  mean = {esum/max(ecnt,1):.4e}  nan = {nanc}"
              f"   (校验 {nchk}/{items} 项)")
        if not ONE_PER_CORE:
            per = {}
            for it in range(nchk):
                t,h,w0,hd,tB,nS,hB,first = geom(it)
                qt = qc[0,t,h,w0:w0+TILE_M,hd,:]
                ks_ = torch.stack([kc[0,tB+s//KS,hB+s%KS,first:first+STRIP,hd,:] for s in range(nS)])
                vs_ = torch.stack([vc[0,tB+s//KS,hB+s%KS,first:first+STRIP,hd,:] for s in range(nS)])
                s_ = torch.einsum('md,swd->smw', qt, ks_) * SCALE + mk[w0//TILE_M][None]
                wg_ = torch.softmax(s_.permute(1,0,2).reshape(TILE_M,-1), dim=1).reshape(TILE_M,nS,STRIP)
                r = torch.einsum('msw,swd->md', wg_, vs_)
                d = (got[0,t,h,w0:w0+TILE_M,hd,:] - r).abs().max().item()
                rnd = it // CORES
                per.setdefault(rnd, []).append((d, nS))
            byh, byw = {}, {}
            for it in range(nchk):
                t,h,w0,hd,tB,nS,hB,first = geom(it)
                qt = qc[0,t,h,w0:w0+TILE_M,hd,:]
                ks_ = torch.stack([kc[0,tB+s//KS,hB+s%KS,first:first+STRIP,hd,:] for s in range(nS)])
                vs_ = torch.stack([vc[0,tB+s//KS,hB+s%KS,first:first+STRIP,hd,:] for s in range(nS)])
                s_ = torch.einsum('md,swd->smw', qt, ks_) * SCALE + mk[w0//TILE_M][None]
                wg_ = torch.softmax(s_.permute(1,0,2).reshape(TILE_M,-1), dim=1).reshape(TILE_M,nS,STRIP)
                d = (got[0,t,h,w0:w0+TILE_M,hd,:]
                     - torch.einsum('msw,swd->md', wg_, vs_)).abs().max().item()
                byh.setdefault(hd, []).append(d)
                byw.setdefault(w0//TILE_M, []).append(d)
            print("    按 head: " + "  ".join(
                f"h{k}: max {max(v):.3e} 坏 {sum(1 for x in v if x>0.05)}/{len(v)}"
                for k, v in sorted(byh.items())))
            print("    按 w 组: " + "  ".join(
                f"w{k}: max {max(v):.3e} 坏 {sum(1 for x in v if x>0.05)}/{len(v)}"
                for k, v in sorted(byw.items())))
            for rnd in sorted(per):
                ds = [x[0] for x in per[rnd]]; nss = sorted({x[1] for x in per[rnd]})
                print(f"    第 {rnd} 轮迭代: {len(ds)} 项  max err {max(ds):.4e}  "
                      f"坏项数(>0.05) {sum(1 for x in ds if x > 0.05)}  nSlices={nss}")
        if ONE_PER_CORE:
            print(f"  拆解:  PV 累加 acc err = {ea:.4e}      分母 den err = {ed:.4e}")
            print(f"  acc 用到的列之外(应为 0): |max| = {acv[:items,:,D:].abs().max().item():.4e}")
        print("\n" + ("✓ PH3 全链路正确" if nanc == 0 and emax < 0.05 else "✗ PH3 有错"))
