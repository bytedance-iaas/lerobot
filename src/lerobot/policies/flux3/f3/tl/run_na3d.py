"""Correctness and timing driver for the TileLang na3d kernel.

    python3 -m lerobot.policies.flux3.f3.tl.run_na3d                # small shape
    python3 -m lerobot.policies.flux3.f3.tl.run_na3d --prod --bench  # timed

The reference is a direct transcription of the Triton kernel's index
arithmetic, evaluated with Python loops. It is slow on purpose: a vectorised
reference that shares a bug with the kernel proves nothing.

Timing uses `backend="wall"`, not the default. The default path calls
`aclrtDeviceL2CacheFlush` to make every repeat read cold memory, this driver
does not flush, and `aclrtDeviceL2CacheFlush` returns 207000 on this driver
anyway. Not flushing is also the only protocol comparable to the two numbers
worth comparing against -- Ascend C's 29.62 ms and Triton's p50 15.3505 ms were
both measured without a flush, and the key reads in this operator are absorbed
by L2 (Triton measured 98.7% hit), so flushing would change the answer.
"""

from __future__ import annotations

import argparse

import torch
import torch_npu  # noqa: F401  -- registers the npu backend

from .na3d import HEAD_DIM, WINDOW, band_mask, build

GATE = 0.0078  # the repo's own gate for this operator


def ref_na3d(Q, K, V, t_len, h_len, w_len, heads):
    """Reference, straight from the Triton kernel's window arithmetic.

    Inputs are the kernel's rank-2 `[heads*tokens, D]`; the head axis is
    vectorised here, but the kernel's own `head * TOKENS` row-base decode is
    still under test because this reshape is the layout it must agree with.
    """
    scale = HEAD_DIM**-0.5
    tokens = t_len * h_len * w_len
    shp = (heads, tokens, HEAD_DIM)
    Qf = Q.float().cpu().reshape(shp)
    Kf = K.float().cpu().reshape(shp)
    Vf = V.float().cpu().reshape(shp)
    O = torch.zeros_like(Qf)
    for t in range(t_len):
        t0 = max(0, t - (WINDOW - 1))  # causal in time
        for h in range(h_len):
            h0 = min(max(h - 2, 0), h_len - WINDOW)
            for w in range(w_len):
                lo = min(max(w - 2, 0), w_len - WINDOW)
                tok = (t * h_len + h) * w_len + w
                idx = [
                    (ct * h_len + ch) * w_len + cw
                    for ct in range(t0, t + 1)
                    for ch in range(h0, h0 + WINDOW)
                    for cw in range(lo, lo + WINDOW)
                ]
                kk = Kf[:, idx]  # [heads, n, D]
                sc = (Qf[:, tok].unsqueeze(1) * kk).sum(-1) * scale  # [heads, n]
                wt = torch.softmax(sc, dim=1)
                O[:, tok] = (wt.unsqueeze(-1) * Vf[:, idx]).sum(1)
    return O.reshape(heads * tokens, HEAD_DIM)


def ref_tokens(Q, K, V, t_len, h_len, w_len, heads, toks):
    """Reference for a given list of (t, h, w) tokens only."""
    scale = HEAD_DIM**-0.5
    tokens = t_len * h_len * w_len
    shp = (heads, tokens, HEAD_DIM)
    Qf = Q.float().cpu().reshape(shp)
    Kf = K.float().cpu().reshape(shp)
    Vf = V.float().cpu().reshape(shp)
    out = []
    for t, h, w in toks:
        t0 = max(0, t - (WINDOW - 1))
        h0 = min(max(h - 2, 0), h_len - WINDOW)
        lo = min(max(w - 2, 0), w_len - WINDOW)
        tok = (t * h_len + h) * w_len + w
        idx = [
            (ct * h_len + ch) * w_len + cw
            for ct in range(t0, t + 1)
            for ch in range(h0, h0 + WINDOW)
            for cw in range(lo, lo + WINDOW)
        ]
        sc = (Qf[:, tok].unsqueeze(1) * Kf[:, idx]).sum(-1) * scale
        wt = torch.softmax(sc, dim=1)
        out.append((wt.unsqueeze(-1) * Vf[:, idx]).sum(1))  # [heads, D]
    return torch.cat(out, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prod", action="store_true", help="production shape (45,64,128,4)")
    ap.add_argument("--shape", type=str, default=None, help="T,H,W,heads (overrides --prod)")
    ap.add_argument("--bench", action="store_true", help="time it after the gate")
    ap.add_argument("--stages", type=int, default=2)
    ap.add_argument(
        "--sample", type=int, default=0, help="check N random tokens against the reference at any shape"
    )
    a = ap.parse_args()

    if a.shape:
        t_len, h_len, w_len, heads = (int(x) for x in a.shape.split(","))
    else:
        t_len, h_len, w_len, heads = (45, 64, 128, 4) if a.prod else (3, 8, 16, 1)
    # The reference is O(T*H*W) Python iterations; skip it when that is hopeless.
    a.prod = a.prod or t_len * h_len * w_len > 20000
    tokens = t_len * h_len * w_len
    print(f"shape T={t_len} H={h_len} W={w_len} heads={heads} D={HEAD_DIM}  tokens={tokens}")

    mk = band_mask(w_len)
    nz = (mk == 0).sum(1)
    assert (nz == WINDOW).all(), f"每行应恰好 {WINDOW} 个在窗列,实得 {nz.unique().tolist()}"
    print(
        f"band mask ok: 每行 {WINDOW} 个在窗列, lo(0)={int((mk[0] == 0).nonzero()[0])}, "
        f"lo({w_len - 1})={int((mk[w_len - 1] == 0).nonzero()[0])}"
    )

    print("compiling ...", flush=True)
    kernel = build(t_len, h_len, w_len, heads, num_stages=a.stages)
    print("compiled", flush=True)

    torch.manual_seed(0)
    dev = torch.device("npu")
    rows = heads * tokens
    Q = torch.randn(rows, HEAD_DIM, dtype=torch.bfloat16, device=dev)
    K = torch.randn(rows, HEAD_DIM, dtype=torch.bfloat16, device=dev)
    V = torch.randn(rows, HEAD_DIM, dtype=torch.bfloat16, device=dev)
    MASK = band_mask(w_len).to(dev)

    O = kernel(Q, K, V, MASK)
    torch.npu.synchronize()
    got = O.float().cpu()

    nan = int(got.isnan().sum())
    if a.sample:
        # The full reference is O(T*H*W) Python iterations, hopeless at the
        # production shape -- but a random sample of tokens is not, and the
        # production shape is where the error is largest: it accumulates over
        # up to 25 slices per item where the gate shapes accumulate over fewer.
        import random

        rnd = random.Random(0)
        toks = [(rnd.randrange(t_len), rnd.randrange(h_len), rnd.randrange(w_len)) for _ in range(a.sample)]
        exp = ref_tokens(Q, K, V, t_len, h_len, w_len, heads, toks)
        rows = [h * tokens + (t * h_len + hh) * w_len + w for (t, hh, w) in toks for h in range(heads)]
        err = (got[rows] - exp).abs()
        print(
            f"抽样 {a.sample} token x {heads} head: max|err| = {err.max().item():.4e}  "
            f"mean = {err.mean().item():.4e}  nan = {nan}   gate {GATE}  ->  "
            f"{'PASS' if err.max().item() <= GATE and nan == 0 else 'FAIL'}"
        )
    if a.prod:
        print(f"production shape: nan={nan}  mean|O|={got.abs().mean():.4e}  (reference too slow here)")
    else:
        exp = ref_na3d(Q, K, V, t_len, h_len, w_len, heads)
        err = (got - exp).abs()
        ok = err.max().item() <= GATE and nan == 0
        print(
            f"max|err| = {err.max().item():.4e}   mean = {err.mean().item():.4e}   "
            f"nan = {nan}   gate {GATE}  ->  {'PASS' if ok else 'FAIL'}"
        )
        if not ok:
            bad = err.max(dim=-1).values.argmax().item()
            print(f"  worst token {bad}: got[:4]={got.reshape(-1, HEAD_DIM)[bad, :4].tolist()}")
            print(f"                 exp[:4]={exp.reshape(-1, HEAD_DIM)[bad, :4].tolist()}")
            return 1

    if a.bench:
        # A timing run must not be able to report a number without a
        # correctness gate. An edit that silently disabled the whole softmax
        # once reported 6.31 ms / 183 TFLOP/s against a true 9.70 -- a kernel
        # that computed less, timed as if it were faster. The `mean|O|` line
        # would have shown it and the grep reading the log filtered that line
        # out, so the guard belongs here, where it cannot be filtered.
        gate_n = max(200, a.sample)
        rnd0 = __import__("random").Random(1234)
        gtoks = [(rnd0.randrange(t_len), rnd0.randrange(h_len), rnd0.randrange(w_len)) for _ in range(gate_n)]
        gexp = ref_tokens(Q, K, V, t_len, h_len, w_len, heads, gtoks)
        grows = [h * tokens + (t * h_len + hh) * w_len + w for (t, hh, w) in gtoks for h in range(heads)]
        gerr = (got[grows] - gexp).abs().max().item()
        if not (gerr <= GATE) or nan:
            print(f"计时被拒: 门禁未过 (max|err| = {gerr:.4e} > {GATE}, nan = {nan})")
            return 1
        print(f"计时前门禁: {gate_n} token x {heads} head, max|err| = {gerr:.4e} <= {GATE}  ✓")

        import time

        # Our own harness, not tilelang's do_bench. Both of do_bench's NPU paths
        # are unusable here: "msprof" raises on aclrtDeviceL2CacheFlush (207000),
        # and "wall" reported 0.0057 ms for this kernel -- 201184 TFLOP/s, about
        # 600x the hardware peak -- because it does not synchronise the device,
        # so it measures dispatch and not execution. This harness is also the
        # one that produced the two numbers worth comparing against (Ascend C
        # 29.62 ms, Triton p50 15.3505 ms): 50 timed reps after 10 warmups,
        # synchronise on both sides of every rep, no L2 flush.
        fn = lambda: kernel(Q, K, V, MASK)  # noqa: E731
        for _ in range(10):
            fn()
        torch.npu.synchronize()
        samples = []
        for _ in range(50):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.npu.synchronize()
            samples.append((time.perf_counter() - t0) * 1e3)
        samples.sort()
        ms = samples[len(samples) // 2]
        print(
            f"kernel: mean {sum(samples) / len(samples):.4f}  p50 {ms:.4f}  "
            f"min {samples[0]:.4f}  p90 {samples[int(len(samples) * 0.9)]:.4f} ms"
        )
        from tilelang.profiler import do_bench

        # Cross-check against the official path. backend="wall" is not broken --
        # bench.py leaves `synchronize = None` unless `device` is given, so the
        # default device=None measures dispatch only. Passing the device makes it
        # an independent second instrument; two agreeing instruments are worth
        # much more than one.
        official = do_bench(fn, backend="wall", device=dev, return_mode="median", _n_warmup=10, _n_repeat=50)
        bogus = do_bench(fn, backend="wall", return_mode="median", _n_warmup=10, _n_repeat=50)
        print(f"  do_bench(wall, device=npu) = {official:.4f} ms   <- 独立复核")
        print(f"  do_bench(wall)  无 device   = {bogus:.4f} ms   <- 不同步,只量下发")
        # QK + PV, both M x D x W per slice, over the live slices.
        live = sum(min(t + 1, WINDOW) for t in range(t_len)) * WINDOW * h_len * heads
        gflop = 2.0 * 2.0 * w_len * HEAD_DIM * w_len * live / 1e9
        print(f"wall {ms:.4f} ms   {gflop:.0f} GFLOP   {gflop / ms:.1f} TFLOP/s")
        print(f"  Triton 产线实现 p50 15.3505 ms  ->  {15.3505 / ms:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
