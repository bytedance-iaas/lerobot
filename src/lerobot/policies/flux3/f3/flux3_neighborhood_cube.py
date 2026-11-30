# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ascend950PR Cube neighborhood attention for the verified FLUX3 layout."""

from __future__ import annotations

from collections.abc import Sequence
import os
from functools import lru_cache

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
    from triton.runtime import driver
except ImportError:
    triton = None


# The largest of the five shapes a pusht step issues; the kernel takes all five.
CUBE_SHAPE = (1, 45, 64, 128, 4, 64)
CUBE_CORES = 28


if triton is not None:
    @triton.jit
    def _cube_attention(
        Q, K, V, O,
        T: tl.constexpr, H: tl.constexpr, W: tl.constexpr, HEADS: tl.constexpr,
        LAYOUT: tl.constexpr, CORES: tl.constexpr, M: tl.constexpr,
        SCALE: tl.constexpr,
    ):
        """5x5x5 neighborhood attention, causal in time and noncausal in space.

        The loop nest is explicit on purpose. Flattening the 25 (kt, kh) key
        slices into one index and recovering kt/kh/kw with `//` and `%` makes the
        address non-affine, and triton-ascend then lowers the K and V loads to
        `triton_indirect_load` -- a runtime helper taking an i64 index tensor and
        an i1 mask tensor, i.e. a per-element predicated gather on the vector
        core. With kt and kh as scalar loop variables and kw a plain arange, the
        same loads become `memref.copy` on `memref<WxDxbf16, strided<[HEADS*D, 1]>>`,
        a strided block move on MTE through L1. Measured on 950PR at
        (1,45,64,128,4,64): 115.69 ms -> 17.02 ms, and the profile flips with it
        (aic_read_local_l2_hit 110 -> 131,932,770; aic_l1_read_bw 9.8 -> 128.4 GB/s).

        That is also why a whole width row is loaded per slice rather than the
        M + 4 rows actually needed: a clamped or padded width would put
        arithmetic back in the address. The 1.88x extra reads cost nothing --
        measured HBM traffic is 0.609 GB against a 0.566 GB floor, so L2 absorbs
        them (98.7% hit) -- while the affine form is worth 6.8x.
        """
        GROUPS: tl.constexpr = W // M
        ITEMS: tl.constexpr = T * H * GROUPS * HEADS
        i = tl.arange(0, M)
        kw = tl.arange(0, W)
        d = tl.arange(0, 64)
        for item in range(tl.program_id(0), ITEMS, CORES):
            head = item % HEADS
            w = item // HEADS % GROUPS * M
            h = item // (HEADS * GROUPS) % H
            t = item // (HEADS * GROUPS * H)
            rows = w + i
            token = (t * H + h) * W + rows
            q = tl.load(Q + token[:, None] * LAYOUT[0] + head * LAYOUT[1] + d[None, :])
            row_start = tl.minimum(tl.maximum(rows - 2, 0), W - 5)
            h0 = tl.minimum(tl.maximum(h - 2, 0), H - 5)
            t0 = tl.maximum(0, t - 4)
            # The exact row maximum, taken with tl.max over the in-window columns.
            # A Cauchy-Schwarz upper bound used to stand in for it -- the softmax shift
            # cancels between numerator and denominator, so any upper bound is
            # algebraically valid -- and it was genuinely faster: 9.07 ms against
            # 15.25 ms at (1,45,64,128,4,64), because the exact maximum reduces over the
            # whole M x W tile per slice while only five of the W columns are in-window.
            #
            # It is gone because "algebraically valid" is not "numerically equal". A
            # loose shift pushes every weight in the row toward the bottom of FP32's
            # range before the division restores the scale, and the rounding that buys
            # shows up in the output: measured against the repo's own gate the bound
            # overshoots max_abs 0.0234 where the limit is 0.0078 (mean_abs 4.45e-04,
            # rel_l2 4.59e-03). That is also why this route had no recorded timing at
            # all -- benchmarks/flux3_neighborhood.py gates before it times, so a
            # candidate that fails the gate never reaches the timed section and the
            # 9.07 ms above was only ever measured by hand, off the record.
            shift = tl.full((M,), float('-inf'), tl.float32)
            for ct in range(t0, t + 1):
                for ch in range(0, 5):
                    cbase = ((ct * H + (h0 + ch)) * W) * LAYOUT[2] + head * LAYOUT[3]
                    ck = tl.load(K + cbase + kw[None, :] * LAYOUT[2] + d[:, None])
                    cs = tl.dot(q, ck, out_dtype=tl.float32) * SCALE
                    cvalid = (kw[None, :] >= row_start[:, None]) & (kw[None, :] < row_start[:, None] + 5)
                    shift = tl.maximum(shift, tl.max(tl.where(cvalid, cs, float('-inf')), 1))
            denom = tl.full((M,), 0.0, tl.float32)
            o = tl.full((M, 64), 0.0, tl.float32)
            for kt in range(t0, t + 1):
                for kh in range(0, 5):
                    base = ((kt * H + (h0 + kh)) * W) * LAYOUT[2] + head * LAYOUT[3]
                    k = tl.load(K + base + kw[None, :] * LAYOUT[2] + d[:, None])
                    score = tl.dot(q, k, out_dtype=tl.float32) * SCALE
                    # The window is a band in width, so the row's five keys are
                    # selected here rather than in the load -- a predicated load
                    # is what costs, a select is free (116.19 ms against 115.61).
                    valid = (kw[None, :] >= row_start[:, None]) & (kw[None, :] < row_start[:, None] + 5)
                    score = tl.where(valid, score, float('-inf'))
                    weight = tl.exp(score - shift[:, None])
                    denom = denom + tl.sum(weight, 1)
                    vbase = ((kt * H + (h0 + kh)) * W) * LAYOUT[4] + head * LAYOUT[5]
                    v = tl.load(V + vbase + kw[:, None] * LAYOUT[4] + d[None, :])
                    # One BF16 product; the accumulator and the denominator stay FP32,
                    # where every BF16 flash-attention kernel rounds.
                    o = o + tl.dot(weight.to(V.dtype.element_ty), v, out_dtype=tl.float32)
            o = o / denom[:, None]
            tl.store(O + (token[:, None] * HEADS + head) * 64 + d[None, :], o)


    @triton.jit
    def _cube_attention_strip(
        Q, K, V, O,
        T: tl.constexpr, H: tl.constexpr, W: tl.constexpr, HEADS: tl.constexpr,
        LAYOUT: tl.constexpr, CORES: tl.constexpr, M: tl.constexpr,
        SCALE: tl.constexpr,
    ):
        """Same attention, but the KV span is only the columns a 64-row Q tile needs.

        A Q tile of M rows reads columns [w-2, w+M+2) and nothing else: M + ks - 1 = 68
        for M=64, which the hardware wants padded to a multiple of 16, so 80. The
        sibling kernel loads the whole width row (W=128) instead, because a Triton
        block has to be a power of two and 80 is not one. Here it is two blocks,
        64 + 16 -- both at or above the 16 that tl.dot accepts as a minimum.

        Cube work per item therefore drops from 128 to 80 columns, 1.6x, and that
        ratio is the one structural advantage an Ascend C kernel holds over this one
        (there STRIP=80 is just a loop bound). This kernel exists to measure whether
        the advantage is reachable from Triton before anyone writes C to chase it:
        measured side by side, the C kernel already does 755 GFLOP against this
        family's 1208, and still takes 69.04 ms against 15.20 -- so the geometry was
        never what separated them.
        """
        GROUPS: tl.constexpr = W // M
        ITEMS: tl.constexpr = T * H * GROUPS * HEADS
        i = tl.arange(0, M)
        ba = tl.arange(0, 64)
        bb = tl.arange(0, 16)
        d = tl.arange(0, 64)
        for item in range(tl.program_id(0), ITEMS, CORES):
            head = item % HEADS
            w = item // HEADS % GROUPS * M
            h = item // (HEADS * GROUPS) % H
            t = item // (HEADS * GROUPS * H)
            rows = w + i
            token = (t * H + h) * W + rows
            q = tl.load(Q + token[:, None] * LAYOUT[0] + head * LAYOUT[1] + d[None, :])
            row_start = tl.minimum(tl.maximum(rows - 2, 0), W - 5)
            # `first` is a scalar, so `first + arange` keeps the address affine in the
            # block index and the K/V loads stay strided block moves on MTE rather
            # than becoming per-element predicated gathers.
            first = tl.minimum(tl.maximum(w - 2, 0), W - 80)
            ca = first + ba
            cb = first + 64 + bb
            h0 = tl.minimum(tl.maximum(h - 2, 0), H - 5)
            t0 = tl.maximum(0, t - 4)
            va = (ca[None, :] >= row_start[:, None]) & (ca[None, :] < row_start[:, None] + 5)
            vb = (cb[None, :] >= row_start[:, None]) & (cb[None, :] < row_start[:, None] + 5)
            shift = tl.full((M,), float('-inf'), tl.float32)
            for ct in range(t0, t + 1):
                for ch in range(0, 5):
                    cbase = ((ct * H + (h0 + ch)) * W) * LAYOUT[2] + head * LAYOUT[3]
                    cka = tl.load(K + cbase + ca[None, :] * LAYOUT[2] + d[:, None])
                    ckb = tl.load(K + cbase + cb[None, :] * LAYOUT[2] + d[:, None])
                    csa = tl.dot(q, cka, out_dtype=tl.float32) * SCALE
                    csb = tl.dot(q, ckb, out_dtype=tl.float32) * SCALE
                    shift = tl.maximum(shift, tl.max(tl.where(va, csa, float('-inf')), 1))
                    shift = tl.maximum(shift, tl.max(tl.where(vb, csb, float('-inf')), 1))
            denom = tl.full((M,), 0.0, tl.float32)
            o = tl.full((M, 64), 0.0, tl.float32)
            for kt in range(t0, t + 1):
                for kh in range(0, 5):
                    base = ((kt * H + (h0 + kh)) * W) * LAYOUT[2] + head * LAYOUT[3]
                    kka = tl.load(K + base + ca[None, :] * LAYOUT[2] + d[:, None])
                    kkb = tl.load(K + base + cb[None, :] * LAYOUT[2] + d[:, None])
                    sa = tl.dot(q, kka, out_dtype=tl.float32) * SCALE
                    sb = tl.dot(q, kkb, out_dtype=tl.float32) * SCALE
                    wa = tl.exp(tl.where(va, sa, float('-inf')) - shift[:, None])
                    wb = tl.exp(tl.where(vb, sb, float('-inf')) - shift[:, None])
                    denom = denom + tl.sum(wa, 1) + tl.sum(wb, 1)
                    vbase = ((kt * H + (h0 + kh)) * W) * LAYOUT[4] + head * LAYOUT[5]
                    vva = tl.load(V + vbase + ca[:, None] * LAYOUT[4] + d[None, :])
                    vvb = tl.load(V + vbase + cb[:, None] * LAYOUT[4] + d[None, :])
                    o = o + tl.dot(wa.to(V.dtype.element_ty), vva, out_dtype=tl.float32)
                    o = o + tl.dot(wb.to(V.dtype.element_ty), vvb, out_dtype=tl.float32)
            o = o / denom[:, None]
            tl.store(O + (token[:, None] * HEADS + head) * 64 + d[None, :], o)


@lru_cache(maxsize=16)
def _cube_available(device: torch.device) -> bool:
    if triton is None:
        return False
    try:
        with torch.npu.device(device):
            target = driver.active.get_current_target()
            if target.backend != "npu" or not str(target.arch).startswith("Ascend950PR"):
                return False
            return driver.active.utils.get_device_properties(device.index).get("num_aicore") == CUBE_CORES
    except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        # Unsupported or unavailable runtime: the caller can still use Torch.
        return False


def try_na3d_cube(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    kernel_size: Sequence[int],
    is_causal: Sequence[bool] | None = None,
    scale: float | None = None,
) -> Tensor | None:
    """Return None for unsupported inputs or targets before launching Cube."""
    # T, H, W and HEADS reach the kernel as constexpr arguments, so one shape is not
    # special -- `CUBE_SHAPE` is only the shape the tile was tuned on. The VAE
    # downsamples, and measured on pusht a step issues 23 na3d calls per sample across
    # FIVE shapes, of which that one carries 18.0% of the time; the other four carry
    # 82.0%. Accepting all of them is what turns the kernel's 1.34x over the torch
    # fallback into an end-to-end gain.
    if (
        query.device.type != "npu"
        or query.dtype != torch.bfloat16
        or query.ndim != 6
        or query.shape[0] != 1
        or query.shape[-1] != 64
        or tuple(kernel_size) != (5, 5, 5)
        or tuple(is_causal or ()) != (True, False, False)
    ):
        return None
    _, t_len, h_len, w_len, heads, _ = query.shape
    # The window arithmetic clamps with `H - 5` and `W - 5`, so a shorter axis than the
    # 5-wide window would index backwards.
    if h_len < 5 or w_len < 5 or t_len < 1:
        return None
    # One work item per width row. A row is the unit the kernel block-copies,
    # so splitting the row across items copies it once per item: at W=128 two
    # items of 64 read every slice twice. Measured 16.96 ms at M=64 against
    # 13.95 ms at M=W, same 7.69e-03 error. The score tile grows to W x W, which
    # is 64 KB of FP32 at W=128 and still fits local memory.
    m = w_len
    # The 80-column strip needs W a multiple of M=64 and at least the strip itself.
    # Off by default: this is a measurement of whether Triton can reach the Ascend C
    # kernel's geometry, not yet a production default.
    strip = (
        os.environ.get("LEROBOT_FLUX3_NA_STRIP", "0") != "0"
        and w_len % 64 == 0
        and w_len >= 80
    )
    if strip:
        m = 64
    tensors = (query, key, value)
    if any(
        x.device != query.device or x.shape != query.shape or x.dtype != query.dtype or x.stride(-1) != 1
        for x in tensors
    ) or (torch.is_grad_enabled() and any(x.requires_grad for x in tensors)):
        return None
    try:
        flat = tuple(x.view(1, -1, heads, 64) for x in tensors)
    except RuntimeError:
        return None  # Do not copy inputs just to make them fit the Cube layout.
    if not _cube_available(query.device):
        return None
    layout = tuple(s for x in flat for s in x.stride()[1:3])
    with torch.npu.device(query.device):
        out = torch.empty_like(query, memory_format=torch.contiguous_format)
        kern = _cube_attention_strip if strip else _cube_attention
        kern[(CUBE_CORES,)](
            *flat, out,
            t_len, h_len, w_len, heads, layout, CUBE_CORES, m,
            0.125 if scale is None else scale,
            num_warps=1, num_stages=1,
        )
    return out
