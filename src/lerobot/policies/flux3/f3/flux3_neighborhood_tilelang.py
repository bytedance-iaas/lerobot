# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TileLang neighborhood attention, for the one FLUX3 shape whose width is 128.

The kernel in `tl/na3d.py` is 39.1% faster than the Triton kernel in
`flux3_neighborhood_cube.py` at the production shape, but it does not slot in for
free, and it covers less:

  * It compiles for W=128 only. Two asserts pin it there -- a score row is exactly
    two fp32 SIMD registers and all row maxima merge in one -- and on pusht that
    is one of the five shapes a step issues, carrying 18.0% of the na3d time. The
    other four keep going to Triton.
  * Its operands are rank 2 and head-major, `[HEADS*T*H*W, 64]`, while the VAE's
    tensors are `[1,T,H,W,HEADS,64]`, head-minor. That is a transpose, so three
    inputs have to be copied in and the output copied back. Rank 2 is not a
    preference: with a rank-3 `[tokens, heads, 64]` operand every region
    `[a:b, head, 0:64]` keeps a degenerate middle axis and `T.dual_copy` refuses
    it outright.
  * It writes fp32, so the output copy also casts.

Each copy is one pass, via `copy_` into a preallocated destination, which converts
layout and dtype together -- going through `reshape(...).to(bf16)` instead would
make the output two passes. Whether what is left of the 6.06 ms saving pays for
that traffic is a question for the benchmark, not for arithmetic: see
LEROBOT_FLUX3_NA_TILELANG below for the switch, and the module docstring of
tl/na3d.py for where the speed comes from (pipelining, not the pass count).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import torch
from torch import Tensor

try:
    import tilelang  # noqa: F401  -- presence only; the kernel imports what it needs
except ImportError:
    tilelang = None

from .tl.na3d import HEAD_DIM, WINDOW

# Two kernels, picked by width, because one structure does not serve both ends
# of the shape range.
#
# tl/na3d.py walks the 25 (ct, ch) slices one at a time. Its shape algebra wants
# a score row to be a whole number of fp32 SIMD registers (W % 64 == 0) and at
# most two of them (W <= 128): W=128 takes the vsstb NZ store, W=64 the general
# PK store, measured bit-identical to each other at W=128 (max|diff| 0.0).
# One slice at a time is fine when the matmul is [128,64] x [64,128]; at W=16 it
# is [16,64] x [64,16], one fractal each way, and Triton gets 7.1 TFLOP/s on it.
#
# tl/na3d_fold.py folds the five slices that share a ct into one [16,64] x [64,80]
# matmul instead. Measured against the production Triton kernel, same inputs,
# paired 60/60 both shapes:
#
#   (1,23,8,16,32,64)  x72/step   0.4370 vs 1.8908 ms   4.33x    100.4 ms/step
#   (1,45,8,16,32,64)  x8/step    0.8381 vs 4.0885 ms   4.88x     25.3 ms/step
#
# Of that 4.33x, 1.5x is Triton doing a third matmul (its exact prepass maximum)
# and 2.85x is the folded shape: 7.1 -> 20.2 TFLOP/s on the work actually done.
#
# Together the three widths are 120 of the 184 na3d calls per training step and
# 61.5% of the operator's time. W=32 is the one left, and it needs the folded
# kernel's second probability register before it can use it.
TILELANG_WIDTHS = (16, 64, 128)
# Widths served by the folded kernel rather than the slice-at-a-time one.
_FOLD_WIDTHS = (16,)
# SCALE is baked in as D**-0.5 at compile time, so a caller-supplied scale that
# differs cannot be honoured.
TILELANG_SCALE = HEAD_DIM**-0.5


@lru_cache(maxsize=8)
def _compiled(t_len: int, h_len: int, w_len: int, heads: int):
    if w_len in _FOLD_WIDTHS:
        from .tl.na3d_fold import build as build_fold

        return build_fold(t_len, h_len, w_len, heads)
    from .tl.na3d import build

    return build(t_len, h_len, w_len, heads)


@lru_cache(maxsize=8)
def _band_mask(w_len: int, device_index: int) -> Tensor:
    """The additive mask the chosen kernel takes.

    The two kernels want different shapes -- [W, W] for the slice-at-a-time one,
    [W, NPAD] with the band tiled over the group's five slices for the folded one
    -- so this follows the same width split as `_compiled`.
    """
    dev = torch.device("npu", device_index)
    if w_len in _FOLD_WIDTHS:
        from .tl.na3d_fold import band_mask_fold

        return band_mask_fold(w_len).to(dev)
    from .tl.na3d import band_mask

    return band_mask(w_len).to(dev)


def try_na3d_tilelang(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    kernel_size: Sequence[int],
    is_causal: Sequence[bool] | None = None,
    scale: float | None = None,
) -> Tensor | None:
    """Return None for anything this kernel does not cover, before compiling."""
    if tilelang is None:
        return None
    if (
        query.device.type != "npu"
        or query.dtype != torch.bfloat16
        or query.ndim != 6
        or query.shape[0] != 1
        or query.shape[-1] != HEAD_DIM
        or query.shape[3] not in TILELANG_WIDTHS
        or tuple(kernel_size) != (WINDOW, WINDOW, WINDOW)
        or tuple(is_causal or ()) != (True, False, False)
        or (scale is not None and scale != TILELANG_SCALE)
    ):
        return None
    _, t_len, h_len, w_len, heads, _ = query.shape
    # Same clamp as the Triton kernel: a shorter axis than the 5-wide window would
    # index backwards.
    if h_len < WINDOW or t_len < 1:
        return None
    tensors = (query, key, value)
    if any(
        x.device != query.device or x.shape != query.shape or x.dtype != query.dtype or x.stride(-1) != 1
        for x in tensors
    ) or (torch.is_grad_enabled() and any(x.requires_grad for x in tensors)):
        return None

    tokens = t_len * h_len * w_len
    with torch.npu.device(query.device):
        try:
            kernel = _compiled(t_len, h_len, w_len, heads)
            mask = _band_mask(w_len, query.device.index or 0)
        except Exception:  # noqa: BLE001  -- a compile failure must fall back, not crash the VAE
            return None

        def head_major(x: Tensor) -> Tensor:
            dst = torch.empty((heads * tokens, HEAD_DIM), dtype=x.dtype, device=x.device)
            dst.view(heads, tokens, HEAD_DIM).copy_(x.view(tokens, heads, HEAD_DIM).permute(1, 0, 2))
            return dst

        flat = tuple(head_major(x) for x in tensors)
        out32 = kernel(*flat, mask)
        out = torch.empty_like(query, memory_format=torch.contiguous_format)
        out.view(tokens, heads, HEAD_DIM).copy_(out32.view(heads, tokens, HEAD_DIM).permute(1, 0, 2))
    return out
