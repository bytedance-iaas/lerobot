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

# The widths the kernel compiles for, from the shape algebra in tl/na3d.py: a
# score row must be a whole number of fp32 SIMD registers (W % 64 == 0) and at
# most two of them (W <= 128). W=128 uses the vsstb NZ store, W=64 the general
# PK store -- measured bit-identical to each other at W=128 (max|diff| 0.0).
#
# These are the VAE's two widest na3d shapes: (1,45,64,128,4,64) and
# (1,45,32,64,8,64), together 40.5% of the operator's time per training step.
# The remaining three are W=32 and W=16, which need a different structure
# (folding the 25 slices into the matmul's N dimension) and still go to Triton.
TILELANG_WIDTHS = (64, 128)
# SCALE is baked in as D**-0.5 at compile time, so a caller-supplied scale that
# differs cannot be honoured.
TILELANG_SCALE = HEAD_DIM**-0.5


@lru_cache(maxsize=8)
def _compiled(t_len: int, h_len: int, w_len: int, heads: int):
    from .tl.na3d import build

    return build(t_len, h_len, w_len, heads)


@lru_cache(maxsize=8)
def _band_mask(w_len: int, device_index: int) -> Tensor:
    from .tl.na3d import band_mask

    return band_mask(w_len).to(torch.device("npu", device_index))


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
