"""Neighborhood attention for the flux3 VAE's narrow shapes, slices folded into N.

The shipping kernel in `na3d.py` walks the 25 (ct, ch) slices one at a time, so
each slice is a matmul of `[M,64] x [64,W]`. That is fine at W=128 and useless at
W=16: the Cube's fractal is 16x16, so `[16,64] x [64,16]` is one fractal in M and
one in N, and Triton measures 7.4 TFLOP/s on it -- 2.2% of the 335.3 peak. The
shape is the problem, not the language, and no width parameter fixes it.

This kernel folds SG slices into one matmul instead: `[M,64] x [64,SG*W]`. A
ceiling probe over SG (matmul only, same K traffic and the same GM writes for
every variant) measured, against the one-slice-at-a-time form:

    W=16   SG=5  3.63x     SG=8  3.90x     SG=25  4.78x
    W=32   SG=5  2.52x     SG=8  2.71x     SG=16  2.50x
    W=64   SG=5  1.72x     SG=8  1.74x
    W=128  SG=1  1.00x     SG=2  1.14x

SG = 5 is what this kernel uses, and not because it is the fastest in that table.
Slice s has `ct = t0 + s // 5` and `ch = h0 + s % 5`, so the five slices of group
g share one ct. Three things follow and all of them are structural:

  * A group is entirely live or entirely dead under the causal bound, so the
    dead-slice mask stays the scalar add `na3d.py` already uses. Any other SG
    straddles ct boundaries and needs a per-(t, group) mask tensor.
  * 25 = 5 * 5 exactly, so no slice slots are wasted. SG=8 would pad 25 slices
    to 32 and spend 28% of the matmul on dead columns, which turns its nominal
    3.90x into about 3.05x -- below SG=5.
  * The group is one contiguous run in GM. A row sits at
    `(ct * h_len + ch) * w_len + w`, and the group fixes ct while ch sweeps five
    consecutive values over every w, so the five slices are SG * w_len == N
    adjacent rows. Each group therefore stages its operands with one copy per
    operand rather than five, and the transposed V staging lands at a
    zero-based, full-row destination, which is the only form a GM->L1 copy with
    column padding accepts.
  * N = 80 keeps both GEMM B operands at 10 KB. L0B is 65536 bytes total and the
    two operands cannot share it: QK wants `transpose_B=True` with B as [N,D],
    PV wants it as [D,N], and one buffer used both ways is rejected outright
    ("Get different layout for b_l0"). At SG=25 the two are 100 KB and the
    kernel does not fit.

sids=1, where `na3d.py` uses 2. The UB-to-L1 probability store converts ND to NZ
and that scatter needs the UB row count divisible by 16. With two sub-blocks the
rows split, giving `M // 2`; at W=16 that is 8 and the compile fails with "UB
ND->NZ scatter requires rows divisible by 16, got 8". W=32 upward are fine with
two, so this is a W=16 constraint, not a property of folding.

The softmax is online over the G groups, as in `na3d.py`, but over 5 groups
rather than 25, so the alpha rescale of the `[M,64]` accumulator runs five times
instead of twenty-five. The probe cannot see that saving -- it has no softmax --
so the 3.63x understates the whole-kernel effect, while the probe's own weak
baseline (it writes every score matrix to GM, which no real kernel does)
overstates it.

What the finished kernel measures, against the production Triton kernel on the
same inputs, 60 paired samples each and 60/60 wins on both shapes:

    (1,23,8,16,32,64)  x72/step   0.4370 vs 1.8908 ms   4.33x   100.4 ms/step
    (1,45,8,16,32,64)  x8/step    0.8381 vs 4.0885 ms   4.88x    25.3 ms/step

Two thirds of that is the shape and one third is arithmetic, and the two should
not be conflated: Triton runs three matmuls (a prepass for the exact row maximum,
then QK again, then PV) where this runs two, so 1.5x comes from doing less work
and 2.85x from doing it in a better shape -- 7.1 -> 20.2 TFLOP/s on the work each
actually performs. Reading the raw rates off a two-matmul FLOP count would credit
the shape with all of it.

One bug here was worth more than the rest of the debugging put together, and it
is not visible in a single-group shape. The `l` accumulation needs
`S.mem_bar("VST_VLD")` before the whole-register load of `row_sum_ub`, because
the per-row sums are written with single-point ONEPT stores. Without it the load
returns the PREVIOUS group's sums, so `l` lags one group behind while alpha and
the PV accumulator are current. With one live group the four dead groups that
follow carry alpha == 1 and the lagging sum catches up exactly, so every token
with tt == 0 was correct and 104 of 384 -- precisely those with tt >= 1 -- were
not. A gate shape with a single group passes this kernel while it is wrong.
"""

# No `from __future__ import annotations` here, the same reason na3d.py gives:
# @T.prim_func resolves the parameter annotations itself, and deferring them
# turns `T.Tensor((ROWS_GM, D), dtype)` into a string evaluated in a scope where
# ROWS_GM is not bound -- "NameError: name 'ROWS_GM' is not defined" at build.

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

CUBE_CORES = 28
WINDOW = 5
HEAD_DIM = 64
NEG = -1.0e30
VL = 64
SG = WINDOW  # slices per group == the five h-slices sharing one ct


def na3d_fold(
    t_len: int,
    h_len: int,
    w_len: int,
    heads: int,
    dtype: str = "bfloat16",
    out_dtype: str = "float32",
    num_stages: int = 2,
):
    D = HEAD_DIM
    M = w_len
    N = SG * M
    # The SIMD passes read whole registers, so the row is padded up to a register
    # boundary. The matmul still produces only N columns; the pad columns are
    # zeroed once per group and carry NEG from the mask, which is neutral for the
    # maximum and gives exp() == 0, neutral for the sum.
    NPAD = ((N + VL - 1) // VL) * VL
    G = (WINDOW * WINDOW) // SG
    # Whole registers in a score row, plus the ragged tail. At W=16, N=80 gives
    # one full register and 16 lanes over.
    NREG = N // VL
    TAIL = N - NREG * VL
    TOKENS = t_len * h_len * w_len
    ROWS_GM = heads * TOKENS
    ITEMS = t_len * h_len * heads
    ROWS = M  # sids=1; see the module docstring
    SCALE = D**-0.5

    assert WINDOW * WINDOW == SG * G, "the slices must divide into whole groups"
    assert M % 16 == 0, f"the UB ND->NZ scatter needs rows divisible by 16, got {M}"
    assert ROWS <= VL, f"the row vectors must fit one register, got {ROWS}"
    assert N % 16 == 0, f"the matmul N must be whole fractals, got {N}"
    # The probability store is written out for one full register plus a tail,
    # which covers W=16 (N=80). W=32 gives N=160, two registers plus 32, and
    # needs the second register added here before it can use this kernel.
    assert NREG == 1, f"this kernel stores one full probability register, N//VL={NREG}"
    assert TAIL > 0, "a tail-free N would want the plain all-lanes store"
    assert h_len >= WINDOW and w_len >= WINDOW, "the window clamps with H-5 / W-5"

    @T.prim_func
    def main(
        Q: T.Tensor((ROWS_GM, D), dtype),
        K: T.Tensor((ROWS_GM, D), dtype),
        V: T.Tensor((ROWS_GM, D), dtype),
        MASK: T.Tensor((M, NPAD), "float32"),
        O: T.Tensor((ROWS_GM, D), out_dtype),
    ):
        with T.MixedKernel(CUBE_CORES, sids=1) as (bx, sid):
            q_l1 = T.alloc_l1((M, D), dtype)
            k_l1 = T.alloc_l1((N, D), dtype)
            v_l1 = T.alloc_l1((D, N), dtype)
            p_l1 = T.alloc_l1((M, N), dtype)
            qk_l0c = T.alloc_l0c((M, N), "float32")
            pv_l0c = T.alloc_l0c((M, D), "float32")
            qk_a_l0 = T.alloc_l0a((M, D), dtype)
            qk_b_l0 = T.alloc_l0b((N, D), dtype)
            pv_a_l0 = T.alloc_l0a((M, N), dtype)
            pv_b_l0 = T.alloc_l0b((D, N), dtype)
            # NPAD + VL, not NPAD: the pad-zeroing store below writes one whole
            # register at column N, and at N == 80 that reaches column 143.
            s_ub = T.alloc_shared((ROWS, NPAD + VL), "float32")
            # Exactly N wide, not NPAD: T.copy's ND->NZ conversion rejects a
            # column slice of a wider buffer ("ND->NZ source must cover full
            # contiguous rows at a 32-byte-aligned address"). N=80 bf16 is 160
            # bytes, 32-byte aligned, and 5 whole 16-column fractals.
            p_ub = T.alloc_shared((ROWS, N), dtype)
            o_ub = T.alloc_shared((ROWS, D), "float32")
            o_tmp_ub = T.alloc_shared((ROWS, D), "float32")
            mask_ub = T.alloc_shared((ROWS, NPAD), "float32")
            m_ub = T.alloc_shared((VL,), "float32")
            l_ub = T.alloc_shared((VL,), "float32")
            alpha_ub = T.alloc_shared((VL,), "float32")
            old_m_ub = T.alloc_shared((VL,), "float32")
            row_sum_ub = T.alloc_shared((VL,), "float32")

            T.copy(MASK[0:ROWS, 0:NPAD], mask_ub)
            T.annotate_buffer_versions({k_l1: 2, v_l1: 2, s_ub: 2, p_ub: 2, o_tmp_ub: 2})

            for item in T.Persistent([ITEMS], CUBE_CORES, bx):
                head = item % heads
                hh = item // heads % h_len
                tt = item // (heads * h_len)
                h0 = T.min(T.max(hh - 2, 0), h_len - WINDOW)
                t0 = T.max(0, tt - (WINDOW - 1))
                token0 = head * TOKENS + (tt * h_len + hh) * w_len

                T.copy(Q[token0 : token0 + M, 0:D], q_l1)
                with T.SimdVF():
                    init = S.pset(32, "PAT_ALL")
                    S.vsts(m_ub[0], S.vdup(T.float32(NEG), "float32", init), init, "NORM_B32")
                    S.vsts(l_ub[0], S.vdup(T.float32(0.0), "float32", init), init, "NORM_B32")
                    for i in range(ROWS):
                        S.vsts(o_ub[i, 0], S.vdup(T.float32(0.0), "float32", init), init, "NORM_B32")

                for g in T.Pipelined(G, num_stages=num_stages, annotations={"enable_offset": True}):
                    ct = t0 + g
                    # One copy per operand, not five. The group's slices share
                    # ct and run over ch = h0 .. h0+4 with every w, and a row's
                    # address is (ct * h_len + ch) * w_len + w, so the five are
                    # one contiguous run of SG * w_len == N rows in GM. Copying
                    # them per slice is also rejected outright: a GM->L1 copy
                    # needs a zero-based destination covering the full row axis
                    # ("Ascend GM->L1 col padding requires a zero-based
                    # destination region"), which a per-slice column offset into
                    # the transposed V staging is not.
                    kbase = head * TOKENS + (ct * h_len + h0) * w_len
                    T.copy(K[kbase : kbase + N, 0:D], k_l1)
                    T.copy(V[kbase : kbase + N, 0:D], v_l1[0:D, 0:N], transpose=True)

                    T.copy(q_l1, qk_a_l0)
                    T.copy(k_l1, qk_b_l0)
                    T.gemm(qk_a_l0, qk_b_l0, qk_l0c, transpose_B=True, clear_accum=True)
                    T.copy(qk_l0c, s_ub[0:ROWS, 0:N])

                    with T.SimdVF():
                        full = S.pset(32, "PAT_ALL")
                        one = S.pset(32, "PAT_VL1")
                        tail_m = S.pset(32, f"PAT_VL{TAIL}")
                        # The whole group is past the causal bound or none of it
                        # is, because its five slices share ct. Added as a scalar
                        # so the pipelined body keeps one shape. Group 0 has
                        # ct == t0 <= tt always, so the running maximum is finite
                        # from the first group on and a later dead group cannot
                        # make alpha a NaN.
                        dead = T.Select(ct > tt, T.float32(NEG), T.float32(0.0))

                        S.vsts(old_m_ub[0], S.vld(m_ub[0], "NORM"), full, "NORM_B32")

                        for r in range(ROWS):
                            # Zero the pad columns before they are read: the
                            # matmul writes only N, and whatever is left there
                            # would otherwise reach the maximum through the mask.
                            S.vsts(s_ub[r, N], S.vdup(T.float32(0.0), "float32", full), full, "NORM_B32")

                        S.mem_bar("VST_VLD")

                        for r in range(ROWS):
                            a0 = S.vadd(
                                S.vadds(
                                    S.vmuls(S.vld(s_ub[r, 0], "NORM"), T.float32(SCALE), full), dead, full
                                ),
                                S.vld(mask_ub[r, 0], "NORM"),
                                full,
                            )
                            a1 = S.vadd(
                                S.vadds(
                                    S.vmuls(S.vld(s_ub[r, VL], "NORM"), T.float32(SCALE), full), dead, full
                                ),
                                S.vld(mask_ub[r, VL], "NORM"),
                                full,
                            )
                            S.vsts(s_ub[r, 0], a0, full, "NORM_B32")
                            S.vsts(s_ub[r, VL], a1, full, "NORM_B32")
                            S.vsts(m_ub[r], S.vcmax(S.vmax(a0, a1, full), full), one, "ONEPT_B32")

                        S.mem_bar("VST_VLD")
                        S.vsts(
                            m_ub[0],
                            S.vmax(S.vld(m_ub[0], "NORM"), S.vld(old_m_ub[0], "NORM"), full),
                            full,
                            "NORM_B32",
                        )
                        S.mem_bar("VST_VLD")

                        for r in range(ROWS):
                            mb = S.vld(m_ub[r], "BRC_B32")
                            e0 = S.vexpdif(S.vld(s_ub[r, 0], "NORM"), mb, full)
                            e1 = S.vexpdif(S.vld(s_ub[r, VL], "NORM"), mb, full)
                            S.vsts(p_ub[r, 0], S.vcvt(e0, dtype, sat=False), full, "PK_B32")
                            # The tail: TAIL lanes, and `extent` because a PK_
                            # store would otherwise claim its default footprint
                            # of VL elements and run past p_ub's N columns.
                            S.vsts(
                                p_ub[r, NREG * VL],
                                S.vcvt(e1, dtype, sat=False),
                                tail_m,
                                "PK_B32",
                                extent=TAIL,
                            )
                            S.vsts(row_sum_ub[r], S.vcadd(S.vadd(e0, e1, full), full), one, "ONEPT_B32")

                        S.mem_bar("VST_VLD")
                        alpha_reg = S.vexpdif(S.vld(old_m_ub[0], "NORM"), S.vld(m_ub[0], "NORM"), full)
                        S.vsts(alpha_ub[0], alpha_reg, full, "NORM_B32")
                        S.vsts(
                            l_ub[0],
                            S.vadd(
                                S.vmul(S.vld(l_ub[0], "NORM"), alpha_reg, full),
                                S.vld(row_sum_ub[0], "NORM"),
                                full,
                            ),
                            full,
                            "NORM_B32",
                        )

                    T.copy(p_ub[0:ROWS, 0:N], p_l1[0:M, 0:N])
                    T.copy(p_l1, pv_a_l0)
                    T.copy(v_l1, pv_b_l0)
                    T.gemm(pv_a_l0, pv_b_l0, pv_l0c, transpose_B=True, clear_accum=True)
                    T.copy(pv_l0c, o_tmp_ub[0:ROWS, 0:D])

                    with T.SimdVF():
                        rm = S.pset(32, "PAT_ALL")
                        for i in range(ROWS):
                            al = S.vld(alpha_ub[i], "BRC_B32")
                            S.vsts(
                                o_ub[i, 0],
                                S.vadd(
                                    S.vmul(al, S.vld(o_ub[i, 0], "NORM"), rm),
                                    S.vld(o_tmp_ub[i, 0], "NORM"),
                                    rm,
                                ),
                                rm,
                                "NORM_B32",
                            )

                with T.SimdVF():
                    nm = S.pset(32, "PAT_ALL")
                    for i in range(ROWS):
                        den = S.vld(l_ub[i], "BRC_B32")
                        S.vsts(o_ub[i, 0], S.vdiv(S.vld(o_ub[i, 0], "NORM"), den, nm), nm, "NORM_B32")

                T.copy(o_ub[0:ROWS, 0:D], O[token0 : token0 + M, 0:D])

    return main


def band_mask_fold(w_len: int):
    """The [M, NPAD] mask: the in-window band tiled over the group's SG slices.

    One tensor for every (t, h, head): the band depends only on the row's own w
    position, and the causal bound is the scalar `dead` inside the kernel, so
    nothing here varies per item. The pad columns past N are NEG.
    """
    import torch

    M = w_len
    N = SG * M
    NPAD = ((N + VL - 1) // VL) * VL
    out = torch.full((M, NPAD), NEG, dtype=torch.float32)
    for r in range(M):
        lo = min(max(r - 2, 0), w_len - WINDOW)
        for j in range(SG):
            out[r, j * M + lo : j * M + lo + WINDOW] = 0.0
    return out


def build(t_len: int, h_len: int, w_len: int, heads: int, **kw):
    return tilelang.compile(
        na3d_fold(t_len, h_len, w_len, heads, **kw),
        out_idx=-1,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )
