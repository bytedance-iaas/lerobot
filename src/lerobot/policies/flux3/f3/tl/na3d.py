"""5x5x5 neighborhood attention for the flux3 VAE, in TileLang on Ascend 950.

Causal in time, noncausal in space -- the same operator the Triton kernel in
`flux3_neighborhood_cube.py` implements. Measured against it in one rotating
interleaved run at (1,45,64,128,4,64) on 28 Cube cores: 9.41 ms against 15.47,
100 pairs out of 100, a paired difference of +6.0420 ms with a 95% interval of
[+5.9854, +6.0987] -- 39.1% faster. Both arms were gated against the torch
reference before either was timed.

Why write this when a working Triton kernel exists -- and it is NOT the pass
count, although that is the easy answer. Triton makes **three** matmul passes:
its first computes the exact row maximum and carries only `tensor<128xf32>`
out, so its second **recomputes** QK before it can exponentiate. Online softmax
needs two, which takes the arithmetic from 1731 GFLOP to 1154. That saving is
worth almost nothing here, and both halves of the evidence say so:

  * this kernel before `enable_offset` was 15.17 ms at 76.1 TFLOP/s -- 2 passes
    and still tied with Triton's 3;
  * porting Triton itself to an online softmax lands at 14.01 ms, only 9.2%
    faster (100/100, [+1.378, +1.481] ms), because its per-pass efficiency
    drops 111.9 -> 82.4 TFLOP/s. Rescaling a [128,64] fp32 accumulator and the
    denominator by alpha on every slice costs about what the saved matmul was
    worth.

What this kernel actually wins on is software pipelining and data movement, at
122.7 TFLOP/s against 111.9: `enable_offset` alone is 1.56x, L0A/L0B operand
staging 1.10x, the `vsstb` NZ store 1.016x. Triton has no knob that
substitutes -- num_stages 1/2/3/4, omitting num_stages (the only way to reach
`NPUOptions`' `multibuffer=True` default), multibuffer True/False,
enable_preload, num_warps 1/2/4: 11 working configurations per kernel, all
within 0.8%, and `multibuffer_mode` does not compile. The levers below are
written into the kernel, not switched on in the compiler.

A hand-written Ascend C kernel tried exactly that and lost -- 29.62 ms against
15.35 -- for one reason: it had to materialise the score tile to GM, and that
write alone is 11.8 GB, 8.64 ms of pure bandwidth. TileLang removes the reason.
`T.dual_copy(l0c, ub)` is a hardware dual-destination copy, so scores go from
the Cube accumulator straight into UB and never reach GM, and
`T.dual_copy(ub, l1)` takes the probabilities back with an automatic ND-to-NZ
conversion. Those are the two hops that were blocked by DMA 32-byte
granularity in Ascend C.

Layout: Q/K/V/O are rank 2, `[HEADS*T*H*W, 64]`, with the head axis folded
into the row axis -- the caller passes the VAE's `[1,T,H,W,HEADS,64]` permuted
to `[HEADS, T*H*W, 64]`. The rank matters, not the permute: with a rank-3
`[tokens, heads, 64]` tensor every region `[a:b, head, 0:64]` keeps a degenerate
middle axis, and `T.dual_copy` rejects it outright ("Cannot infer dual_copy
split direction: src [8,64] vs dst [16,1,64]"), while the transposing
`T.copy(V[...], v_l1, transpose=True)` accepts it and silently picks the wrong
axes -- a failure disguised as success that cost a full debugging round. Rank 2
makes every copy here identical in form to the verified
`examples/ascend/flash_attention/core.py`.

ONE configuration ships, and the A/B switches that found it are gone. What they
measured, so it need not be rediscovered:

  kept, because each one measured out
    raw SIMD softmax instead of a SIMT one   2.82x
    T.Pipelined(annotations=enable_offset)   1.56x
    gemm operands staged through L0A/L0B     1.10x
    vsstb writing P straight to NZ           1.016x, bit-identical output
    num_stages=2                             best of 2/3

  removed, because each one measured flat or worse
    coalesced_width=1 (copied from rmsnorm)  3.87x SLOWER -- it is not an idiom
    num_stages=3                             1.9% worse
    buffer-version profiles 3-deep           flat
    SimdVF(latency=) with core.py's values   flat
    fetching V before the softmax            flat
    threads=2048 and the whole SIMT path     only ever reached 16.78 ms

This kernel is W=128 only (see the two asserts below), while the VAE issues five
shapes and this one carries 18% of the time, so `try_na3d_tilelang` gates on the
shape and the Triton kernel keeps the other four.
"""

# No `from __future__ import annotations` here: @T.prim_func resolves the
# parameter annotations with get_type_hints against the MODULE globals, and the
# shape constants are locals of na3d(). PEP 563 turns them into strings that
# cannot be evaluated there -- NameError: name 'TOKENS' is not defined.
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

CUBE_CORES = 28
WINDOW = 5  # kernel_size on all three axes
HEAD_DIM = 64  # the VAE's head_dim is always 64
# The softmax floor. Not -inf: a fully masked slice would then compute
# exp(-inf - (-inf)) = exp(nan). -1e30 keeps every branch finite, and
# exp(-1e30 - m) underflows to exactly 0 for any finite m.
NEG = -1.0e30
VL = 64  # Ascend fp32 SIMD lane count (2048-bit register)


def na3d(
    t_len: int,
    h_len: int,
    w_len: int,
    heads: int,
    dtype: str = "bfloat16",
    out_dtype: str = "float32",
    num_stages: int = 2,
    nz_store: bool | None = None,
):
    """Build the kernel. The four shape arguments are compile-time constants."""
    assert h_len >= WINDOW and w_len >= WINDOW, "the window clamps with H-5 / W-5"

    D = HEAD_DIM
    # One work item per whole width row, not per 64-row tile. A row is the unit
    # the kernel block-copies, so splitting it across items reads every key
    # slice once per item; Triton measured 16.96 ms at M=64 against 13.95 at M=W.
    M = w_len
    TOKENS = t_len * h_len * w_len
    ROWS_GM = heads * TOKENS
    ITEMS = t_len * h_len * heads
    # 25 slices, always. The causal bound makes some of them dead for t < 4, but
    # skipping them would make control flow differ between the two AIVs, which
    # the per-core task contract forbids. Masking a dead slice costs one matmul
    # and nothing else: measured 23.9 live slices on average, so 4.6% of extra
    # Cube work buys uniform control flow and no guards.
    SLICES = WINDOW * WINDOW
    # dual_copy's L0C->UB M-split gives each of the two AIVs half the rows.
    ROWS = M // 2
    SCALE = D**-0.5
    # A score row is REGS whole fp32 registers; the row-wise vectors (m, l, alpha,
    # row_sum) are one register with ROWS of its VL lanes live. W == 128 gives
    # REGS == 2 and ROWS == VL, W == 64 gives REGS == 1 and ROWS == VL // 2.
    assert M % VL == 0, f"a score row must be whole fp32 registers, got M={M}"
    REGS = M // VL
    assert ROWS <= VL, f"the row vectors must fit one register, got ROWS={ROWS} > VL={VL}"
    # Both SIMD bodies below are written out per REGS rather than looped, because a
    # traced `for c in range(REGS)` would give a Var that cannot index a Python list.
    assert REGS in (1, 2), f"only one or two registers per score row are written, got {REGS}"
    # Two ways to hand the probabilities to the second GEMM.
    #
    # The vsstb path writes them straight into NZ layout, but it merges two bf16
    # half-registers with vor into a uint16x128 and its stride operand counts 128
    # columns, so it is M == 128 only. Upstream core.py pins head_dim to 128 for
    # exactly this reason ("hardwired to D == 128 ... until the path is generalized").
    #
    # The PK path converts a whole fp32 register and stores it as 64 contiguous
    # bf16 with dist="PK_B32", the pattern deepgemm/kernels/epilogue.py uses. It
    # works at any REGS. Note it does NOT pass `part`: that selector is PART_EVEN /
    # PART_ODD, an interleave position, which is why core.py converts its even and
    # odd halves separately and ors them back together. Using part on a contiguous
    # row would scatter it to every other lane -- values all present, columns wrong.
    #
    # Giving up NZ costs 1.6%, measured, bit-identical (see p_ub below).
    if nz_store is None:
        nz_store = REGS == 2 and ROWS == VL
    assert not nz_store or (REGS == 2 and ROWS == VL), "the NZ store needs M == 128"

    @T.prim_func
    def main(
        Q: T.Tensor((ROWS_GM, D), dtype),
        K: T.Tensor((ROWS_GM, D), dtype),
        V: T.Tensor((ROWS_GM, D), dtype),
        # The additive band mask, 0 inside the window and NEG outside. It is a
        # constant for the whole kernel: lo(row) = clamp(row-2, 0, W-5) depends
        # only on the row, and with M == W there is one width group, so it does
        # not vary with the slice or the work item. Built on the host, where it
        # is testable, instead of with vci/vcmp/vsel here.
        MASK: T.Tensor((M, M), "float32"),
        O: T.Tensor((ROWS_GM, D), out_dtype),
    ):
        # sids=2 because the row mask needs the sub-core id: this AIV owns global
        # rows [sid*ROWS, (sid+1)*ROWS), and the window origin is per-row.
        with T.MixedKernel(CUBE_CORES, sids=2) as (bx, sid):
            q_l1 = T.alloc_l1((M, D), dtype)
            k_l1 = T.alloc_l1((M, D), dtype)
            v_l1 = T.alloc_l1((D, M), dtype)
            p_l1 = T.alloc_l1((M, M), dtype)

            qk_l0c = T.alloc_l0c((M, M), "float32")
            pv_l0c = T.alloc_l0c((M, D), "float32")
            # core.py stages both operands through L0A/L0B instead of feeding
            # T.gemm from L1. Both forms are supported -- the persistent GEMM
            # example feeds from L1 -- and measured here the staged form is
            # 1.10x, so it is the one that ships.
            qk_a_l0 = T.alloc_l0a((M, D), dtype)
            qk_b_l0 = T.alloc_l0b((M, D), dtype)
            pv_a_l0 = T.alloc_l0a((M, M), dtype)
            pv_b_l0 = T.alloc_l0b((D, M), dtype)

            s_ub = T.alloc_shared((ROWS, M), "float32")
            # The probabilities are written straight into NZ layout so the second
            # GEMM consumes them with no ND-to-NZ conversion, with one extra row
            # because the vsstb stride operand is ((ROWS+1) << 16) | 1.
            #
            # core.py's builder asserts head_dim == 128 for this path. That
            # assert does NOT bind here, and this was measured rather than
            # argued: P is [BR, BC] and D never enters it -- the stride is built
            # from ROWS and the 128 in uint16x128 is the register's bf16 lane
            # count, which is BC. core.py runs BR == BC == D == 128, which
            # conflates the three. Here BC == M == 128 and D is 64, and the
            # result is bit-identical to the plain ND store (max|diff| exactly
            # 0.0) while being 1.6% faster.
            p_ub = T.alloc_shared(((ROWS + 1) if nz_store else ROWS, M), dtype)
            if nz_store:
                T.annotate_layout({p_ub: make_ascend_compact_nz_layout(p_ub)})
            o_tmp_ub = T.alloc_shared((ROWS, D), "float32")
            o_ub = T.alloc_shared((ROWS, D), "float32")
            # VL lanes, not ROWS: every read of these is a whole-register "NORM"
            # load, so at ROWS < VL the tail must exist. It is initialised to the
            # same neutral values as the live lanes (NEG for the maximum, 0 for the
            # denominator), so the register-wide max / mul / add leave it inert.
            m_ub = T.alloc_shared((VL,), "float32")
            l_ub = T.alloc_shared((VL,), "float32")
            alpha_ub = T.alloc_shared((VL,), "float32")
            old_m_ub = T.alloc_shared((VL,), "float32")
            row_sum_ub = T.alloc_shared((VL,), "float32")
            mask_ub = T.alloc_shared((ROWS, M), "float32")

            # This AIV's half of the mask, read once for the whole kernel.
            T.copy(MASK[sid * ROWS : sid * ROWS + ROWS, 0:M], mask_ub)

            # The minimal set. core.py versions its KV tiles and score tile three
            # deep and double-buffers alpha; measured here that is flat, and L0C
            # is the constraint anyway -- qk_l0c is 64 KB and pv_l0c 32 KB, so
            # both cannot be doubled.
            T.annotate_buffer_versions({k_l1: 2, v_l1: 2, s_ub: 2, p_ub: 2, o_tmp_ub: 2})

            for item in T.Persistent([ITEMS], CUBE_CORES, bx):
                head = item % heads
                hh = item // heads % h_len
                tt = item // (heads * h_len)

                # Window origins, clamped exactly as the Triton kernel clamps them.
                h0 = T.max(T.min(hh - 2, h_len - WINDOW), 0)
                t0 = T.max(tt - (WINDOW - 1), 0)
                token0 = head * TOKENS + (tt * h_len + hh) * w_len

                T.copy(Q[token0 : token0 + M, 0:D], q_l1)

                with T.SimdVF():
                    full = S.pset(32, "PAT_ALL")
                    zero = S.vdup(T.float32(0.0), "float32", full)
                    S.vsts(m_ub[0], S.vdup(T.float32(NEG), "float32", full), full, "NORM_B32")
                    S.vsts(l_ub[0], zero, full, "NORM_B32")
                    for i in range(ROWS):
                        for c in range(0, D, VL):
                            S.vsts(o_ub[i, c], zero, full, "NORM_B32")

                # enable_offset is one line in core.py that this kernel did not
                # pass, and it is worth 1.56x -- the single largest thing that was
                # sitting in the example unused.
                for s in T.Pipelined(SLICES, num_stages=num_stages, annotations={"enable_offset": True}):
                    ct = t0 + s // WINDOW
                    ch = h0 + s % WINDOW
                    kbase = head * TOKENS + (ct * h_len + ch) * w_len

                    T.copy(K[kbase : kbase + M, 0:D], k_l1)
                    T.copy(q_l1[0:M, 0:D], qk_a_l0)
                    T.copy(k_l1[0:M, 0:D], qk_b_l0)
                    T.gemm(qk_a_l0, qk_b_l0, qk_l0c, transpose_B=True, clear_accum=True)
                    T.dual_copy(qk_l0c, s_ub[0:ROWS, 0:M])

                    # Raw SIMD, ported from examples/ascend/flash_attention/core.py's
                    # softmax macro. Three instructions there have no SIMT equivalent and
                    # are the reason for this path: `vexpdif` is a fused subtract-and-exp,
                    # `vcmax`/`vcadd` are hardware horizontal reductions rather than
                    # cross-thread reducers, and `vld2 DINTLV_B32` takes 128 elements in
                    # one load. VL == 64 and ROWS == VL == M/2, so a score row is exactly
                    # two registers and all ROWS row maxima merge in one.
                    #
                    # latency is left at the scheduler's model: core.py's measured
                    # per-macro values (400/735/318/1780) were tried here and are flat.
                    with T.SimdVF():
                        full = S.pset(32, "PAT_ALL")
                        one = S.pset(32, "PAT_VL1")
                        b16 = S.pset(16, "PAT_VL128")
                        if nz_store:
                            dst_nz = S.make_ubuf_ptr(T.access_ptr(p_ub[0, 0], "w", ROWS + 1, M), dtype)

                        # The whole slice is dead past the causal bound. Added as a scalar
                        # rather than skipped: a guard inside T.Pipelined would make the
                        # loop body conditional. Slice 0 has ct == t0 <= tt always, so the
                        # running maximum is finite from the first slice and a later dead
                        # slice contributes alpha = exp(0) = 1 and weights exp(-1e30) = 0.
                        dead = T.Select(ct > tt, T.float32(NEG), T.float32(0.0))

                        S.vsts(old_m_ub[0], S.vld(m_ub[0], "NORM"), full, "NORM_B32")

                        for r in range(ROWS):
                            if REGS == 2:
                                a0 = S.vadd(
                                    S.vadds(
                                        S.vmuls(S.vld(s_ub[r, 0], "NORM"), T.float32(SCALE), full),
                                        dead,
                                        full,
                                    ),
                                    S.vld(mask_ub[r, 0], "NORM"),
                                    full,
                                )
                                a1 = S.vadd(
                                    S.vadds(
                                        S.vmuls(S.vld(s_ub[r, VL], "NORM"), T.float32(SCALE), full),
                                        dead,
                                        full,
                                    ),
                                    S.vld(mask_ub[r, VL], "NORM"),
                                    full,
                                )
                                S.vsts(s_ub[r, 0], a0, full, "NORM_B32")
                                S.vsts(s_ub[r, VL], a1, full, "NORM_B32")
                                S.vsts(m_ub[r], S.vcmax(S.vmax(a0, a1, full), full), one, "ONEPT_B32")
                            else:
                                a0 = S.vadd(
                                    S.vadds(
                                        S.vmuls(S.vld(s_ub[r, 0], "NORM"), T.float32(SCALE), full),
                                        dead,
                                        full,
                                    ),
                                    S.vld(mask_ub[r, 0], "NORM"),
                                    full,
                                )
                                S.vsts(s_ub[r, 0], a0, full, "NORM_B32")
                                S.vsts(m_ub[r], S.vcmax(a0, full), one, "ONEPT_B32")

                        S.mem_bar("VST_VLD")
                        S.vsts(
                            m_ub[0],
                            S.vmax(S.vld(m_ub[0], "NORM"), S.vld(old_m_ub[0], "NORM"), full),
                            full,
                            "NORM_B32",
                        )
                        S.mem_bar("VST_VLD")

                        if nz_store:
                            for r in range(ROWS):
                                mb = S.vld(m_ub[r], "BRC_B32")
                                ev, od = S.vld2(s_ub[r, 0], "DINTLV_B32")
                                e_ev = S.vexpdif(ev, mb, full)
                                e_od = S.vexpdif(od, mb, full)
                                S.vsts(
                                    row_sum_ub[r],
                                    S.vcadd(S.vadd(e_ev, e_od, full), full),
                                    one,
                                    "ONEPT_B32",
                                )
                                merged = S.vor(
                                    T.reinterpret(S.vcvt(e_ev, dtype, full, sat=False, part=0), "uint16x128"),
                                    T.reinterpret(S.vcvt(e_od, dtype, full, sat=False, part=1), "uint16x128"),
                                    b16,
                                )
                                # update=True advances the pointer, so rows must be
                                # written in order -- this loop is sequential.
                                dst_nz = S.vsstb(
                                    T.reinterpret(merged, "bfloat16x128"),
                                    dst_nz,
                                    T.int32(((ROWS + 1) << 16) | 1),
                                    b16,
                                    update=True,
                                )
                        else:
                            # The general path. exp against the broadcast row maximum,
                            # then store the whole register as contiguous bf16 with
                            # dist="PK_B32" -- the deepgemm/kernels/epilogue.py pattern.
                            # No vld2, no part, no vor, so no 128-column assumption.
                            #
                            # `part` is deliberately absent: it selects PART_EVEN /
                            # PART_ODD, an interleave position, which is why the NZ path
                            # above converts its even and odd halves separately and ors
                            # them back. Passing part=0 for a contiguous row would
                            # scatter it to every other lane -- all the values present,
                            # every column in the wrong place.
                            for r in range(ROWS):
                                mb = S.vld(m_ub[r], "BRC_B32")
                                if REGS == 2:
                                    e0 = S.vexpdif(S.vld(s_ub[r, 0], "NORM"), mb, full)
                                    e1 = S.vexpdif(S.vld(s_ub[r, VL], "NORM"), mb, full)
                                    S.vsts(p_ub[r, 0], S.vcvt(e0, dtype, sat=False), full, "PK_B32")
                                    S.vsts(p_ub[r, VL], S.vcvt(e1, dtype, sat=False), full, "PK_B32")
                                    S.vsts(
                                        row_sum_ub[r],
                                        S.vcadd(S.vadd(e0, e1, full), full),
                                        one,
                                        "ONEPT_B32",
                                    )
                                else:
                                    e0 = S.vexpdif(S.vld(s_ub[r, 0], "NORM"), mb, full)
                                    S.vsts(p_ub[r, 0], S.vcvt(e0, dtype, sat=False), full, "PK_B32")
                                    S.vsts(row_sum_ub[r], S.vcadd(e0, full), one, "ONEPT_B32")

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

                    T.dual_copy(p_ub[0:ROWS, 0:M], p_l1[0:M, 0:M])

                    T.copy(V[kbase : kbase + M, 0:D], v_l1[0:D, 0:M], transpose=True)
                    T.copy(p_l1[0:M, 0:M], pv_a_l0)
                    T.copy(v_l1[0:D, 0:M], pv_b_l0)
                    T.gemm(pv_a_l0, pv_b_l0, pv_l0c, transpose_B=True, clear_accum=True)
                    T.dual_copy(pv_l0c, o_tmp_ub[0:ROWS, 0:D])

                    with T.SimdVF():
                        rm = S.pset(32, "PAT_ALL")
                        for i in range(ROWS):
                            al = S.vld(alpha_ub[i], "BRC_B32")
                            for c in range(0, D, VL):
                                S.vsts(
                                    o_ub[i, c],
                                    S.vadd(
                                        S.vmul(al, S.vld(o_ub[i, c], "NORM"), rm),
                                        S.vld(o_tmp_ub[i, c], "NORM"),
                                        rm,
                                    ),
                                    rm,
                                    "NORM_B32",
                                )

                with T.SimdVF():
                    nm = S.pset(32, "PAT_ALL")
                    for i in range(ROWS):
                        den = S.vld(l_ub[i], "BRC_B32")
                        for c in range(0, D, VL):
                            S.vsts(o_ub[i, c], S.vdiv(S.vld(o_ub[i, c], "NORM"), den, nm), nm, "NORM_B32")

                T.dual_copy(o_ub[0:ROWS, 0:D], O[token0 : token0 + M, 0:D])

    return main


def band_mask(w_len: int):
    """The additive band mask the kernel takes, `[W, W]` float32.

    Row `row` attends to keys `[lo, lo+5)` with `lo = clamp(row-2, 0, W-5)` --
    the Triton kernel's `row_start`. Zero there, NEG elsewhere, so the kernel
    adds it to the scaled scores. Built here rather than in the kernel because
    it is a compile-time constant of the shape and this form is testable.
    """
    import torch

    rows = torch.arange(w_len)
    lo = (rows - 2).clamp(0, w_len - WINDOW).unsqueeze(1)
    cols = torch.arange(w_len).unsqueeze(0)
    inside = (cols >= lo) & (cols < lo + WINDOW)
    return torch.where(inside, torch.zeros(()), torch.full((), NEG)).float()


def build(t_len, h_len, w_len, heads, **kw):
    """Compile the kernel; the returned callable takes (Q, K, V, MASK) -> O."""
    return tilelang.compile(
        na3d(t_len, h_len, w_len, heads, **kw),
        out_idx=-1,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )
