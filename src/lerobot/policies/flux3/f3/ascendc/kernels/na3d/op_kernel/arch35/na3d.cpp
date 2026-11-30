/*
 * 3D neighborhood attention, 5x5x5 window, causal in time.
 *
 * WHY THIS IS NOT SHAPED LIKE A FLASH-ATTENTION KERNEL
 * ----------------------------------------------------
 * Along the width axis the window is a BAND: query row r attends to
 * kw in [rowStart(r), rowStart(r) + 5), and consecutive rows shift by one. A
 * flash-attention kernel would compute the full M x (M+4) score matrix for a
 * strip of M queries and send the out-of-window entries to -inf, which is
 * 6.8x redundant arithmetic at M=64 and needs Cube to be affordable. The band
 * form computes exactly the 125 valid slots per query with no mask at all:
 *
 *     score[i][slot(kt,kh,dw)] = sum_d q[i][d] * kBlk[sh(i) + dw][d]
 *
 * where kBlk is ONE strided block copy of (M+4) consecutive widths and `+ dw`
 * is a row offset inside local memory, which is free. Two consequences:
 *
 *   1. The 25 (kt, kh) key slices are 25 DataCopyPad block moves on MTE2, not
 *      1700 per-element predicated loads. Measured on the Triton version of
 *      this kernel, those predicated loads were the bottleneck: dropping the
 *      value-side load mask alone took it from 156.20 ms to 117.43 ms, while
 *      every arithmetic pipe sat under 2% (aic_mac_ratio 0.016).
 *   2. No Cube, so no AIC/AIV split and no cross-core sync. The matmul was
 *      never the cost -- useful FLOPs here are 47.2 GFLOP, which is 0.14 ms at
 *      the 335.3 TFLOP/s bf16 peak against a 115.7 ms kernel.
 *
 * All 125 slots fit local memory (125 * 64 floats = 32 KB), so the softmax is
 * one plain pass -- no online rescaling across tiles either.
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t HEAD_DIM = 64;       // channels per head; one vector repeat of fp32
constexpr uint32_t WIN = 5;             // 5x5x5
constexpr uint32_t MAX_SLOTS = WIN * WIN * WIN;
constexpr uint32_t B32_PER_BLOCK = 8;   // 32-byte block holds 8 floats
constexpr uint32_t B32_PER_REPEAT = 64; // one repeat is 64 floats == one row
constexpr uint32_t MAX_TILE_M = 64;
constexpr uint32_t MAX_STRIP = MAX_TILE_M + WIN - 1;

__aicore__ inline int32_t ClampI(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
} // namespace

class Na3dKernel {
  public:
    __aicore__ inline Na3dKernel() = delete;

    __aicore__ inline Na3dKernel(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR out,
                                 const Na3dTilingData *tiling, TPipe *pipe)
        : pipe_(pipe), blkIdx_(GetBlockIdx()) {
        lenT_ = tiling->lenT;
        lenH_ = tiling->lenH;
        lenW_ = tiling->lenW;
        heads_ = tiling->numHeads;
        tileM_ = tiling->tileM;
        coreNum_ = tiling->coreNum;
        scale_ = tiling->scale;

        strip_ = tileM_ + WIN - 1;
        groups_ = lenW_ / tileM_;
        items_ = lenT_ * lenH_ * groups_ * heads_;
        // A token's channels are contiguous; the next width is `heads * 64` away.
        widthStride_ = heads_ * HEAD_DIM;

        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(query));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(key));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(value));
        oGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out));

        pipe_->InitBuffer(qB16Buf_, MAX_TILE_M * HEAD_DIM * sizeof(bfloat16_t));
        pipe_->InitBuffer(kvB16Buf_, MAX_STRIP * HEAD_DIM * sizeof(bfloat16_t));
        pipe_->InitBuffer(qF32Buf_, MAX_TILE_M * HEAD_DIM * sizeof(float));
        pipe_->InitBuffer(kvF32Buf_, MAX_STRIP * HEAD_DIM * sizeof(float));
        pipe_->InitBuffer(prodBuf_, MAX_TILE_M * HEAD_DIM * sizeof(float));
        pipe_->InitBuffer(scoreBuf_, MAX_SLOTS * MAX_TILE_M * sizeof(float));
        pipe_->InitBuffer(rowBuf_, 2 * MAX_TILE_M * sizeof(float)); // running max, denom
        pipe_->InitBuffer(accBuf_, MAX_TILE_M * HEAD_DIM * sizeof(float));
        pipe_->InitBuffer(bcastBuf_, MAX_TILE_M * HEAD_DIM * sizeof(float));
        pipe_->InitBuffer(outB16Buf_, MAX_TILE_M * HEAD_DIM * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process() {
        LocalTensor<bfloat16_t> qB16 = qB16Buf_.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> kvB16 = kvB16Buf_.Get<bfloat16_t>();
        LocalTensor<float> qF32 = qF32Buf_.Get<float>();
        LocalTensor<float> kvF32 = kvF32Buf_.Get<float>();
        LocalTensor<float> prod = prodBuf_.Get<float>();
        LocalTensor<float> score = scoreBuf_.Get<float>();
        LocalTensor<float> rows = rowBuf_.Get<float>();
        LocalTensor<float> acc = accBuf_.Get<float>();
        LocalTensor<float> bcast = bcastBuf_.Get<float>();
        LocalTensor<bfloat16_t> outB16 = outB16Buf_.Get<bfloat16_t>();

        for (uint32_t item = blkIdx_; item < items_; item += coreNum_) {
            uint32_t head = item % heads_;
            uint32_t group = (item / heads_) % groups_;
            uint32_t h = (item / (heads_ * groups_)) % lenH_;
            uint32_t t = item / (heads_ * groups_ * lenH_);
            ComputeItem(t, h, group, head, qB16, kvB16, qF32, kvF32, prod, score, rows, acc, bcast, outB16);
        }
    }

  private:
    // Rows of the strip fall into three ranges by how rowStart() clamps. In the
    // middle range sh(i) = i + shiftC_, which is what makes the band form a
    // plain row offset; at most two rows at one end saturate.
    __aicore__ inline void WindowGeometry(uint32_t t, uint32_t h, uint32_t w0) {
        tBegin_ = (t >= WIN - 1) ? (t - (WIN - 1)) : 0;
        tCount_ = t - tBegin_ + 1;
        hBegin_ = static_cast<uint32_t>(ClampI(static_cast<int32_t>(h) - 2, 0, static_cast<int32_t>(lenH_ - WIN)));
        firstW_ = static_cast<uint32_t>(ClampI(static_cast<int32_t>(w0) - 2, 0, static_cast<int32_t>(lenW_ - WIN)));
        shiftC_ = static_cast<int32_t>(w0) - 2 - static_cast<int32_t>(firstW_);
        shiftLimit_ = static_cast<int32_t>(lenW_ - WIN - firstW_);
        // Leading rows whose window is pinned at width 0.
        nLo_ = 0;
        while (nLo_ < tileM_ && static_cast<int32_t>(nLo_) + shiftC_ < 0) {
            ++nLo_;
        }
        // Trailing rows whose window is pinned at width lenW - 5.
        nHi_ = 0;
        while (nHi_ < tileM_ - nLo_ &&
               static_cast<int32_t>(tileM_ - 1 - nHi_) + shiftC_ > shiftLimit_) {
            ++nHi_;
        }
        midCount_ = tileM_ - nLo_ - nHi_;
    }

    __aicore__ inline void CopyRows(const LocalTensor<bfloat16_t> &dst, const GlobalTensor<bfloat16_t> &src,
                                    uint64_t rowBase, uint32_t head, uint32_t rowCount) {
        // ONE strided block move for a whole (t, h) key slice: `rowCount`
        // consecutive widths, 64 contiguous channels each, `heads * 64` apart.
        DataCopyExtParams params;
        params.blockCount = static_cast<uint16_t>(rowCount);
        params.blockLen = HEAD_DIM * sizeof(bfloat16_t);
        params.srcStride = static_cast<uint32_t>((widthStride_ - HEAD_DIM) * sizeof(bfloat16_t));
        params.dstStride = 0;
        params.rsv = 0;
        DataCopyPadExtParams<bfloat16_t> pad;
        pad.isPad = false;
        pad.leftPadding = 0;
        pad.rightPadding = 0;
        pad.paddingValue = 0;
        DataCopyPad(dst, src[rowBase * widthStride_ + head * HEAD_DIM], params, pad);
    }

    // score[slot][*] = row-wise dot of q with kF32 shifted by `kRowOfMidBegin`.
    __aicore__ inline void DotSlot(const LocalTensor<float> &score, const LocalTensor<float> &prod,
                                   const LocalTensor<float> &qF32, const LocalTensor<float> &kF32,
                                   uint32_t slot, uint32_t dw) {
        uint32_t dst = slot * tileM_;
        if (midCount_ > 0) {
            int32_t kRow = static_cast<int32_t>(nLo_) + shiftC_ + static_cast<int32_t>(dw);
            Mul(prod, qF32[nLo_ * HEAD_DIM], kF32[static_cast<uint32_t>(kRow) * HEAD_DIM], midCount_ * HEAD_DIM);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(score[dst + nLo_], prod, HEAD_DIM, midCount_, 1, 1, HEAD_DIM / B32_PER_BLOCK);
            PipeBarrier<PIPE_V>();
        }
        // The saturated edge rows all read the same key row, so they cannot ride
        // the shift; there are at most two at one end.
        for (uint32_t i = 0; i < nLo_; ++i) {
            Mul(prod, qF32[i * HEAD_DIM], kF32[dw * HEAD_DIM], HEAD_DIM);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(score[dst + i], prod, HEAD_DIM, 1, 1, 1, HEAD_DIM / B32_PER_BLOCK);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t j = 0; j < nHi_; ++j) {
            uint32_t i = tileM_ - nHi_ + j;
            uint32_t kRow = static_cast<uint32_t>(shiftLimit_) + dw;
            Mul(prod, qF32[i * HEAD_DIM], kF32[kRow * HEAD_DIM], HEAD_DIM);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(score[dst + i], prod, HEAD_DIM, 1, 1, 1, HEAD_DIM / B32_PER_BLOCK);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void AccumSlot(const LocalTensor<float> &acc, const LocalTensor<float> &bcast,
                                     const LocalTensor<float> &score, const LocalTensor<float> &vF32,
                                     uint32_t slot, uint32_t dw) {
        uint32_t src = slot * tileM_;
        // acc[i][:] += w[i] * v[sh(i) + dw][:]; the weight is per row, so it has
        // to be spread across the 64 channels before the multiply.
        if (midCount_ > 0) {
            int32_t kRow = static_cast<int32_t>(nLo_) + shiftC_ + static_cast<int32_t>(dw);
            BroadCastRows(bcast, score[src + nLo_], midCount_);
            PipeBarrier<PIPE_V>();
            Mul(bcast, bcast, vF32[static_cast<uint32_t>(kRow) * HEAD_DIM], midCount_ * HEAD_DIM);
            PipeBarrier<PIPE_V>();
            Add(acc[nLo_ * HEAD_DIM], acc[nLo_ * HEAD_DIM], bcast, midCount_ * HEAD_DIM);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t i = 0; i < nLo_; ++i) {
            float w = score.GetValue(src + i);
            Muls(bcast, vF32[dw * HEAD_DIM], w, HEAD_DIM);
            PipeBarrier<PIPE_V>();
            Add(acc[i * HEAD_DIM], acc[i * HEAD_DIM], bcast, HEAD_DIM);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t j = 0; j < nHi_; ++j) {
            uint32_t i = tileM_ - nHi_ + j;
            uint32_t kRow = static_cast<uint32_t>(shiftLimit_) + dw;
            float w = score.GetValue(src + i);
            Muls(bcast, vF32[kRow * HEAD_DIM], w, HEAD_DIM);
            PipeBarrier<PIPE_V>();
            Add(acc[i * HEAD_DIM], acc[i * HEAD_DIM], bcast, HEAD_DIM);
            PipeBarrier<PIPE_V>();
        }
    }

    // One value per row spread over all 64 channels of that row.
    __aicore__ inline void BroadCastRows(const LocalTensor<float> &dst, const LocalTensor<float> &src,
                                         uint32_t rowCount) {
        for (uint32_t i = 0; i < rowCount; ++i) {
            Duplicate(dst[i * HEAD_DIM], src.GetValue(i), HEAD_DIM);
        }
    }

    __aicore__ inline void ComputeItem(uint32_t t, uint32_t h, uint32_t group, uint32_t head,
                                       const LocalTensor<bfloat16_t> &qB16, const LocalTensor<bfloat16_t> &kvB16,
                                       const LocalTensor<float> &qF32, const LocalTensor<float> &kvF32,
                                       const LocalTensor<float> &prod, const LocalTensor<float> &score,
                                       const LocalTensor<float> &rows, const LocalTensor<float> &acc,
                                       const LocalTensor<float> &bcast, const LocalTensor<bfloat16_t> &outB16) {
        uint32_t w0 = group * tileM_;
        WindowGeometry(t, h, w0);
        uint32_t slots = tCount_ * WIN * WIN;

        uint64_t qRowBase = (static_cast<uint64_t>(t) * lenH_ + h) * lenW_ + w0;
        CopyRows(qB16, qGm_, qRowBase, head, tileM_);
        PipeBarrier<PIPE_ALL>();
        Cast<float, bfloat16_t>(qF32, qB16, RoundMode::CAST_NONE, tileM_ * HEAD_DIM);
        PipeBarrier<PIPE_V>();
        Muls(qF32, qF32, scale_, tileM_ * HEAD_DIM);
        PipeBarrier<PIPE_V>();

        // Pass 1: every score. 25 block copies, 125 row-dots, no mask.
        uint32_t slot = 0;
        for (uint32_t kt = tBegin_; kt <= t; ++kt) {
            for (uint32_t kh = 0; kh < WIN; ++kh) {
                uint64_t rowBase = (static_cast<uint64_t>(kt) * lenH_ + (hBegin_ + kh)) * lenW_ + firstW_;
                CopyRows(kvB16, kGm_, rowBase, head, strip_);
                PipeBarrier<PIPE_ALL>();
                Cast<float, bfloat16_t>(kvF32, kvB16, RoundMode::CAST_NONE, strip_ * HEAD_DIM);
                PipeBarrier<PIPE_V>();
                for (uint32_t dw = 0; dw < WIN; ++dw) {
                    DotSlot(score, prod, qF32, kvF32, slot + dw, dw);
                }
                slot += WIN;
            }
        }

        // Softmax over the slot axis: 125 pairwise ops on tileM-long vectors,
        // which is why the scores are stored slot-major.
        LocalTensor<float> runMax = rows;
        LocalTensor<float> denom = rows[MAX_TILE_M];
        Duplicate(runMax, -3.4028235e38f, tileM_);
        Duplicate(denom, 0.0f, tileM_);
        PipeBarrier<PIPE_V>();
        for (uint32_t s = 0; s < slots; ++s) {
            Max(runMax, runMax, score[s * tileM_], tileM_);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t s = 0; s < slots; ++s) {
            Sub(score[s * tileM_], score[s * tileM_], runMax, tileM_);
            PipeBarrier<PIPE_V>();
            Exp(score[s * tileM_], score[s * tileM_], tileM_);
            PipeBarrier<PIPE_V>();
            Add(denom, denom, score[s * tileM_], tileM_);
            PipeBarrier<PIPE_V>();
        }

        // Pass 2: the same 25 block copies on the value side, weighted-summed.
        Duplicate(acc, 0.0f, tileM_ * HEAD_DIM);
        PipeBarrier<PIPE_V>();
        slot = 0;
        for (uint32_t kt = tBegin_; kt <= t; ++kt) {
            for (uint32_t kh = 0; kh < WIN; ++kh) {
                uint64_t rowBase = (static_cast<uint64_t>(kt) * lenH_ + (hBegin_ + kh)) * lenW_ + firstW_;
                CopyRows(kvB16, vGm_, rowBase, head, strip_);
                PipeBarrier<PIPE_ALL>();
                Cast<float, bfloat16_t>(kvF32, kvB16, RoundMode::CAST_NONE, strip_ * HEAD_DIM);
                PipeBarrier<PIPE_V>();
                for (uint32_t dw = 0; dw < WIN; ++dw) {
                    AccumSlot(acc, bcast, score, kvF32, slot + dw, dw);
                }
                slot += WIN;
            }
        }

        // Divide by the denominator, one row at a time (it is per row, not per channel).
        for (uint32_t i = 0; i < tileM_; ++i) {
            Muls(acc[i * HEAD_DIM], acc[i * HEAD_DIM], 1.0f / denom.GetValue(i), HEAD_DIM);
        }
        PipeBarrier<PIPE_V>();
        Cast<bfloat16_t, float>(outB16, acc, RoundMode::CAST_RINT, tileM_ * HEAD_DIM);
        PipeBarrier<PIPE_ALL>();

        DataCopyExtParams outParams;
        outParams.blockCount = static_cast<uint16_t>(tileM_);
        outParams.blockLen = HEAD_DIM * sizeof(bfloat16_t);
        outParams.srcStride = 0;
        outParams.dstStride = static_cast<uint32_t>((widthStride_ - HEAD_DIM) * sizeof(bfloat16_t));
        outParams.rsv = 0;
        DataCopyPad(oGm_[qRowBase * widthStride_ + head * HEAD_DIM], outB16, outParams);
        PipeBarrier<PIPE_ALL>();
    }

  private:
    TPipe *pipe_;
    GlobalTensor<bfloat16_t> qGm_, kGm_, vGm_, oGm_;
    TBuf<TPosition::VECCALC> qB16Buf_, kvB16Buf_, qF32Buf_, kvF32Buf_, prodBuf_;
    TBuf<TPosition::VECCALC> scoreBuf_, rowBuf_, accBuf_, bcastBuf_, outB16Buf_;

    uint32_t blkIdx_;
    uint32_t lenT_, lenH_, lenW_, heads_, tileM_, coreNum_;
    uint32_t strip_, groups_, items_, widthStride_;
    float scale_;
    // per-item window geometry
    uint32_t tBegin_, tCount_, hBegin_, firstW_, nLo_, nHi_, midCount_;
    int32_t shiftC_, shiftLimit_;
};

extern "C" __global__ __aicore__ void na3d(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR out,
                                           GM_ADDR workspace, GM_ADDR tiling) {
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    Na3dKernel op(query, key, value, out, &tilingData, &pipe);
    op.Process();
}
