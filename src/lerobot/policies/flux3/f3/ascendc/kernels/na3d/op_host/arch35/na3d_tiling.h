/*
 * 3D neighborhood attention (5x5x5 window, causal in time) -- tiling data.
 *
 * Layout mirrors DrivingSDK's kernels/<op>/op_host/arch35/<op>_tiling.h so this
 * operator can move into that tree unchanged.
 */
#ifndef NA3D_TILING_H
#define NA3D_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Na3dTilingData)
TILING_DATA_FIELD_DEF(uint32_t, lenT)
TILING_DATA_FIELD_DEF(uint32_t, lenH)
TILING_DATA_FIELD_DEF(uint32_t, lenW)
TILING_DATA_FIELD_DEF(uint32_t, numHeads)
TILING_DATA_FIELD_DEF(uint32_t, headDim)
// Queries per width strip. One strip is one work item, so this also sets how
// many of the 25 key slices' rows are shared: a strip of M queries reads
// M + 4 consecutive widths per slice instead of 5 per query.
TILING_DATA_FIELD_DEF(uint32_t, tileM)
TILING_DATA_FIELD_DEF(uint32_t, coreNum)
TILING_DATA_FIELD_DEF(float, scale)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(Na3d, Na3dTilingData)
} // namespace optiling
#endif // NA3D_TILING_H
