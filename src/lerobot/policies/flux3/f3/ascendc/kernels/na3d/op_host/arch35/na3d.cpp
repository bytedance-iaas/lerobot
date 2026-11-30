/*
 * 3D neighborhood attention, 5x5x5 window, causal in time and noncausal in
 * space -- the pattern NATTEN's na3d uses and flux3's video VAE calls 23 times
 * per sample across five shapes.
 *
 * Inputs are (1, T, H, W, heads, 64) bf16, contiguous, so a token's channels
 * are contiguous and consecutive widths are `heads * 64` apart. That stride is
 * what lets the kernel read each of the 25 (t, h) key slices as ONE strided
 * block copy instead of a per-element gather; see the kernel for why that is
 * the whole point of this operator.
 */
#include <cstdint>

#include "na3d_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint32_t Q_IDX = 0;
constexpr uint32_t DIM_T = 1;
constexpr uint32_t DIM_H = 2;
constexpr uint32_t DIM_W = 3;
constexpr uint32_t DIM_HEADS = 4;
constexpr uint32_t DIM_D = 5;
constexpr uint32_t WINDOW = 5;
constexpr uint32_t HEAD_DIM = 64;
constexpr uint32_t MAX_TILE_M = 64;
constexpr uint32_t LOCAL_MEM_SIZE = 192 * 1024;
} // namespace

namespace optiling {
static ge::graphStatus TilingFuncForNa3d(gert::TilingContext *context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto queryTensor = context->GetInputTensor(Q_IDX);
    if (queryTensor == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto shape = queryTensor->GetStorageShape();
    if (shape.GetDimNum() != 6) {
        return ge::GRAPH_FAILED;
    }
    uint32_t lenT = static_cast<uint32_t>(shape.GetDim(DIM_T));
    uint32_t lenH = static_cast<uint32_t>(shape.GetDim(DIM_H));
    uint32_t lenW = static_cast<uint32_t>(shape.GetDim(DIM_W));
    uint32_t numHeads = static_cast<uint32_t>(shape.GetDim(DIM_HEADS));
    uint32_t headDim = static_cast<uint32_t>(shape.GetDim(DIM_D));

    // The window arithmetic clamps with `H - 5` and `W - 5`; a shorter axis than
    // the window would index backwards.
    if (headDim != HEAD_DIM || lenH < WINDOW || lenW < WINDOW || lenT < 1) {
        return ge::GRAPH_FAILED;
    }

    // One strip must divide the width and fit inside it. A wider strip shares more
    // of each key slice -- a strip of M reads M + 4 widths for M queries, so the
    // read amplification is 1 + 4/M -- but the score buffer is M * 125 floats, so
    // 64 is where both still fit comfortably in local memory.
    uint32_t tileM = MAX_TILE_M;
    while (tileM > 1 && (lenW % tileM != 0 || tileM > lenW)) {
        tileM >>= 1;
    }
    if (lenW % tileM != 0) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = platform.GetCoreNumAiv();
    uint32_t items = lenT * lenH * (lenW / tileM) * numHeads;
    if (coreNum > items) {
        coreNum = items;
    }
    context->SetBlockDim(coreNum);
    context->SetLocalMemorySize(LOCAL_MEM_SIZE);

    Na3dTilingData tiling;
    tiling.set_lenT(lenT);
    tiling.set_lenH(lenH);
    tiling.set_lenW(lenW);
    tiling.set_numHeads(numHeads);
    tiling.set_headDim(headDim);
    tiling.set_tileM(tileM);
    tiling.set_coreNum(coreNum);
    tiling.set_scale(1.0f / 8.0f); // headDim == 64

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShapeForNa3d(gert::InferShapeContext *context) {
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape *queryShape = context->GetInputShape(0);
    gert::Shape *outShape = context->GetOutputShape(0);
    if (queryShape == nullptr || outShape == nullptr) {
        return GRAPH_FAILED;
    }
    *outShape = *queryShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataTypeForNa3d(gert::InferDataTypeContext *context) {
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Na3d).InferShape(InferShapeForNa3d).InferDataType(InferDataTypeForNa3d);
} // namespace ge

namespace ops {
class Na3d : public OpDef {
  public:
    explicit Na3d(const char *name) : OpDef(name) {
        this->Input("query")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("key")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("value")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShapeForNa3d).SetInferDataType(ge::InferDataTypeForNa3d);
        this->AICore().SetTiling(optiling::TilingFuncForNa3d);
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(Na3d);
} // namespace ops
