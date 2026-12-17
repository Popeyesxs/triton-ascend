// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_SHAPE_MODELS_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_SHAPE_MODELS_H
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
namespace mlir::triton::cfg {
// Clone one validated shape, reduction, scan or dot with a leading lane
// dimension. The mapping must cover operands and combiner captures.
Operation *cloneWithLaneAxis(Operation *op, TypeRange results,
                             IRMapping &operands, IRRewriter &rewriter);
} // namespace mlir::triton::cfg
#endif
