// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_TRANSFORMS_BLOCK_VALUE_BUILDER_H
#define TRITON_TO_GRAPH_TRANSFORMS_BLOCK_VALUE_BUILDER_H
#include "mlir/IR/PatternMatch.h"

namespace mlir::triton::graph {
// Only register fresh, immutable, single-result computations. The table is
// local to one emission and expires before any recorded definition is erased.
class BlockValueBuilder final : public IRRewriter {
  DenseMap<size_t, SmallVector<Operation *, 1>> values;

public:
  using IRRewriter::IRRewriter;
  Value reuse(Operation *op);
  template <class Op, class... Args> Value make(Location loc, Args &&...args) {
    return reuse(create<Op>(loc, std::forward<Args>(args)...));
  }
};
} // namespace mlir::triton::graph
#endif
