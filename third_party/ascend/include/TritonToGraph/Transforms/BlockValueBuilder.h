// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_TRANSFORMS_BLOCK_VALUE_BUILDER_H
#define TRITON_TO_GRAPH_TRANSFORMS_BLOCK_VALUE_BUILDER_H
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace mlir::triton::graph {
// Only register fresh, immutable, single-result computations. The table is
// local to one emission and expires before any recorded definition is erased.
class BlockValueBuilder final : public IRRewriter {
  DenseMap<size_t, SmallVector<Operation *, 1>> values;

public:
  using IRRewriter::IRRewriter;
  Value reuse(Operation *op) {
    assert(op->getNumResults() == 1 && op->use_empty());
    if (op->getNumRegions() || !isMemoryEffectFree(op))
      return op->getResult(0);
    using Eq = OperationEquivalence;
    auto hash = Eq::computeHash(op, Eq::directHashValue, Eq::ignoreHashValue,
                                Eq::IgnoreLocations);
    auto &bucket = values[llvm::hash_combine(op->getBlock(), hash)];
    for (Operation *prior : bucket)
      if (prior->getBlock() == op->getBlock() && prior->isBeforeInBlock(op) &&
          Eq::isEquivalentTo(prior, op, Eq::exactValueMatch, nullptr,
                             Eq::IgnoreLocations)) {
        eraseOp(op);
        return prior->getResult(0);
      }
    bucket.push_back(op);
    return op->getResult(0);
  }
  template <class Op, class... Args> Value make(Location loc, Args &&...args) {
    return reuse(create<Op>(loc, std::forward<Args>(args)...));
  }
};
} // namespace mlir::triton::graph
#endif
