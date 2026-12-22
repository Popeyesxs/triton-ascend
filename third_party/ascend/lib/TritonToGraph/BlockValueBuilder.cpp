// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/Transforms/BlockValueBuilder.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

using namespace mlir;
Value triton::graph::BlockValueBuilder::reuse(Operation *op) {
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
