// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_GUARD_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_GUARD_H
#include "TritonToGraph/BlockBatching/BatchProjection.h"

namespace mlir::triton::cfg::guard {
inline StringRef op(const BatchProjection &ir, Value v) {
  auto *op = v.getDefiningOp();
  if (!op)
    return ir.binding(v).name();
  if (auto cmp = dyn_cast<arith::CmpIOp>(op))
    return stringifyCmpIPredicate(cmp.getPredicate());
  if (isa<arith::AndIOp>(op))
    return "and";
  if (auto n = literal(v))
    return scalarBits(v) == 1 ? *n ? "true" : "false" : "const";
  return op->getName().stripDialect();
}
inline Value input(Value e, unsigned i = 0) {
  return sourceOperand(e.getDefiningOp()->getOperand(i));
}
} // namespace mlir::triton::cfg::guard
#endif
