// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_ANALYSIS_SCF_VALUE_FLOW_H
#define TRITON_TO_GRAPH_ANALYSIS_SCF_VALUE_FLOW_H

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::triton::graph {
/// Return borrowed targets in verified IR, without pruning unreachable edges.
/// Loop controls have no target. Unsupported edges and invalid slots fail.
inline FailureOr<SmallVector<Value, 2>> getSCFValueTargets(OpOperand &use) {
  Operation *op = use.getOwner();
  unsigned slot = use.getOperandNumber();
  if (auto loop = dyn_cast<scf::ForOp>(op)) {
    unsigned controls = loop.getNumControlOperands();
    if (slot < controls)
      return SmallVector<Value, 2>{};
    slot -= controls;
  } else if (isa<scf::YieldOp>(op)) {
    op = op->getParentOp();
  } else {
    return failure();
  }

  if (!op || !isa<scf::ForOp, scf::IfOp>(op) || slot >= op->getNumResults())
    return failure();
  SmallVector<Value, 2> targets;
  if (auto loop = dyn_cast<scf::ForOp>(op)) {
    if (slot >= loop.getNumRegionIterArgs())
      return failure();
    targets.push_back(loop.getRegionIterArg(slot));
  }
  targets.push_back(op->getResult(slot));
  return targets;
}
} // namespace mlir::triton::graph
#endif
