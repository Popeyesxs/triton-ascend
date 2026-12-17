// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_ANALYSIS_SCF_VALUE_FLOW_H
#define TRITON_TO_GRAPH_ANALYSIS_SCF_VALUE_FLOW_H

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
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

/// Propagate a monotone boolean property from init operands through loop
/// backedges, including the zero-trip path. Each slot can change once.
/// The caller supplies the body transfer function and owns the value state.
inline LogicalResult
propagateSCFLoopFlag(scf::ForOp loop, llvm::function_ref<bool(Value)> read,
                     llvm::function_ref<void(Value, bool)> record,
                     llvm::function_ref<bool(Block &)> visit) {
  auto args = loop.getRegionIterArgs();
  for (auto [arg, init] : llvm::zip_equal(args, loop.getInitArgs()))
    record(arg, read(init));
  for (unsigned round = 0; round <= args.size(); ++round) {
    if (!visit(*loop.getBody()))
      return failure();
    bool changed = false;
    for (auto [arg, value] : llvm::zip_equal(args, loop.getYieldedValues())) {
      if (read(value) && !read(arg)) {
        record(arg, true);
        changed = true;
      }
    }
    if (!changed) {
      for (auto [result, arg] : llvm::zip_equal(loop.getResults(), args))
        record(result, read(arg));
      return success();
    }
  }
  return failure();
}
} // namespace mlir::triton::graph
#endif
