// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchLoopForm.h"

#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::triton::cfg {

BatchResult<scf::ForOp> checkBatchLoopForm(Operation *function,
                                           BatchVaryingPredicate isVarying) {
  SmallVector<scf::ForOp> loops;
  function->walk<WalkOrder::PreOrder>(
      [&](scf::ForOp loop) { loops.push_back(loop); });
  return checkBatchLoopForm(function, loops, isVarying);
}

BatchResult<scf::ForOp> checkBatchLoopForm(Operation *function,
                                           ArrayRef<scf::ForOp> loops,
                                           BatchVaryingPredicate isVarying) {
  using Result = BatchResult<scf::ForOp>;
  scf::ForOp outer;
  for (auto loop : loops) {
    auto bounds = loop.getOperands().take_front(loop.getNumControlOperands());
    // Nested bounds must be defined outside the program loop, even when
    // their arithmetic appears invariant.
    if (outer && outer->isProperAncestor(loop))
      for (Value bound : bounds)
        if (!outer.isDefinedOutsideOfLoop(bound))
          return Result::decline(snapshotBatchDiagnostic(
              loop, "loop_form", "INNER_TRIP_COUNT_NOT_INVARIANT"));
    // A varying upper bound or step also changes the trip count.
    if (llvm::none_of(bounds, isVarying))
      continue;
    // Allow one program-axis loop directly at function top level, not inside
    // scf.if or another loop, and not alongside a second program-axis loop.
    // Retiling combines the program ID and one induction variable into a row
    // coordinate; multiple such loops require more than this mapping supports.
    if (outer || loop->getParentOp() != function)
      return Result::decline(snapshotBatchDiagnostic(
          loop, "loop_form", "UNPROVEN_LOOP_COALESCING"));
    outer = loop;
  }
  // A null handle is a valid straight-line program.
  return Result::success(outer);
}

bool batchLoopCarriesValues(scf::ForOp loop) {
  // Count iter_args without classifying reductions. Zero proves there are
  // no values carried across rows. Distinguishing reductions from passthrough
  // values would require following yields without admitting additional
  // currently supported cases.
  return !loop.getInitArgs().empty();
}

} // namespace mlir::triton::cfg
