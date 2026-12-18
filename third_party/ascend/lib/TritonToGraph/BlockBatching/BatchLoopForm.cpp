// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchLoopForm.h"

#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::triton::cfg {

BatchResult<scf::ForOp> checkBatchLoopForm(Operation *function,
                                           BatchVaryingPredicate isVarying) {
  scf::ForOp programLoop;
  BatchDiagnostic first;
  auto walk = function->walk<WalkOrder::PreOrder>([&](scf::ForOp loop) {
    scf::ForOp outer = programLoop;
    auto bounds = loop.getOperands().take_front(loop.getNumControlOperands());
    // Nested bounds must be defined outside the program loop, even when
    // their arithmetic appears invariant.
    if (outer && outer->isProperAncestor(loop))
      for (Value bound : bounds)
        if (!outer.isDefinedOutsideOfLoop(bound)) {
          first = snapshotBatchDiagnostic(loop, "loop_form",
                                          "INNER_TRIP_COUNT_NOT_INVARIANT");
          return WalkResult::interrupt();
        }
    // A varying upper bound or step also changes the trip count.
    if (llvm::none_of(bounds, isVarying))
      return WalkResult::advance();
    // Allow one program-axis loop directly at function top level, not inside
    // scf.if or another loop, and not alongside a second program-axis loop.
    // Retiling combines the program ID and one induction variable into a row
    // coordinate; multiple such loops require more than this mapping supports.
    if (outer || loop->getParentOp() != function) {
      first = snapshotBatchDiagnostic(loop, "loop_form",
                                      "UNPROVEN_LOOP_COALESCING");
      return WalkResult::interrupt();
    }
    programLoop = loop;
    return WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return BatchResult<scf::ForOp>::decline(std::move(first));
  // A null handle is a valid straight-line program.
  return BatchResult<scf::ForOp>::success(programLoop);
}

bool batchLoopCarriesValues(scf::ForOp loop) {
  // Count iter_args without classifying reductions. Zero proves there are
  // no values carried across rows. Distinguishing reductions from passthrough
  // values would require following yields without admitting additional
  // currently supported cases.
  return !loop.getInitArgs().empty();
}

} // namespace mlir::triton::cfg
