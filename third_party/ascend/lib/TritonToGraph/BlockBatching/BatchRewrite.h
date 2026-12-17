// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_BATCH_REWRITE_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_BATCH_REWRITE_H
#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "TritonToGraph/BlockBatching/BatchRewriteFinalizer.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/JSON.h"

namespace mlir::triton::cfg {

bool isSelectedProgramDivision(Operation *op, int axis);
std::optional<int64_t> programDivisor(Operation *op);
std::optional<int64_t> coordinateStride(BatchExprRef expr, int axis,
                                        unsigned &budget);

// One candidate owns one sandbox. Source facts and the accepted plan outlive
// the source IR. Generated values never cross a sandbox boundary.
class BatchRewrite {
public:
  using Result = FailureOr<BatchRewriteReport>;
  BatchRewrite(ModuleOp module, BatchRequest request)
      : module(module), request(request), diagnosticOp(module.getOperation()),
        axis(request.axis) {}
  Result run(bool fuseControlFlow = false);

private:
  ModuleOp module;
  BatchRequest request;
  BatchRewriteWorkspace workspace;
  std::shared_ptr<const BatchPlan> plan;
  SmallVector<BatchEffectObligation, 0> pendingEffects;
  SmallVector<unsigned, 0> pendingTerminalReads;
  llvm::json::Object computation;
  BatchRewriteReport report;
  triton::FuncOp function;
  Operation *diagnosticOp;
  int axis;
  unsigned originalArgCount = 0;
  SmallVector<Operation *> validated, originals;
  Operation *pidSources[3] = {};
  bool cvControlFlow = false;
  scf::ForOp programLoopOp;
  const BatchLoopFact *programLoop = nullptr;
  std::optional<BatchLogicalAxis> logicalAxis;

  void describeComputation();
  void markAggregations();
  LogicalResult finalizeComputation(bool sequential);
  Result reject(StringRef reason);
  std::string validateSource(unsigned indexBits);
  bool collect(Block &body, unsigned depth);
  std::string validateOp(Operation &op, unsigned indexBits);
  Result analyze(unsigned indexBits, bool fuseControlFlow);
  Result checkLoops(bool fuseControlFlow);
  LogicalResult planEffects();
  bool acceptPlan(BatchStrategy strategy,
                  std::optional<BatchLogicalAxis> loopAxis,
                  SmallVector<BatchLayoutPlan, 0> layouts = {});
  Result rewriteVV();
  Result rewriteSequential(scf::ForOp scheduledLoop);
  Result rewriteCV(bool fuseControlFlow);
  Result lowerLanes(bool maskedBatch = false);
  Result finalizeLanes(Value group, bool maskedBatch);
  Result publish(BatchResult<BatchAppliedRewrite> applied);
};
} // namespace mlir::triton::cfg
#endif
