// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_BATCH_REWRITE_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_BATCH_REWRITE_H
#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "TritonToGraph/BlockBatching/BatchRewriteFinalizer.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/JSON.h"

namespace mlir::triton::cfg {

// Only the proven packed matrix path needs lane-specific address changes.
struct MatrixLanes {
  BatchRewriteWorkspace &workspace;
  llvm::DenseMap<Operation *, int64_t> periods{};

  Value pointerRecurrence(Value argument, Value initial, Value yielded,
                          scf::ForOp loop, IRRewriter &r) const;
  Operation *division(Operation *op, int64_t period, Value folded, Value lane,
                      IRRewriter &r) const;
  StringRef transposeLoad(triton::LoadOp load, Value ptr, RankedTensorType type,
                          IRRewriter &r, function_ref<Value(Value, Type)> lift,
                          Operation *&replacement) const;
};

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
  SmallVector<BatchLayoutPlan, 0> sourceLayouts;
  SmallVector<BatchEffectObligation, 0> pendingEffects;
  SmallVector<unsigned, 0> pendingTerminalReads;
  llvm::json::Object computation, matrixExtensions;
  bool effectsPlanned = false;
  BatchRewriteReport report;
  triton::FuncOp function;
  Operation *diagnosticOp;
  int axis;
  unsigned originalArgCount = 0;
  SmallVector<Operation *> validated, originals;
  SmallVector<scf::ForOp> loops;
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
  bool collect();
  std::string validateOp(Operation &op, unsigned indexBits);
  Result analyze(unsigned indexBits, bool fuseControlFlow);
  Result checkLoops(bool fuseControlFlow);
  LogicalResult planEffects();
  bool acceptPlan(BatchStrategy strategy,
                  std::optional<BatchLogicalAxis> loopAxis);
  Result rewriteVV();
  Result rewriteSequential(scf::ForOp scheduledLoop);
  Result rewriteCV(bool fuseControlFlow);
  Result lowerLanes(const MatrixLanes *matrix = nullptr);
  Result finalizeLanes(Value group, bool maskedBatch);
  Result publish(BatchResult<BatchAppliedRewrite> applied);
};
} // namespace mlir::triton::cfg
#endif
