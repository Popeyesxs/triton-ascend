// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_BATCH_REWRITE_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_BATCH_REWRITE_H
#include "TritonToGraph/BlockBatching/BatchPlan.h"
#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "TritonToGraph/BlockBatching/BatchRewriteWorkspace.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::cfg {

// Only the proven packed matrix path needs lane-specific address changes.
struct MatrixLanes {
  BatchRewriteWorkspace &workspace;

  Value pointerRecurrence(Value argument, Value initial, Value yielded,
                          scf::ForOp loop, IRRewriter &r) const;
  Operation *division(Operation *op, int64_t period, Value folded, Value lane,
                      IRRewriter &r) const;
  FailureOr<StringRef> transposeLoad(triton::LoadOp load, unsigned id,
                                     Value ptr, RankedTensorType type,
                                     IRRewriter &r,
                                     function_ref<Value(Value)> lift,
                                     Operation *&replacement) const;
};

// One candidate owns one sandbox. Source facts and the accepted plan outlive
// the source IR. Generated values never cross a sandbox boundary.
class BatchRewrite {
public:
  using Result = FailureOr<BatchRewriteReport>;
  explicit BatchRewrite(BatchRequest request)
      : request(request), axis(request.axis) {}
  enum class Mode { Analyze, Probe, Commit };
  Result rewriteInSandbox(ModuleOp source, Mode mode);

private:
  // On commit, keep borrowed definitions alive through destruction of the
  // planning block. Declines and probes leave the original body in place.
  Region retired;
  OwningOpRef<ModuleOp> sandbox;
  ModuleOp module;
  BatchRequest request;
  BatchRewriteWorkspace workspace;
  std::shared_ptr<const BatchPlan> plan;
  SmallVector<BatchAccessLayout, 0> sourceLayouts;
  // Source locations and roots stay per slot. Views may share a proof
  // in this sandbox until the guard has been written.
  SmallVector<BatchLayoutResult::Projection, 2> projections;
  SmallVector<BatchLayoutResult, 0> outcomes;
  BatchEffects pendingEffects;
  struct Aggregation {
    RankedTensorType type;
    int64_t axis = -1, loops = 0, branches = 0;
    bool scan = false;
    SmallVector<std::optional<unsigned>, 1> inputs;
    struct Target {
      unsigned id;
      RankedTensorType type;
      bool prefix;
    };
    SmallVector<Target, 1> targets;
    bool valid() const { return type && axis >= 0 && axis < type.getRank(); }
  };
  std::optional<SmallVector<Aggregation, 0>> aggregations;
  BatchMatrixContract matrix;
  bool effectsPlanned = false;
  BatchRewriteReport report;
  triton::FuncOp function;
  Operation *diagnosticOp;
  int axis;
  unsigned originalArgCount = 0;
  SmallVector<Operation *> validated;
  SmallVector<scf::ForOp> loops;
  Operation *pidSources[3] = {};
  bool cvControlFlow = false;
  scf::ForOp programLoopOp;
  const BatchLoopFact *programLoop = nullptr;
  std::optional<BatchLogicalAxis> logicalAxis;

  FailureOr<StringRef> analyzeAggregation();
  std::optional<BatchDiagnostic> analyzeVariation(int candidate);
  std::string computationJSON(bool mapped) const;
  void describeMapping() {
    report.selectedAxis = plan->axis();
    report.laneWidth = plan->factor();
  }
  void markAggregations();
  LogicalResult verifyEffects(ArrayRef<Operation *> effects);
  LogicalResult verifyEmission(bool maskedBatch = false, Value group = {});
  Result reject(StringRef reason);
  std::string validateSource();
  bool collect();
  std::string validateOp(Operation &op);
  Result analyze();
  Result checkLoops();
  LogicalResult planEffects();
  bool acceptPlan(BatchStrategy strategy,
                  std::optional<BatchLogicalAxis> loopAxis);
  Result rewriteVV();
  Result rewriteCV();
  LogicalResult rewriteStructuredCV();
  LogicalResult rewriteSpatialCV(std::string &reason);
  Result lowerLanes(const MatrixLanes *matrix = nullptr);
  LogicalResult setGridMapping();
  // A successful column proof leaves the selected axis's variation in scope.
  bool probeColumnRegion(ArrayRef<BatchAccessLayout> plans,
                         llvm::function_ref<bool()> analyzeVariation);
  LogicalResult rewriteViews(MutableArrayRef<BatchLayoutResult> results,
                             Value group);
  Result finalizeLanes(Value group, bool maskedBatch);
  Result publish(BatchSchedule emitted);
};
} // namespace mlir::triton::cfg
#endif
