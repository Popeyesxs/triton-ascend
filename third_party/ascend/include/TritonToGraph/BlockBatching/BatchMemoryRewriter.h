// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_MEMORY_REWRITER_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_MEMORY_REWRITER_H
#include "TritonToGraph/BlockBatching/BatchLayoutPlan.h"
#include "TritonToGraph/BlockBatching/BatchPlan.h"
#include "TritonToGraph/BlockBatching/BatchRewriteWorkspace.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include <optional>
namespace mlir::triton::cfg {
class BatchMemoryRewriter {
public:
  // A successful source proof leaves the selected axis's variation in scope.
  static bool probeColumnRegion(triton::FuncOp function,
                                const BatchRewriteWorkspace &scope,
                                ArrayRef<BatchAccessLayout> plans,
                                llvm::function_ref<bool()> analyzeVariation);

  // Called only inside the outer rewrite sandbox. A hard failure discards it.
  static LogicalResult rewriteViews(triton::FuncOp function,
                                    const BatchRewriteWorkspace &scope,
                                    const BatchPlan &plan,
                                    MutableArrayRef<BatchLayoutResult> results,
                                    Value group, unsigned originalArgCount);

private:
  explicit BatchMemoryRewriter(triton::FuncOp function,
                               unsigned originalArgs = 0)
      : r(function.getContext()), loc(function.getLoc()), function(function),
        originalArgs(originalArgs), block(&function.getBody().front()) {}
  graph::BlockValueBuilder r;
  Location loc;
  triton::FuncOp function;
  BatchProjection *projection = nullptr;
  unsigned originalArgs;
  ArrayRef<int64_t> targetShape;
  llvm::DenseMap<int64_t, Value> inductionVars;
  Value iterationLanes;
  Block *block;
  SmallVector<int64_t> semanticShape;
  llvm::DenseSet<Operation *> loads, stores;
  // A scalar constant has both a source for variation analysis and a literal
  // for materialization. Empty fields denote a load or an elementwise result.
  struct UniformInput {
    Value scalar;
    Attribute literal;
  };
  bool needsActiveMask = false;
  llvm::DenseMap<Value, UniformInput> checked;
  unsigned budget = 4096;
  IRMapping bindings;
  struct View {
    Value scalar, tensor, mask;
    BatchLayoutResult::Projection proof;
  };
  // A view binds a complete geometry. Different views can still share
  // common subexpressions in the same block and physical shape.
  struct {
    Operation *lastPointer = nullptr;
    DenseMap<const BatchLayoutPlan *, View> views{};
    IRMapping scalars, flat, tensors;
  } lowered;
  LogicalResult rewriteMemoryView(Operation *op, const BatchPlan &batch,
                                  const BatchAccessLayout &slot,
                                  BatchLayoutResult &result, Value group);
  LogicalResult emitView(const BatchPlan &batch, const BatchLayoutPlan &plan,
                         const BatchFacts::Access &fact, Value group,
                         View &view);
  FailureOr<Value> buildPointer(Operation *op, Value root, Value base,
                                Value offset, unsigned bytes);
  Value lower(Value value, IRMapping &values);
  LogicalResult replaceAccess(Operation *op, Value pointer, Value mask,
                              const BatchLayoutPlan &plan, int64_t factor);
  LogicalResult eraseColumnSources();
  Value constant(int64_t n);
  Value wide(Value value);
  Value splat(Value v, Type peer = {});
  Value expandAxis(Value value, unsigned axis);
  Value flatRange(int64_t extent);
  Value range(unsigned axis) {
    return expandAxis(flatRange(targetShape[axis]), axis);
  }
  Value predicate(Value expr, const BatchLayoutPlan &plan);
  static UniformInput uniformInput(Value value);
  bool supports(Value value);
  bool proveClosedRegion(ArrayRef<BatchAccessLayout> plans,
                         ArrayRef<Operation *> accesses,
                         std::optional<int64_t> laneWidth = std::nullopt);
  Value materializeRegion(Value value);
};
} // namespace mlir::triton::cfg
#endif
