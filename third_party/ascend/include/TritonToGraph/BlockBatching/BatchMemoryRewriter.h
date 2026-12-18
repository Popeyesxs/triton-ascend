// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_MEMORY_REWRITER_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_MEMORY_REWRITER_H
#include "TritonToGraph/BlockBatching/BatchLayoutPlan.h"
#include "TritonToGraph/BlockBatching/BatchPlan.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include <optional>
namespace mlir::triton::cfg {
class BatchMemoryRewriter {
public:
  // A successful source proof leaves the selected axis's variation in scope.
  static bool probeColumnRegion(triton::FuncOp function,
                                BatchRewriteWorkspace &scope,
                                ArrayRef<BatchLayoutPlan> plans,
                                unsigned indexBits);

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
  IRRewriter r;
  Location loc;
  triton::FuncOp function;
  unsigned originalArgs;
  SmallVector<int64_t> targetShape, coordinateMap;
  llvm::DenseMap<int64_t, Value> inductionVars;
  llvm::DenseMap<std::pair<Block *, int64_t>, Value> ranges;
  Value iterationLanes;
  Block *block;
  SmallVector<int64_t> semanticShape, regionShape;
  llvm::DenseSet<Operation *> loads, stores;
  // A scalar constant has both a source for variation analysis and a literal
  // for materialization. Empty fields denote a load or an elementwise result.
  struct UniformInput {
    Value scalar;
    Attribute literal;
  };
  llvm::DenseMap<Value, UniformInput> checked;
  unsigned budget = 4096;
  IRMapping bindings;
  LogicalResult rewriteMemoryView(Operation *op, const BatchPlan &batch,
                                  const BatchLayoutPlan &plan,
                                  BatchLayoutResult &result, Value group);
  LogicalResult emitView(Operation *op, const BatchPlan &batch,
                         const BatchLayoutPlan &plan, BatchLayoutResult &result,
                         Value group, unsigned fusedTarget,
                         ArrayRef<int64_t> expectedShape);
  FailureOr<Value> buildPointer(Operation *op, Value root, Value base,
                                Value offset);
  Value binary(BatchExpr::Kind kind, Value a, Value b);
  LogicalResult replaceAccess(Operation *op, Value pointer, Value mask,
                              ArrayRef<int64_t> expectedShape,
                              bool inColumnRegion);
  LogicalResult eraseColumnSources();
  Value constant(int64_t n);
  Value wide(Value value);
  std::optional<unsigned> mappedAxis(int64_t id) const;
  Value splat(Value v);
  Value expandAxis(Value value, unsigned axis);
  Value flatRange(int64_t extent);
  Value range(unsigned axis) {
    return expandAxis(flatRange(targetShape[axis]), axis);
  }
  Value axisMask(Value base, Value limit, unsigned axis);
  Value predicate(BatchExprRef expr);
  Value expression(BatchExprRef e);
  Value reshape(Value v, ArrayRef<int64_t> shape);
  static UniformInput uniformInput(Value value);
  bool supports(Value value);
  bool proveClosedRegion(ArrayRef<BatchLayoutPlan> plans,
                         ArrayRef<Operation *> accesses, int axis,
                         std::optional<int64_t> laneWidth = std::nullopt);
  Value materializeRegion(Value value);
};
} // namespace mlir::triton::cfg
#endif
