// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_BATCHANALYZER_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_BATCHANALYZER_H
#include "TritonToGraph/BlockBatching/BatchResult.h"
#include "TritonToGraph/BlockBatching/BatchRewriteWorkspace.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
namespace mlir::triton::cfg {
unsigned getBatchIndexBitWidth(ModuleOp module);
class BatchAnalyzer {
  using E = Value;
  using Axes = SmallVector<E>;
  struct Pointer {
    int root = -1;
    E offset;
    SmallVector<E> checks;
    void shift(BatchProjection &, E change, bool subtract = false);
    explicit operator bool() const { return root >= 0; }
  };
  triton::FuncOp function;
  BatchRewriteWorkspace &workspace;
  std::shared_ptr<BatchProjection> storage;
  BatchProjection &ir;
  static constexpr unsigned kBudget = 1024;
  unsigned indexBits, budget = kBudget;
  bool scalarBounds = false, allowDeviceAddress = false,
       normalizedPointer = false, pointerRecurrences = false;
  E constant(int64_t value, unsigned bits = 64) {
    return ir.constant(value, bits);
  }
  bool spend(Value);
  void fail(Value, llvm::StringRef);
  std::optional<unsigned> sourceLoopID(Operation *loop);
  Operation *missingLoop = nullptr;
  unsigned bits(Value);
  std::optional<Axes> sourceAxes(Operation *, const Axes &);
  struct Summary {
    Axes axes;
    std::optional<unsigned> maskDepth;
    bool scalarBounds, deviceAddress;
    unsigned cost;
    E result;
  };
  llvm::DenseMap<Value, SmallVector<Summary, 0>> summaries;
  E evaluate(Value, const Axes &, std::optional<unsigned> maskDepth);
  E readInteger(Value, const Axes &);
  E readMask(Value, const Axes &, unsigned depth);
  E integer(Value v, const Axes &axes) {
    return evaluate(v, axes, std::nullopt);
  }
  std::optional<std::pair<Value, Value>> pointerRecurrence(BlockArgument);
  Pointer pointer(Value, const Axes &, bool normalizedBool = false,
                  unsigned depth = 0);
  // Positive cost proves this source subtree cannot carry a pointer root.
  // It charges occurrences, even when two operands are the same SSA value.
  struct ByteSummary {
    unsigned cost = 0, zeros = 0;
  };
  DenseMap<std::pair<Value, unsigned>, ByteSummary> byteSummaries;
  ByteSummary byteSummary(Value, unsigned depth);
  Pointer addressInteger(Value, const Axes *);
  E mask(Value v, const Axes &axes, unsigned depth = 0) {
    return evaluate(v, axes, depth);
  }

public:
  std::string reason;
  Operation *operation = nullptr;
  BatchAnalyzer(triton::FuncOp function, unsigned indexBits,
                BatchRewriteWorkspace &workspace)
      : function(function), workspace(workspace),
        storage(std::make_shared<BatchProjection>(function.getContext())),
        ir(*storage), indexBits(indexBits) {}
  BatchResult<std::shared_ptr<const BatchFacts>>
  collect(bool pointerRecurrences, Operation *fallbackLocation);
  LogicalResult analyzeVariation(int axis);
  BatchResult<bool> analyzeAggregation();
};
} // namespace mlir::triton::cfg
#endif
