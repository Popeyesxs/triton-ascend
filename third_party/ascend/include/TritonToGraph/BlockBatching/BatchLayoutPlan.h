// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_LAYOUT_PLAN_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_LAYOUT_PLAN_H
#include "TritonToGraph/BlockBatching/BatchFacts.h"
#include "TritonToGraph/BlockBatching/BatchLayoutFacts.h"
namespace mlir::triton::cfg {
SmallVector<BatchLayoutResult, 0>
initialBatchLayoutResults(llvm::ArrayRef<BatchLayoutPlan> plans);
std::string
serializeBatchLayoutResults(llvm::ArrayRef<BatchLayoutPlan> plans,
                            llvm::ArrayRef<BatchLayoutResult> results);

// Prepare once per source. Axis selection only consumes immutable facts.
class BatchLayoutPlanner {
  struct Input {
    const BatchFacts::Access &fact;
    BatchExprRef offset, mask;
    SmallVector<BatchExprRef> predicates;
  };
  SmallVector<Input, 0> inputs;

public:
  explicit BatchLayoutPlanner(const BatchFacts &facts);
  SmallVector<BatchLayoutPlan, 0> plan(int axis, int64_t factor) const;
};
std::string serializeBatchLayouts(llvm::ArrayRef<BatchLayoutPlan> plans);
} // namespace mlir::triton::cfg
#endif
