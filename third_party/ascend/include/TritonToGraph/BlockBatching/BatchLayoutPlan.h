// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_LAYOUT_PLAN_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_LAYOUT_PLAN_H
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include "TritonToGraph/BlockBatching/BatchFacts.h"
#include "TritonToGraph/BlockBatching/BatchLayoutFacts.h"
namespace mlir::triton::cfg {
struct BatchLogicalAxis;
Value batchViewInduction(const BatchLoopFact &loop,
                         const BatchLogicalAxis *axis);

// Prepare once per source. Axis selection only consumes immutable facts.
class BatchLayoutPlanner {
  struct LayoutProof;
  const BatchAffineForm *form(Value v, bool address = false);
  void conjuncts(Value mask, SmallVectorImpl<Value> &out);
  struct Input {
    const BatchFacts::Access &fact;
    Value offset, mask;
    unsigned first;
  };
  const BatchFacts &source;
  BatchProjection &ir;
  SmallVector<Input, 0> inputs;
  DenseMap<Value, SmallVector<Value>> clauses;
  // Per planner, keyed by the full projection, widths and range provenance.
  DenseMap<Value, std::optional<BatchAffineForm>> directions, addresses;

public:
  explicit BatchLayoutPlanner(const BatchFacts &facts);
  SmallVector<BatchAccessLayout, 0>
  plan(int axis, int64_t factor, bool emit = true,
       const BatchLogicalAxis *logical = nullptr);
};
} // namespace mlir::triton::cfg
#endif
