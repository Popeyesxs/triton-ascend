// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_LOOP_FACTS_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_LOOP_FACTS_H
#include "TritonToGraph/BlockBatching/BatchProjection.h"

namespace mlir::triton::cfg {

// Innermost-first SCF loop bounds, frozen before the body is replaced.
struct BatchLoopFact {
  unsigned id = 0;
  unsigned bits = 0;
  Value lower, upper, step;
  // Unknown iter_args conservatively prevent reassociation.
  bool carriesValues = true;
  std::shared_ptr<BatchProjection> projection;
};

} // namespace mlir::triton::cfg
#endif
