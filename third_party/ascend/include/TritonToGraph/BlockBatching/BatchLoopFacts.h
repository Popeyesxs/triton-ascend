// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_LOOP_FACTS_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_LOOP_FACTS_H
#include "TritonToGraph/BlockBatching/BatchGuard.h"

namespace mlir::triton::cfg {

// Innermost-first SCF loop bounds, frozen before the body is replaced.
struct BatchLoopFact {
  unsigned id = 0;
  unsigned bits = 0;
  ArrayAttr lower, upper, step;
  // Unknown iter_args conservatively prevent reassociation.
  bool carriesValues = true;
};

} // namespace mlir::triton::cfg
#endif
