// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_LOOP_LEGALITY_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_LOOP_LEGALITY_H
#include "TritonToGraph/BlockBatching/BatchLoopSchedule.h"

namespace mlir::triton::cfg {

// Layer 2 contract, same as BatchLoopSchedule.h: a pure predicate over facts.
// Gate 0 walks the source in BatchLoopForm.h. This layer only queries
// owned scalar SSA and returns a decision. A null programLoop means no
// program-axis loop, which is a valid form rather than a failure.
BatchResult<std::optional<BatchLogicalAxis>>
isSafeToBatchLoop(const BatchLoopFact *programLoop, int gridAxis);

} // namespace mlir::triton::cfg
#endif
