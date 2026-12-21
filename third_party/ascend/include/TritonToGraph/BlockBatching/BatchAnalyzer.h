// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_BATCHANALYZER_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_BATCHANALYZER_H
#include "TritonToGraph/BlockBatching/BatchResult.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include <memory>
namespace mlir::triton::cfg {
class BatchFacts;
class BatchRewriteWorkspace;
unsigned getBatchIndexBitWidth(ModuleOp module);
BatchResult<std::shared_ptr<const BatchFacts>>
collectBatchFacts(triton::FuncOp function, unsigned indexBits,
                  BatchRewriteWorkspace &workspace, bool pointerRecurrences,
                  Operation *fallbackLocation);
} // namespace mlir::triton::cfg
#endif
