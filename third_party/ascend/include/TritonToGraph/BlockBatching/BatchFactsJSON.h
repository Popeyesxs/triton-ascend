// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_FACTS_JSON_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_FACTS_JSON_H
#include "TritonToGraph/BlockBatching/BatchFacts.h"
#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "llvm/Support/JSON.h"

namespace mlir::triton::cfg {
std::string batchEffectsText(const BatchFacts &facts);
std::string batchLoopText(const BatchLoopFact &loop);

// Compatibility for standalone clients requesting a JSON result. The compiler
// writes directly to the wire and never calls these adapters.
inline llvm::json::Value batchEffectsJSON(const BatchFacts &facts) {
  return llvm::cantFail(llvm::json::parse(batchEffectsText(facts)));
}

// These five keys and their shapes predate the in-memory type refactoring;
// changing the data types must not change the wire format.
// BatchLoopFact::carriesValues is intentionally omitted: it is a compile-time
// legality fact. Runtime guards consume the loop's lower/upper/step bounds.
inline llvm::json::Value batchLoopJSON(const BatchLoopFact &loop) {
  return llvm::cantFail(llvm::json::parse(batchLoopText(loop)));
}

} // namespace mlir::triton::cfg
#endif
