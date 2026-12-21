// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_FACTS_JSON_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_FACTS_JSON_H
#include "TritonToGraph/BlockBatching/BatchFacts.h"
#include "TritonToGraph/BlockBatching/BatchPlan.h"
#include "llvm/Support/JSON.h"

// Serialization is separate from the fact data structures.
//
// This JSON is the compile-time/runtime contract. Eligibility can depend on
// actual pointers and shapes that are unavailable during compilation, so the
// compiler passes those conditions to the runtime. backend/compiler.py decodes
// the JSON; RuntimeGuard in backend/block_batching_guard.py uses launch
// arguments to evaluate access intervals. Overlap involving a write reports
// WRITE_ALIAS and selects the unbatched baseline. Preserve this wire format.
//
// Only reporting code includes this header. The fact and legality layers use
// owned MLIR scalar projections without depending on JSON.
namespace mlir::triton::cfg {

struct BatchRewriteReport;
// Only the rewrite transaction can emit an executable contract, after
// verifying the finalized IR. Standalone analysis has no publication API.
class BatchGuardWriter {
  friend class BatchRewrite;
  // A missing outcome describes a decline. A verified schedule may have
  // an empty outcome, for instance when it groups loop iterations.
  static void
  encodeGuard(BatchRewriteReport &report, const BatchFacts &facts,
              const BatchEffects &effects, int axis, int64_t factor,
              const llvm::json::Object &extensions, const BatchPlan *plan,
              std::optional<ArrayRef<BatchLayoutResult>> verified = {});
};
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
