// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_FACTS_JSON_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_FACTS_JSON_H
#include "TritonToGraph/BlockBatching/BatchPlan.h"
#include "llvm/Support/JSON.h"
#include <type_traits>

namespace mlir::triton::cfg {
struct BatchRewriteReport;
struct BatchMatrixContract;

// A candidate supplies all accepted facts together. A diagnostic before plan
// selection can only describe the facts available at the point of refusal.
class BatchGuardWriter {
  friend class BatchRewrite;
  friend std::string batchEffectsText(const BatchFacts &);
  const BatchFacts &facts;
  const BatchEffects *effects;
  int axis;
  int64_t factor;
  const BatchPlan *candidate = nullptr;

  explicit BatchGuardWriter(const BatchPlan &plan)
      : facts(plan.facts()), effects(&plan.effects()), axis(plan.axis()),
        factor(plan.factor()), candidate(&plan) {}
  explicit BatchGuardWriter(const BatchFacts &facts,
                            const BatchEffects *effects = nullptr, int axis = 0,
                            int64_t factor = 0)
      : facts(facts), effects(effects), axis(axis), factor(factor) {}
  bool
  encodeGuard(BatchRewriteReport &report, const BatchMatrixContract &matrix,
              bool retain = true,
              std::optional<ArrayRef<BatchLayoutResult>> verified = {}) const;
};

namespace detail {
struct BatchFields {
  using Stream = llvm::json::OStream;
  struct Fragment;
  const BatchProjection *ir = nullptr;
  unsigned remaining = 1 << 20;
  void emit(Stream &s, Value v, unsigned depth = 0);
  void emit(Stream &s, const BatchLoopFact &loop);
  // Stream each pair immediately. Ranges here are MLIR operands or native
  // dimensions, never a collection of intermediate JSON values.
  void emit(Stream &s, const Fragment &f);
  template <typename T> void emit(Stream &s, const T &v) {
    if constexpr (std::is_integral_v<T> ||
                  std::is_same_v<T, std::optional<unsigned>>)
      s.value(v);
    else if constexpr (std::is_convertible_v<const T &, StringRef>)
      s.value(StringRef(v));
    else
      s.array([&] {
        for (const auto &item : v)
          emit(s, item);
      });
  }
  template <typename T, typename... Rest>
  void fields(Stream &s, StringRef name, const T &value, const Rest &...rest) {
    s.attributeBegin(name);
    emit(s, value);
    s.attributeEnd();
    if constexpr (sizeof...(rest) != 0)
      fields(s, rest...);
  }
  template <typename... T> void row(Stream &s, const T &...fieldsToWrite) {
    s.object([&] { fields(s, fieldsToWrite...); });
  }
};
} // namespace detail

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
