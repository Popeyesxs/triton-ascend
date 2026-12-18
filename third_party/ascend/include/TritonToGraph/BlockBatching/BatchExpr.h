// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_EXPR_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_EXPR_H
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
namespace mlir::triton::cfg {
// Owned, immutable coordinate expressions. Coordinate IDs denote projections
// in this access, not make_range SSA identity. No erased SSA value is retained.
//
// Deliberately free of any serialization: the JSON form is the compile-time to
// run-time contract (see BatchFactsJSON.h), not a property of the data type.
// Keeping it out means the judgment layer can depend on BatchExpr without
// pulling in llvm/Support/JSON.h.
struct BatchExpr;
using BatchExprRef = std::shared_ptr<const BatchExpr>;
struct BatchExpr {
  enum Kind : unsigned {
    Constant,
    Argument,
    Program,
    ProgramQuotient,
    ProgramRemainder,
    Grid,
    Coordinate,
    Induction,
    Add,
    Sub,
    Mul,
    ExtSI,
    ExtUI,
    Trunc,
    True,
    False,
    Unknown,
    And,
    SLT,
    ULT,
    EQ,
    MinSI,
    MaxSI
  };
  Kind kind;
  unsigned bits = 0;
  int64_t value = 0, extent = 0;
  BatchExprRef lhs, rhs;
  bool rangeOrigin = false;

  // Immutable DAG: summarize each node once, independently of access policy.
  static constexpr uint32_t bit(Kind kind) {
    return uint32_t{1} << (kind <= MaxSI ? kind : Unknown);
  }
  template <Kind... Ks> static constexpr uint32_t mask = (bit(Ks) | ...);
  uint32_t collectKinds() const;
  const uint32_t kinds = collectKinds();
  template <typename Fn> bool allOf(uint32_t selected, const Fn &test) const {
    if (!(kinds & selected))
      return true;
    return (!(bit(kind) & selected) || test(value)) &&
           (!lhs || lhs->allOf(selected, test)) &&
           (!rhs || rhs == lhs || rhs->allOf(selected, test));
  }
  bool usesProgramAxis(int axis) const {
    return !allOf(mask<Program, ProgramQuotient, ProgramRemainder>,
                  [axis](int64_t id) { return id != axis; });
  }

  // An empty expression or an unproved bound has no constant or interval.
  static bool isLiteral(const BatchExprRef &e, int64_t n) {
    return e && e->kind == Constant && e->value == n;
  }
  static bool contains(const BatchExprRef &e, Kind kind, int64_t id = -1);
  static std::optional<int64_t> constant(const BatchExprRef &);
  static std::optional<std::pair<int64_t, int64_t>>
  rangeOf(const BatchExprRef &);
  static int64_t largestKnownDivisor(const BatchExprRef &);
  static bool isLaneUniform(const BatchExprRef &, unsigned mergeAxis);
  static BatchExprRef range(BatchExprRef start, BatchExprRef projection);
  static BatchExprRef leaf(Kind kind, int64_t value = 0, unsigned bits = 0,
                           int64_t extent = 0);
  static BatchExprRef node(Kind kind, unsigned bits, BatchExprRef lhs,
                           BatchExprRef rhs = {}, unsigned sourceBits = 0);
};
} // namespace mlir::triton::cfg
#endif
