// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_AFFINE_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_AFFINE_H
#include "TritonToGraph/BlockBatching/BatchGuard.h"
#include <map>
#include <tuple>
namespace mlir::triton::cfg {
inline constexpr StringLiteral kBatchLoopLeaves[] = {"coord", "pid", "arg",
                                                     "grid", "iv"};
inline constexpr StringLiteral kAddressLeaves[] = {
    "coord", "pid", "arg", "grid", "iv", "pid_div", "pid_rem"};
struct BatchCoefficient {
  int64_t constant = 0;
  // Argument number and original width in stable ABI order.
  std::map<std::pair<int64_t, unsigned>, int64_t> parameters;
  bool isZero() const { return !constant && parameters.empty(); }
  bool operator==(const BatchCoefficient &other) const {
    return constant == other.constant && parameters == other.parameters;
  }
  std::optional<BatchCoefficient> divide(int64_t divisor) const;
};
struct BatchAffineForm {
  using Key = std::tuple<StringRef, int64_t, int64_t>;
  using Coefficient = BatchCoefficient;
  Coefficient offset;
  std::map<Key, Coefficient> terms;
  const Coefficient &lookup(Key key) const {
    static const Coefficient zero;
    auto it = terms.find(key);
    return it == terms.end() ? zero : it->second;
  }
  bool symbolic() const {
    return !offset.parameters.empty() || llvm::any_of(terms, [](const auto &t) {
      return !t.second.parameters.empty();
    });
  }
  enum class Profile { Integer, Parameter };
  static std::optional<BatchAffineForm> fromExpr(ArrayAttr e, unsigned &budget,
                                                 ArrayRef<StringLiteral> leaves,
                                                 Profile profile);
};
} // namespace mlir::triton::cfg
#endif
