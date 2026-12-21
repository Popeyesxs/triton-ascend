// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_AFFINE_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_AFFINE_H
#include "TritonToGraph/BlockBatching/BatchProjection.h"
#include <tuple>
namespace mlir::triton::cfg {
inline constexpr BatchInput::Kind kBatchLoopLeaves[] = {
    BatchInput::Coordinate, BatchInput::Program, BatchInput::Argument,
    BatchInput::Grid, BatchInput::Induction};
inline constexpr BatchInput::Kind kAddressLeaves[] = {
    BatchInput::Coordinate, BatchInput::Program,   BatchInput::Argument,
    BatchInput::Grid,       BatchInput::Induction, BatchInput::Quotient,
    BatchInput::Remainder};

struct BatchCoefficient {
  int64_t constant = 0;
  // Columns are shared by every row. An all-zero symbol row is empty.
  SmallVector<int64_t, 0> parameters;
  bool is(int64_t n) const { return constant == n && parameters.empty(); }
  bool operator==(const BatchCoefficient &other) const {
    return constant == other.constant && parameters == other.parameters;
  }
  std::optional<BatchCoefficient> divide(int64_t divisor) const;
};
struct BatchAffineForm {
  using Key = std::tuple<BatchInput::Kind, int64_t, int64_t>;
  using Coefficient = BatchCoefficient;
  SmallVector<std::pair<unsigned, Value>, 0> columns;
  Value emit(BatchProjection &ir, const Coefficient &row) const;
  Coefficient offset;
  struct Dimension {
    Key key;
    Value input;
    Coefficient coefficient;
  };
  SmallVector<Dimension, 1> terms;
  const Coefficient &lookup(Key key) const {
    static const Coefficient zero;
    auto it = llvm::lower_bound(terms, key, [](const auto &term, Key wanted) {
      return term.key < wanted;
    });
    return it != terms.end() && it->key == key ? it->coefficient : zero;
  }
  bool symbolic() const {
    return !offset.parameters.empty() || llvm::any_of(terms, [](const auto &t) {
      return !t.coefficient.parameters.empty();
    });
  }
  enum class Profile { Integer, Parameter, Coordinates };
  static std::optional<BatchAffineForm>
  project(const BatchProjection &ir, Value e, unsigned &budget,
          ArrayRef<BatchInput::Kind> leaves, Profile profile, unsigned rank = 0,
          const DenseMap<Value, int64_t> *origins = nullptr);
};
} // namespace mlir::triton::cfg
#endif
