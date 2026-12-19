// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_AFFINE_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_AFFINE_H
#include "TritonToGraph/Analysis/AffineCoefficient.h"
#include "TritonToGraph/BlockBatching/BatchGuard.h"
#include <cstdint>
#include <optional>
#include <tuple>
namespace mlir::triton::cfg {
inline constexpr StringLiteral kBatchLoopLeaves[] = {"coord", "pid", "arg",
                                                     "grid", "iv"};
inline constexpr StringLiteral kAddressLeaves[] = {
    "coord", "pid", "arg", "grid", "iv", "pid_div", "pid_rem"};
// Parameters retain their bit width. Coordinate keys retain the quotient or
// remainder divisor.
struct BatchAffineForm
    : graph::AffineForm<std::tuple<StringRef, int64_t, int64_t>,
                        graph::AffineCoefficient<
                            std::tuple<StringRef, int64_t, unsigned>, 32>> {
  enum class Profile { Integer, Parameter };
  static std::optional<BatchAffineForm> fromExpr(ArrayAttr e, unsigned &budget,
                                                 ArrayRef<StringLiteral> leaves,
                                                 Profile profile, int axis);
};

} // namespace mlir::triton::cfg
#endif
