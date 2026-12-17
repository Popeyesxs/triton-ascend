// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_ANALYSIS_AFFINE_COEFFICIENT_H
#define TRITON_TO_GRAPH_ANALYSIS_AFFINE_COEFFICIENT_H

#include "llvm/Support/MathExtras.h"
#include <cstdint>
#include <map>
#include <optional>

namespace mlir::triton::graph {
/// A constant plus a bounded linear combination of opaque symbols.
template <typename Symbol, unsigned MaxParameters> struct AffineCoefficient {
  using Atom = Symbol;
  int64_t constant = 0;
  std::map<Atom, int64_t> parameters;
  bool isZero() const { return constant == 0 && parameters.empty(); }
  bool operator==(const AffineCoefficient &other) const {
    return constant == other.constant && parameters == other.parameters;
  }
  /// Discard the accumulator on failure, as some terms may have changed.
  bool addScaled(const AffineCoefficient &other, int64_t scale) {
    if (this == &other)
      return addScaled(AffineCoefficient(other), scale);
    int64_t value;
    if (llvm::MulOverflow(other.constant, scale, value) ||
        llvm::AddOverflow(constant, value, constant))
      return false;
    for (const auto &[atom, coefficient] : other.parameters) {
      if (llvm::MulOverflow(coefficient, scale, value) ||
          llvm::AddOverflow(parameters[atom], value, parameters[atom]))
        return false;
      if (!parameters[atom])
        parameters.erase(atom);
    }
    return parameters.size() <= MaxParameters;
  }
  std::optional<AffineCoefficient>
  multiply(const AffineCoefficient &other) const {
    if (!parameters.empty() && !other.parameters.empty())
      return std::nullopt;
    AffineCoefficient result;
    bool ok = parameters.empty() ? result.addScaled(other, constant)
                                 : result.addScaled(*this, other.constant);
    return ok ? std::optional<AffineCoefficient>(result) : std::nullopt;
  }
  std::optional<AffineCoefficient> divide(int64_t divisor) const {
    if (divisor <= 0 || constant % divisor)
      return std::nullopt;
    AffineCoefficient result{constant / divisor, {}};
    for (const auto &[atom, coefficient] : parameters) {
      if (coefficient % divisor)
        return std::nullopt;
      result.parameters[atom] = coefficient / divisor;
    }
    return result;
  }
};
} // namespace mlir::triton::graph
#endif
