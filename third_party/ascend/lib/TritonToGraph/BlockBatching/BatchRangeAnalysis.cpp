// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchRangeAnalysis.h"

#include "llvm/ADT/APInt.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <numeric>

namespace mlir::triton::cfg {
namespace {
using Interval = std::pair<int64_t, int64_t>;

// i32 is the widest a program id or a grid extent can be. Triton's launcher
// rejects anything larger, and the runtime guard checks it again per launch.
constexpr int64_t kGridMax = 2147483647;

// A singleton range need not be a constant (e.g. a size-one coordinate).
// Only constant folding may wrap a truncation or mask an exact negative value.
enum class Query { Constant, Range };

std::optional<Interval> evaluate(ArrayAttr e, Query query) {
  if (!e)
    return std::nullopt;
  const bool fold = query == Query::Constant;
  StringRef name = guard::op(e);
  if (name == "const")
    return Interval(guard::number(e), guard::number(e));
  if (name == "pid" || name == "grid") {
    if (fold)
      return std::nullopt;
    return Interval(name == "grid" ? 1 : 0, kGridMax);
  }
  if (name == "coord") {
    if (fold || guard::number(e, 2) <= 0)
      return std::nullopt;
    return Interval(0, guard::number(e, 2) - 1);
  }
  if (name == "extsi")
    return evaluate(guard::input(e), query);
  if (name == "extui") {
    auto sub = evaluate(guard::input(e), query);
    if (!sub || sub->first >= 0)
      return sub;
    const unsigned bits = static_cast<unsigned>(guard::number(e, 3));
    if (!bits || bits >= 64)
      return std::nullopt;
    const int64_t mask = llvm::maxUIntN(bits);
    if (!fold)
      return Interval(0, mask);
    const int64_t value = sub->first & mask;
    return Interval(value, value);
  }
  if (name == "trunci") {
    unsigned width = guard::number(e);
    auto sub = evaluate(guard::input(e), query);
    if (!sub || width >= 64)
      return sub;
    if (fold) {
      if (!width)
        return sub;
      const int64_t value = llvm::SignExtend64(sub->first, width);
      return Interval(value, value);
    }
    if (!width || !llvm::isIntN(width, sub->first) ||
        !llvm::isIntN(width, sub->second))
      return std::nullopt;
    return sub;
  }
  if (name == "addi" || name == "subi" || name == "muli" || name == "minsi" ||
      name == "maxsi") {
    auto lhs = evaluate(guard::input(e), query);
    if (!lhs)
      return std::nullopt;
    auto rhs = guard::input(e) == guard::input(e, 1)
                   ? lhs
                   : evaluate(guard::input(e, 1), query);
    if (!rhs)
      return std::nullopt;
    const auto [a, b] = *lhs;
    const auto [c, d] = *rhs;
    int64_t lo, hi;
    if (name == "addi") {
      if (llvm::AddOverflow(a, c, lo) || llvm::AddOverflow(b, d, hi))
        return std::nullopt;
      return Interval(lo, hi);
    }
    if (name == "subi") {
      if (llvm::SubOverflow(a, d, lo) || llvm::SubOverflow(b, c, hi))
        return std::nullopt;
      return Interval(lo, hi);
    }
    if (name == "muli") {
      // A negative factor swaps the ends, so all four corners matter.
      int64_t ac, ad, bc, bd;
      if (llvm::MulOverflow(a, c, ac))
        return std::nullopt;
      if (fold)
        return Interval(ac, ac);
      if (llvm::MulOverflow(a, d, ad) || llvm::MulOverflow(b, c, bc) ||
          llvm::MulOverflow(b, d, bd))
        return std::nullopt;
      return std::minmax({ac, ad, bc, bd});
    }
    if (name == "minsi")
      return Interval(std::min(a, c), std::min(b, d));
    return Interval(std::max(a, c), std::max(b, d));
  }
  return std::nullopt;
}

} // namespace

std::optional<int64_t> guard::constant(ArrayAttr e) {
  auto result = evaluate(e, Query::Constant);
  return result ? std::optional(result->first) : std::nullopt;
}

std::optional<Interval> guard::rangeOf(ArrayAttr e) {
  return evaluate(e, Query::Range);
}

int64_t guard::largestKnownDivisor(ArrayAttr e) {
  if (!e)
    return 1;
  // Mirrors MLIR's AffineExpr::getLargestKnownDivisor: a constant contributes
  // its absolute value, so 0 contributes 0 -- the sentinel for "divisible by
  // everything", which is exactly what std::gcd(0, n) == n needs.
  if (auto value = constant(e)) {
    // |INT64_MIN| is not representable, and std::abs on it is undefined. A
    // negative divisor leaking out would make every trip-count quotient
    // negative, so refuse to name it instead.
    if (*value == std::numeric_limits<int64_t>::min())
      return 1;
    return std::abs(*value);
  }
  StringRef name = op(e);
  if (name == "muli") {
    const int64_t lhs = largestKnownDivisor(guard::input(e));
    const int64_t rhs = guard::input(e) == guard::input(e, 1)
                            ? lhs
                            : largestKnownDivisor(guard::input(e, 1));
    int64_t product;
    // Overflow means we cannot name the product; fall back to the larger
    // factor, which still divides.
    return llvm::MulOverflow(lhs, rhs, product) ? std::max(lhs, rhs) : product;
  }
  // min and max of multiples preserve the common divisor.
  if (name == "addi" || name == "subi" || name == "minsi" || name == "maxsi") {
    int64_t lhs = largestKnownDivisor(guard::input(e));
    return guard::input(e) == guard::input(e, 1)
               ? lhs
               : std::gcd(lhs, largestKnownDivisor(guard::input(e, 1)));
  }
  return name == "extsi" ? largestKnownDivisor(input(e)) : 1;
}

bool guard::isLaneUniform(ArrayAttr e, unsigned mergeAxis) {
  return e && all(e, [&](ArrayAttr item) {
           StringRef name = op(item);
           return name != "coord" && name != "unknown" && name != "pid_div" &&
                  name != "pid_rem" && name != "true" && name != "false" &&
                  (name != "pid" || number(item) != mergeAxis);
         });
}

std::optional<int64_t> batchLoopConstantStep(const BatchLoopFact &loop) {
  return guard::constant(loop.step);
}

bool batchLoopHasProvenPositiveStep(const BatchLoopFact &loop) {
  auto stepRange = guard::rangeOf(loop.step);
  return stepRange && stepRange->first > 0;
}

bool batchLoopBoundsAreLaneUniform(const BatchLoopFact &loop,
                                   unsigned mergeAxis) {
  return guard::isLaneUniform(loop.lower, mergeAxis) &&
         guard::isLaneUniform(loop.upper, mergeAxis) &&
         guard::isLaneUniform(loop.step, mergeAxis);
}

BatchLoopConstants BatchLoopConstants::get(const BatchLoopFact &loop) {
  return {loop.bits, guard::constant(loop.lower), guard::constant(loop.upper),
          guard::constant(loop.step)};
}

std::optional<int64_t> BatchLoopConstants::tripCount() const {
  if (!lower || !upper || !step || *step <= 0)
    return std::nullopt;
  if (*upper <= *lower)
    return 0;
  // The difference of two signed i64 endpoints may need 65 bits.
  const llvm::APInt lo(128, *lower, true), hi(128, *upper, true);
  const llvm::APInt stride(128, *step, true);
  return (hi - lo + stride - 1).udiv(stride).trySExtValue();
}

std::optional<int64_t> batchLoopConstantTripCount(const BatchLoopFact &loop) {
  return BatchLoopConstants::get(loop).tripCount();
}

BatchLoopArithmetic batchLoopIterationArithmetic(const BatchLoopFact &loop,
                                                 int64_t factor) {
  return BatchLoopConstants::get(loop).checkGrouping(factor).first;
}

std::pair<BatchLoopArithmetic, std::optional<int64_t>>
BatchLoopConstants::checkGrouping(int64_t factor) const {
  using Result = BatchLoopArithmetic;
  if (factor <= 0 || !bits || bits > 64)
    return {Result::Unsafe, {}};
  auto wide = [](int64_t v) { return llvm::APInt(128, v, true); };
  auto fits = [&](const llvm::APInt &v) { return v.isSignedIntN(bits); };

  // Even with dynamic bounds, a guard cannot repair a known overflow.
  if (!fits(wide(factor)) || (lower && !fits(wide(*lower))) ||
      (upper && !fits(wide(*upper))) ||
      (lower && upper && *upper > *lower && !fits(wide(*upper) - wide(*lower))))
    return {Result::Unsafe, {}};
  if (!step)
    return {Result::NeedsRuntimeGuard, {}};
  const auto stride = wide(*step), group = stride * wide(factor);
  if (*step <= 0 || !fits(stride) || !fits(group) ||
      (upper && !fits(wide(*upper) + group)))
    return {Result::Unsafe, {}};
  if (!lower || !upper)
    return {Result::NeedsRuntimeGuard, {}};

  auto trips = tripCount();
  if (!trips)
    return {Result::Unsafe, {}};
  // SCF forms the ceil-div numerator and grouped offset before adding lower.
  if (*trips) {
    const auto offset = wide(*trips - *trips % factor) * stride;
    if (!fits(wide(*upper) - wide(*lower) + stride - 1) || !fits(offset) ||
        !fits(wide(*lower) + offset))
      return {Result::Unsafe, {}};
  }
  return {Result::StaticSafe, trips};
}

int64_t batchLoopTripCountDivisor(const BatchLoopFact &loop) {
  auto step = batchLoopConstantStep(loop);
  if (!step || *step <= 0)
    return 1;
  // trip = ceildiv(upper - lower, step). When step divides a factor common to
  // both ends, every trip count is a multiple of that factor over step.
  const int64_t spanDivisor = std::gcd(guard::largestKnownDivisor(loop.lower),
                                       guard::largestKnownDivisor(loop.upper));
  if (spanDivisor <= 0 || spanDivisor % *step != 0)
    return 1;
  return std::max<int64_t>(1, spanDivisor / *step);
}

} // namespace mlir::triton::cfg
