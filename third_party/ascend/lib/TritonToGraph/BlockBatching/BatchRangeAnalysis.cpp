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

using K = BatchExpr;
using Interval = std::pair<int64_t, int64_t>;

// i32 is the widest a program id or a grid extent can be. Triton's launcher
// rejects anything larger, and the runtime guard checks it again per launch.
constexpr int64_t kGridMax = 2147483647;

// A singleton range need not be a constant (e.g. a size-one coordinate).
// Only constant folding may wrap a truncation or mask an exact negative value.
enum class Query { Constant, Range };

std::optional<Interval> evaluate(const BatchExprRef &e, Query query) {
  if (!e)
    return std::nullopt;
  const bool fold = query == Query::Constant;
  switch (e->kind) {
  case K::Constant:
    return Interval(e->value, e->value);
  case K::Program:
  case K::Grid:
    if (fold)
      return std::nullopt;
    // num_programs >= 1 proves a grid-scaled positive step.
    return Interval(e->kind == K::Grid ? 1 : 0, kGridMax);
  case K::Coordinate:
    if (fold || e->extent <= 0)
      return std::nullopt;
    return Interval(0, e->extent - 1);
  case K::ExtSI:
    return evaluate(e->lhs, query);
  case K::ExtUI: {
    auto sub = evaluate(e->lhs, query);
    if (!sub || sub->first >= 0)
      return sub;
    const unsigned bits = static_cast<unsigned>(e->extent);
    if (!bits || bits >= 64)
      return std::nullopt;
    const int64_t mask = llvm::maxUIntN(bits);
    if (!fold)
      return Interval(0, mask);
    const int64_t value = sub->first & mask;
    return Interval(value, value);
  }
  case K::Trunc: {
    auto sub = evaluate(e->lhs, query);
    if (!sub || e->bits >= 64)
      return sub;
    if (fold) {
      if (!e->bits)
        return sub;
      const int64_t value = llvm::SignExtend64(sub->first, e->bits);
      return Interval(value, value);
    }
    if (!e->bits || !llvm::isIntN(e->bits, sub->first) ||
        !llvm::isIntN(e->bits, sub->second))
      return std::nullopt;
    return sub;
  }
  case K::Add:
  case K::Sub:
  case K::Mul:
  case K::MinSI:
  case K::MaxSI: {
    auto lhs = evaluate(e->lhs, query);
    if (!lhs)
      return std::nullopt;
    auto rhs = e->lhs == e->rhs ? lhs : evaluate(e->rhs, query);
    if (!rhs)
      return std::nullopt;
    const auto [a, b] = *lhs;
    const auto [c, d] = *rhs;
    int64_t lo, hi;
    switch (e->kind) {
    case K::Add:
      if (llvm::AddOverflow(a, c, lo) || llvm::AddOverflow(b, d, hi))
        return std::nullopt;
      return Interval(lo, hi);
    case K::Sub:
      if (llvm::SubOverflow(a, d, lo) || llvm::SubOverflow(b, c, hi))
        return std::nullopt;
      return Interval(lo, hi);
    case K::Mul: {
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
    case K::MinSI:
      return Interval(std::min(a, c), std::min(b, d));
    default:
      return Interval(std::max(a, c), std::max(b, d));
    }
  }
  default:
    return std::nullopt;
  }
}

} // namespace

std::optional<int64_t> BatchExpr::constant(const BatchExprRef &e) {
  auto result = evaluate(e, Query::Constant);
  return result ? std::optional(result->first) : std::nullopt;
}

std::optional<Interval> BatchExpr::rangeOf(const BatchExprRef &e) {
  return evaluate(e, Query::Range);
}

int64_t BatchExpr::largestKnownDivisor(const BatchExprRef &e) {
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
  switch (e->kind) {
  case K::Mul: {
    const int64_t lhs = largestKnownDivisor(e->lhs);
    const int64_t rhs = e->lhs == e->rhs ? lhs : largestKnownDivisor(e->rhs);
    int64_t product;
    // Overflow means we cannot name the product; fall back to the larger
    // factor, which still divides.
    return llvm::MulOverflow(lhs, rhs, product) ? std::max(lhs, rhs) : product;
  }
  case K::Add:
  case K::Sub:
  // min and max of two multiples of d are multiples of d. Needed because a
  // blocked loop's upper bound is written min((p + 1) * R, N).
  case K::MinSI:
  case K::MaxSI: {
    int64_t lhs = largestKnownDivisor(e->lhs);
    return e->lhs == e->rhs ? lhs : std::gcd(lhs, largestKnownDivisor(e->rhs));
  }
  case K::ExtSI:
    return largestKnownDivisor(e->lhs);
  default:
    return 1;
  }
}

bool BatchExpr::isLaneUniform(const BatchExprRef &e, unsigned mergeAxis) {
  // The shared loop IV is scalar. Local coordinates, predicate literals
  // and decomposed program IDs cannot establish a scalar loop bound.
  constexpr auto excluded =
      mask<Coordinate, Unknown, ProgramQuotient, ProgramRemainder, True, False>;
  return e && !(e->kinds & excluded) &&
         e->allOf(bit(Program), [mergeAxis](int64_t axis) {
           return static_cast<unsigned>(axis) != mergeAxis;
         });
}

std::optional<int64_t> batchLoopConstantStep(const BatchLoopFact &loop) {
  return BatchExpr::constant(loop.step);
}

bool batchLoopHasProvenPositiveStep(const BatchLoopFact &loop) {
  auto stepRange = BatchExpr::rangeOf(loop.step);
  return stepRange && stepRange->first > 0;
}

bool batchLoopBoundsAreLaneUniform(const BatchLoopFact &loop,
                                   unsigned mergeAxis) {
  return BatchExpr::isLaneUniform(loop.lower, mergeAxis) &&
         BatchExpr::isLaneUniform(loop.upper, mergeAxis) &&
         BatchExpr::isLaneUniform(loop.step, mergeAxis);
}

BatchLoopConstants BatchLoopConstants::get(const BatchLoopFact &loop) {
  return {loop.bits, K::constant(loop.lower), K::constant(loop.upper),
          K::constant(loop.step)};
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
  const int64_t spanDivisor =
      std::gcd(BatchExpr::largestKnownDivisor(loop.lower),
               BatchExpr::largestKnownDivisor(loop.upper));
  if (spanDivisor <= 0 || spanDivisor % *step != 0)
    return 1;
  return std::max<int64_t>(1, spanDivisor / *step);
}

} // namespace mlir::triton::cfg
