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
    auto rhs = evaluate(e->rhs, query);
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
    const int64_t rhs = largestKnownDivisor(e->rhs);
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
  case K::MaxSI:
    return std::gcd(largestKnownDivisor(e->lhs), largestKnownDivisor(e->rhs));
  case K::ExtSI:
    return largestKnownDivisor(e->lhs);
  default:
    return 1;
  }
}

bool BatchExpr::isLaneUniform(const BatchExprRef &e, unsigned mergeAxis) {
  if (!e)
    return false;
  switch (e->kind) {
  case K::Program:
    // Spec 2.0: lanes differ only in their coordinate along the merged axis.
    return static_cast<unsigned>(e->value) != mergeAxis;
  case K::Constant:
  case K::Argument:
  case K::Grid:
    return true;
  case K::Induction:
    // After unroll-and-jam the F lanes share one loop, so the induction
    // variable holds a single value.
    return true;
  case K::Coordinate:
  case K::Unknown:
    // A coordinate is an in-block element index, not a scalar; asking whether
    // it is "the same in every lane" is the wrong question, and it has no
    // business appearing in a scalar loop bound. Answering no rejects, which
    // is the safe direction.
    return false;
  default:
    break;
  }
  return isLaneUniform(e->lhs, mergeAxis) &&
         (!e->rhs || isLaneUniform(e->rhs, mergeAxis));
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

// Compute in a widened domain even for callers with two signed i64 endpoints.
static std::optional<int64_t> tripCount(int64_t lower, int64_t upper,
                                        int64_t step) {
  if (upper <= lower)
    return 0;
  const llvm::APInt lo(128, lower, true), hi(128, upper, true);
  const llvm::APInt stride(128, step, true);
  const llvm::APInt trips = (hi - lo + stride - 1).udiv(stride);
  if (!trips.isSignedIntN(64))
    return std::nullopt;
  return trips.getSExtValue();
}

std::optional<int64_t> batchLoopConstantTripCount(const BatchLoopFact &loop) {
  auto step = batchLoopConstantStep(loop);
  if (!step || *step <= 0)
    return std::nullopt;
  auto lower = BatchExpr::constant(loop.lower);
  auto upper = BatchExpr::constant(loop.upper);
  return lower && upper ? tripCount(*lower, *upper, *step) : std::nullopt;
}

BatchLoopArithmetic batchLoopIterationArithmetic(const BatchLoopFact &loop,
                                                 int64_t factor) {
  using Result = BatchLoopArithmetic;
  if (factor <= 0 || !loop.bits || loop.bits > 64)
    return Result::Unsafe;
  auto wide = [](int64_t value) { return llvm::APInt(128, value, true); };
  auto fits = [&](const llvm::APInt &value) {
    return value.isSignedIntN(loop.bits);
  };
  auto lower = BatchExpr::constant(loop.lower);
  auto upper = BatchExpr::constant(loop.upper);
  auto step = BatchExpr::constant(loop.step);
  if (!fits(wide(factor)) || (lower && !fits(wide(*lower))) ||
      (upper && !fits(wide(*upper))) ||
      (step &&
       (*step <= 0 || !fits(wide(*step)) || !fits(wide(*step) * wide(factor)))))
    return Result::Unsafe;

  // These checks also apply when another bound is dynamic. The guard cannot
  // repair a statically overflowing step, difference or endpoint.
  if (lower && upper && *upper > *lower && !fits(wide(*upper) - wide(*lower)))
    return Result::Unsafe;
  if (upper && step && !fits(wide(*upper) + wide(*step) * wide(factor)))
    return Result::Unsafe;
  if (!lower || !upper || !step)
    return Result::NeedsRuntimeGuard;

  auto trips = tripCount(*lower, *upper, *step);
  if (!trips)
    return Result::Unsafe;
  if (*trips == 0)
    return Result::StaticSafe;
  const llvm::APInt stride = wide(*step);
  const llvm::APInt span = wide(*upper) - wide(*lower);
  // SCF may use a dynamic ceil-div if constants are not materialized as
  // ConstantOps. Its static path also forms groupedTrips * step in int64_t
  // before adding lower. Check the intermediates, not only the final bound.
  const llvm::APInt groupedTrips = wide(*trips - *trips % factor);
  const llvm::APInt offset = groupedTrips * stride;
  if (!fits(span + stride - 1) || !fits(offset) || !fits(wide(*lower) + offset))
    return Result::Unsafe;
  return Result::StaticSafe;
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
