// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchRangeAnalysis.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cstdlib>
#include <numeric>

namespace mlir::triton::cfg {
namespace {
using Interval = std::pair<int64_t, int64_t>;

// A singleton coordinate is not a literal. Only constant folding may wrap
// truncations or reinterpret a negative input as unsigned.
enum class Query { Constant, Range };
struct Bounds {
  std::optional<Interval> interval;
  int64_t divisor = 1;
};

// Attribute walking visits shared subexpressions once. Compute divisibility
// together with folding, including when an exact value is unavailable.
Bounds evaluate(ArrayAttr root, Query query) {
  if (!root)
    return {};
  bool fold = query == Query::Constant;
  llvm::SmallDenseMap<ArrayAttr, Bounds, 8> facts;
  root.walk<WalkOrder::PostOrder>([&](ArrayAttr e) {
    auto &out = facts[e];
    StringRef name = guard::op(e);
    auto set = [&](__int128 lo, __int128 hi) {
      if (lo < INT64_MIN || hi > INT64_MAX)
        return;
      out.interval.emplace(lo, hi);
      if (fold)
        out.divisor = lo == INT64_MIN ? 1 : std::abs(int64_t(lo));
    };
    if (name == "const")
      return set(guard::number(e), guard::number(e));
    if (!fold && (name == "pid" || name == "grid"))
      return set(name == "grid", INT32_MAX);
    if (!fold && name == "coord" && guard::number(e, 2) > 0)
      return set(0, guard::number(e, 2) - 1);
    if (name == "extsi" || name == "extui" || name == "trunci") {
      auto input = facts.lookup(guard::input(e));
      if (name == "extsi") {
        out = input;
        return;
      }
      if (!input.interval)
        return;
      auto [lo, hi] = *input.interval;
      if (name == "extui" && lo < 0) {
        unsigned bits = guard::number(e, 3);
        if (!bits || bits >= 64)
          return;
        int64_t mask = llvm::maxUIntN(bits);
        return fold ? set(lo & mask, lo & mask) : set(0, mask);
      }
      unsigned bits = guard::number(e);
      if (name == "trunci" && bits < 64) {
        if (fold && bits)
          lo = hi = llvm::SignExtend64(lo, bits);
        if (!fold &&
            (!bits || !llvm::isIntN(bits, lo) || !llvm::isIntN(bits, hi)))
          return;
      }
      return set(lo, hi);
    }
    if (name != "addi" && name != "subi" && name != "muli" && name != "minsi" &&
        name != "maxsi")
      return;
    auto x = facts.lookup(guard::input(e)),
         y = facts.lookup(guard::input(e, 1));
    if (name != "muli")
      out.divisor = std::gcd(x.divisor, y.divisor);
    else if (llvm::MulOverflow(x.divisor, y.divisor, out.divisor))
      out.divisor = std::max(x.divisor, y.divisor);
    if (!x.interval || !y.interval)
      return;
    auto [a, b] = *x.interval;
    auto [c, d] = *y.interval;
    if (name == "addi")
      return set(__int128(a) + c, __int128(b) + d);
    if (name == "subi")
      return set(__int128(a) - d, __int128(b) - c);
    if (name == "muli") {
      auto [lo, hi] = std::minmax(
          {__int128(a) * c, __int128(a) * d, __int128(b) * c, __int128(b) * d});
      return set(lo, hi);
    }
    if (name == "minsi")
      return set(std::min(a, c), std::min(b, d));
    return set(std::max(a, c), std::max(b, d));
  });
  return facts.lookup(root);
}
} // namespace

std::optional<int64_t> guard::constant(ArrayAttr e) {
  auto result = evaluate(e, Query::Constant).interval;
  return result ? std::optional(result->first) : std::nullopt;
}

std::optional<Interval> guard::rangeOf(ArrayAttr e) {
  return evaluate(e, Query::Range).interval;
}

int64_t guard::largestKnownDivisor(ArrayAttr e) {
  return evaluate(e, Query::Constant).divisor;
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
