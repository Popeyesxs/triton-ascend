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

// Visit each projected SSA value once. Compute divisibility
// together with folding, including when an exact value is unavailable.
Bounds evaluate(const BatchProjection &ir, Value root, Query query) {
  if (!root)
    return {};
  bool fold = query == Query::Constant;
  llvm::SmallDenseMap<Value, Bounds, 8> facts;
  auto visit = [&](auto &self, Value e) -> void {
    if (facts.contains(e))
      return;
    if (auto *op = e.getDefiningOp())
      for (auto v : op->getOperands())
        self(self, sourceOperand(v));
    auto &out = facts[e];
    StringRef name = guard::op(ir, e);
    auto set = [&](__int128 lo, __int128 hi) {
      if (lo < INT64_MIN || hi > INT64_MAX)
        return;
      out.interval.emplace(lo, hi);
      if (fold)
        out.divisor = lo == INT64_MIN ? 1 : std::abs(int64_t(lo));
    };
    if (name == "const")
      return set(*literal(e), *literal(e));
    if (!fold && (name == "pid" || name == "grid"))
      return set(name == "grid", INT32_MAX);
    if (!fold && name == "coord" && ir.binding(e).extent > 0)
      return set(0, ir.binding(e).extent - 1);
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
        unsigned bits = scalarBits(guard::input(e));
        if (!bits || bits >= 64)
          return;
        int64_t mask = llvm::maxUIntN(bits);
        return fold ? set(lo & mask, lo & mask) : set(0, mask);
      }
      unsigned bits = scalarBits(e);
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
  };
  visit(visit, root);
  return facts.lookup(root);
}
} // namespace

std::optional<int64_t> guard::constant(const BatchProjection &ir, Value e) {
  auto result = evaluate(ir, e, Query::Constant).interval;
  return result ? std::optional(result->first) : std::nullopt;
}

std::optional<Interval> guard::rangeOf(const BatchProjection &ir, Value e) {
  return evaluate(ir, e, Query::Range).interval;
}

int64_t guard::largestKnownDivisor(const BatchProjection &ir, Value e) {
  return evaluate(ir, e, Query::Constant).divisor;
}

bool guard::isLaneUniform(const BatchProjection &ir, Value e, unsigned axis) {
  auto u = ir.uses(e);
  return e && !e.getType().isInteger(1) && !u.coordinates && !u.unknown &&
         !u.splits && !u.usesProgram(axis);
}

std::optional<int64_t> batchLoopConstantStep(const BatchLoopFact &loop) {
  return guard::constant(*loop.projection, loop.step);
}

bool batchLoopHasProvenPositiveStep(const BatchLoopFact &loop) {
  auto stepRange = guard::rangeOf(*loop.projection, loop.step);
  return stepRange && stepRange->first > 0;
}

bool batchLoopBoundsAreLaneUniform(const BatchLoopFact &loop,
                                   unsigned mergeAxis) {
  return guard::isLaneUniform(*loop.projection, loop.lower, mergeAxis) &&
         guard::isLaneUniform(*loop.projection, loop.upper, mergeAxis) &&
         guard::isLaneUniform(*loop.projection, loop.step, mergeAxis);
}

BatchLoopConstants BatchLoopConstants::get(const BatchLoopFact &loop) {
  return {loop.bits, guard::constant(*loop.projection, loop.lower),
          guard::constant(*loop.projection, loop.upper),
          guard::constant(*loop.projection, loop.step)};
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
      std::gcd(guard::largestKnownDivisor(*loop.projection, loop.lower),
               guard::largestKnownDivisor(*loop.projection, loop.upper));
  if (spanDivisor <= 0 || spanDivisor % *step != 0)
    return 1;
  return std::max<int64_t>(1, spanDivisor / *step);
}

} // namespace mlir::triton::cfg
