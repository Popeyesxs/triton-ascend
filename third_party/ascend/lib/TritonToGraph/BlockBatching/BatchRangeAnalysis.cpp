// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchRangeAnalysis.h"

#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "llvm/ADT/APInt.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cstdlib>
#include <numeric>

namespace mlir::triton::cfg {
namespace {
using Interval = std::pair<int64_t, int64_t>;

// Infer in a width large enough for every product of two signed i64 values.
// The launch proof checks mathematical intermediates before any truncation.
std::optional<Interval> infer(InferIntRangeInterface op, Interval x,
                              Interval y) {
  auto wide = [](Interval r) {
    return ConstantIntRanges::fromSigned(APInt(128, r.first, true),
                                         APInt(128, r.second, true));
  };
  std::optional<Interval> result;
  op.inferResultRanges(
      {wide(x), wide(y)}, [&](Value, const ConstantIntRanges &r) {
        if (r.smin().isSignedIntN(64) && r.smax().isSignedIntN(64))
          result.emplace(r.smin().getSExtValue(), r.smax().getSExtValue());
      });
  return result;
}
} // namespace

BatchIntegerFacts BatchProjection::integerFacts(Value v) const {
  if (!v)
    return {};
  if (auto found = integers.find(v); found != integers.end())
    return found->second;
  BatchIntegerFacts out;
  auto *op = v.getDefiningOp();
  if (!op) {
    auto [kind, id, extent] = binding(v);
    if (kind == BatchInput::Program || kind == BatchInput::Grid)
      out.range.emplace(kind == BatchInput::Grid, INT32_MAX);
    if (kind == BatchInput::Coordinate && extent > 0)
      out.range.emplace(0, extent - 1);
  } else if (auto n = literal(v)) {
    out.range.emplace(*n, *n);
    out.constant = n;
  } else if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(op)) {
    Value input = sourceOperand(op->getOperand(0));
    out = integerFacts(input);
    if (isa<arith::ExtUIOp>(op)) {
      int64_t mask = llvm::maxUIntN(scalarBits(input));
      if (out.constant && *out.constant < 0)
        *out.constant &= mask;
      if (out.range && out.range->first < 0)
        out.range.emplace(0, mask);
    } else if (isa<arith::TruncIOp>(op)) {
      unsigned bits = scalarBits(v);
      if (out.constant)
        *out.constant = llvm::SignExtend64(*out.constant, bits);
      if (out.range && (!llvm::isIntN(bits, out.range->first) ||
                        !llvm::isIntN(bits, out.range->second)))
        out.range.reset();
    }
    if (!isa<arith::ExtSIOp>(op))
      out.divisor = 1;
  } else if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::MinSIOp,
                 arith::MaxSIOp>(op)) {
    auto x = integerFacts(sourceOperand(op->getOperand(0)));
    auto y = integerFacts(sourceOperand(op->getOperand(1)));
    auto iface = cast<InferIntRangeInterface>(op);
    if (x.range && y.range)
      out.range = infer(iface, *x.range, *y.range);
    if (x.constant && y.constant) {
      if (out.range && out.range->first == out.range->second)
        out.constant = out.range->first;
      else if (auto r = infer(iface, {*x.constant, *x.constant},
                              {*y.constant, *y.constant}))
        out.constant = r->first;
    }
    if (!isa<arith::MulIOp>(op))
      out.divisor = std::gcd(x.divisor, y.divisor);
    else if (llvm::MulOverflow(x.divisor, y.divisor, out.divisor))
      out.divisor = std::max(x.divisor, y.divisor);
  }
  if (out.constant && *out.constant != INT64_MIN)
    out.divisor = std::abs(*out.constant);
  else if (out.constant)
    out.divisor = 1;
  return integers[v] = out;
}

std::optional<int64_t> guard::constant(const BatchProjection &ir, Value e) {
  return ir.integerFacts(e).constant;
}

std::optional<Interval> guard::rangeOf(const BatchProjection &ir, Value e) {
  return ir.integerFacts(e).range;
}

int64_t guard::largestKnownDivisor(const BatchProjection &ir, Value e) {
  return ir.integerFacts(e).divisor;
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
