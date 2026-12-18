// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchLoopSchedule.h"
#include "TritonToGraph/BlockBatching/BatchAffine.h"
namespace mlir::triton::cfg {
namespace {
using K = BatchExpr;

// Same order of magnitude as the layout analysis uses for one predicate. Loop
// bounds are far smaller than address expressions, so this is never the
// binding constraint; it only stops a pathological DAG.
constexpr unsigned kBudget = 256;

BatchResult<BatchLogicalAxis> reject(const char *reason) {
  return BatchResult<BatchLogicalAxis>::decline(
      {reason, "loop_coordinates", {}, {}, {}, {}});
}

// Look through extensions only at the matched operator. Preserve the
// original width expression for structural equality at both segment ends.
const BatchExprRef &stripWidening(const BatchExprRef &e) {
  const BatchExprRef *cursor = &e;
  while (*cursor &&
         ((*cursor)->kind == K::ExtSI || (*cursor)->kind == K::ExtUI))
    cursor = &(*cursor)->lhs;
  return *cursor;
}

template <typename Matches>
BatchExprRef otherOperand(const BatchExprRef &e, K::Kind kind,
                          Matches matches) {
  const auto &op = stripWidening(e);
  if (!op || op->kind != kind)
    return {};
  if (matches(op->lhs))
    return op->rhs;
  return matches(op->rhs) ? op->lhs : BatchExprRef{};
}

// Blocked bounds are either uniform or p*R to min((p+1)*R, cap).
// A uniform upper bound is also legal with a per-program lower bound.
bool hasBlockedBounds(const BatchLoopFact &loop, int axis) {
  auto uniform = [axis](const BatchExprRef &v) {
    return K::isLaneUniform(v, axis);
  };
  auto program = [axis](const BatchExprRef &v) {
    const auto &p = stripWidening(v);
    return p && p->kind == K::Program && p->value == axis;
  };
  if (uniform(loop.lower))
    return uniform(loop.upper);
  auto width = otherOperand(loop.lower, K::Mul, program);
  if (!uniform(width))
    return false;
  if (uniform(loop.upper))
    return true;
  auto end = otherOperand(loop.upper, K::MinSI, uniform);
  auto next = otherOperand(end, K::Mul, [&](const BatchExprRef &v) {
    return batchExprEquivalent(width, v);
  });
  auto increment = otherOperand(next, K::Add, program);
  const auto &one = stripWidening(increment);
  return one && one->kind == K::Constant && one->value == 1;
}
} // namespace

BatchSchedule selectBatchLoopLowering(const BatchLoopFact *loop,
                                      const BatchLogicalAxis *axis,
                                      int64_t factor) {
  if (!loop || !axis || loop->id != axis->loopID || !loop->carriesValues)
    return BatchSchedule::ProgramLanes;
  // nullopt trip counts include both dynamic inputs and unrepresentable
  // static counts. Only the former may defer to a runtime guard.
  if (batchLoopIterationArithmetic(*loop, factor) ==
      BatchLoopArithmetic::Unsafe)
    return BatchSchedule::ProgramLanes;
  // No complete iteration group exists. Retain the original program-lane
  // route when the existing trip-count analysis can prove this statically.
  if (auto trips = batchLoopConstantTripCount(*loop); trips && *trips < factor)
    return BatchSchedule::ProgramLanes;
  if ((axis->distribution == BatchLogicalAxis::Cyclic) ||
      (axis->distribution == BatchLogicalAxis::Blocked &&
       batchLoopBoundsAreLaneUniform(*loop, axis->gridAxis)))
    return BatchSchedule::SequentialIterations;
  return BatchSchedule::ProgramLanes;
}

BatchResult<BatchLogicalAxis>
normalizeBatchLoopCoordinates(const BatchLoopFact &loop, int gridAxis) {
  if (!loop.lower || !loop.upper || !loop.step || gridAxis < 0)
    return reject("UNPROVEN_LOOP_COALESCING");

  // Prove a positive step. Cyclic G*R need not be constant, but
  // num_programs >= 1 allows a positive lower bound for its range.
  if (!batchLoopHasProvenPositiveStep(loop))
    return reject("UNPROVEN_POSITIVE_LOOP_STEP");

  if (batchLoopConstantStep(loop)) {
    if (!hasBlockedBounds(loop, gridAxis))
      return reject("UNPROVEN_LANE_SEGMENT_BOUND");
    return BatchResult<BatchLogicalAxis>::success(
        {BatchLogicalAxis::Blocked, loop.id, gridAxis, 1});
  }

  // Cyclic distribution needs exactly p*R and G*R with the same R.
  // Charge both expressions to the same budget, including rejected terms.
  unsigned budget = kBudget;
  auto soleCoefficient = [&](const BatchExprRef &e,
                             K::Kind kind) -> std::optional<int64_t> {
    auto form = BatchAffineForm::fromExpr(
        e, budget, kBatchLoopLeaves, BatchAffineForm::Profile::Integer, -1);
    if (!form || !form->offset.isZero() || form->terms.size() != 1)
      return std::nullopt;
    const auto &[key, coefficient] = *form->terms.begin();
    if (key != BatchAffineForm::Key{kind, gridAxis, 0})
      return std::nullopt;
    return coefficient.constant;
  };
  auto perProgram = soleCoefficient(loop.lower, K::Program);
  auto perStep = soleCoefficient(loop.step, K::Grid);
  if (!perProgram || !perStep || *perProgram != *perStep)
    return reject("UNPROVEN_LOOP_COALESCING");

  // Cyclic batching folds F programs' rows into one shared loop, so its
  // upper bound must be uniform across lanes.
  if (!BatchExpr::isLaneUniform(loop.upper, gridAxis))
    return reject("VARYING_LOOP_BOUND");

  return BatchResult<BatchLogicalAxis>::success(
      {BatchLogicalAxis::Cyclic, loop.id, gridAxis, *perProgram});
}

BatchExprRef normalizeBatchAccessOnLogicalAxis(const BatchExprRef &e,
                                               const BatchLoopFact &loop) {
  return normalizeBatchAccessOnLogicalAxis(e, {}, loop).first;
}

std::pair<BatchExprRef, BatchExprRef>
normalizeBatchAccessOnLogicalAxis(const BatchExprRef &offset,
                                  const BatchExprRef &mask,
                                  const BatchLoopFact &loop) {
  std::map<const BatchExpr *, BatchExprRef> seen;
  auto rebuild = [&](auto &self, const BatchExprRef &node) -> BatchExprRef {
    if (!K::contains(node, K::Induction))
      return node;
    auto [it, inserted] = seen.try_emplace(node.get());
    auto &result = it->second;
    if (!inserted)
      return result;
    if (node->kind == K::Induction && node->value == int64_t(loop.id))
      return result = loop.lower ? K::node(K::Add, node->bits, loop.lower, node)
                                 : BatchExprRef{};
    auto lhs = self(self, node->lhs);
    auto rhs = self(self, node->rhs);
    if ((node->lhs && !lhs) || (node->rhs && !rhs))
      return {}; // Missing lower bound, including for subsequent uses.
    if (lhs == node->lhs && rhs == node->rhs)
      return result = node;
    // Keep range provenance and cast source widths through nested loops.
    return result = node->rangeOrigin ? K::range(lhs, rhs)
                                      : K::node(node->kind, node->bits, lhs,
                                                rhs, node->extent);
  };
  return {rebuild(rebuild, offset), rebuild(rebuild, mask)};
}
} // namespace mlir::triton::cfg
