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
  // Memoize by node identity to avoid exponential traversal of shared
  // subtrees in the address DAG.
  std::map<const BatchExpr *, BatchExprRef> seen;
  // Null means either a matching induction variable has no lower bound or
  // the input itself is null. Callers treat both as an unavailable proof.
  auto rebuild = [&](auto &self, const BatchExprRef &node) -> BatchExprRef {
    if (!node)
      return node;
    if (node->kind == BatchExpr::Induction && node->value == int64_t(loop.id))
      return loop.lower
                 ? BatchExpr::node(BatchExpr::Add, node->bits, loop.lower, node)
                 : BatchExprRef();
    if (!node->lhs && !node->rhs)
      return node; // Other leaves are independent of this loop.
    auto it = seen.find(node.get());
    if (it != seen.end())
      return it->second;
    BatchExprRef lhs = self(self, node->lhs);
    BatchExprRef rhs = self(self, node->rhs);
    if ((node->lhs && !lhs) || (node->rhs && !rhs))
      return seen[node.get()] = BatchExprRef();
    // Preserve the pointer when the entire subtree is independent of this
    // loop: downstream checks compare plan.coordinate and predicates by
    // pointer identity.
    if (lhs == node->lhs && rhs == node->rhs)
      return seen[node.get()] = node;
    // Rebuild range nodes with range(), not node(), to preserve rangeOrigin
    // and the rangeGroup proof. For example, _block_rms_norm_backward uses
    // row_idx = start + arange(0,16), where start is the induction variable.
    return seen[node.get()] =
               node->rangeOrigin
                   ? BatchExpr::range(lhs, rhs)
                   : BatchExpr::node(node->kind, node->bits, lhs, rhs);
  };
  return rebuild(rebuild, e);
}
} // namespace mlir::triton::cfg
