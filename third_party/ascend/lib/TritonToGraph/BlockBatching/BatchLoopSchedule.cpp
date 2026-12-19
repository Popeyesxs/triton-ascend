// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchLoopSchedule.h"
#include "TritonToGraph/BlockBatching/BatchAffine.h"
namespace mlir::triton::cfg {
namespace {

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
ArrayAttr stripWidening(ArrayAttr e) {
  while (e && (guard::op(e) == "extsi" || guard::op(e) == "extui"))
    e = guard::input(e);
  return e;
}

template <typename Matches>
ArrayAttr otherOperand(ArrayAttr e, StringRef kind, Matches matches) {
  const auto &op = stripWidening(e);
  if (!op || guard::op(op) != kind)
    return {};
  if (matches(guard::input(op)))
    return guard::input(op, 1);
  return matches(guard::input(op, 1)) ? guard::input(op) : ArrayAttr{};
}

// Blocked bounds are either uniform or p*R to min((p+1)*R, cap).
// A uniform upper bound is also legal with a per-program lower bound.
bool hasBlockedBounds(const BatchLoopFact &loop, int axis) {
  auto uniform = [axis](ArrayAttr v) { return guard::isLaneUniform(v, axis); };
  auto program = [axis](ArrayAttr v) {
    const auto &p = stripWidening(v);
    return p && guard::op(p) == "pid" && guard::number(p) == axis;
  };
  if (uniform(loop.lower))
    return uniform(loop.upper);
  auto width = otherOperand(loop.lower, "muli", program);
  if (!uniform(width))
    return false;
  if (uniform(loop.upper))
    return true;
  auto end = otherOperand(loop.upper, "minsi", uniform);
  auto next =
      otherOperand(end, "muli", [&](ArrayAttr v) { return width == v; });
  auto increment = otherOperand(next, "addi", program);
  const auto &one = stripWidening(increment);
  return one && guard::op(one) == "const" && guard::number(one) == 1;
}
} // namespace

BatchSchedule selectBatchLoopLowering(const BatchLoopFact *loop,
                                      const BatchLogicalAxis *axis,
                                      int64_t factor) {
  if (!loop || !axis || loop->id != axis->loopID || !loop->carriesValues)
    return BatchSchedule::ProgramLanes;
  auto [arithmetic, trips] =
      BatchLoopConstants::get(*loop).checkGrouping(factor);
  if (arithmetic == BatchLoopArithmetic::Unsafe || (trips && *trips < factor))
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
  auto soleCoefficient = [&](ArrayAttr e,
                             StringRef kind) -> std::optional<int64_t> {
    auto form = BatchAffineForm::fromExpr(e, budget, kBatchLoopLeaves,
                                          BatchAffineForm::Profile::Integer);
    if (!form || !form->offset.isZero() || form->terms.size() != 1)
      return std::nullopt;
    const auto &[key, coefficient] = *form->terms.begin();
    if (key != BatchAffineForm::Key{kind, gridAxis, 0})
      return std::nullopt;
    return coefficient.constant;
  };
  auto perProgram = soleCoefficient(loop.lower, "pid");
  auto perStep = soleCoefficient(loop.step, "grid");
  if (!perProgram || !perStep || *perProgram != *perStep)
    return reject("UNPROVEN_LOOP_COALESCING");

  // Cyclic batching folds F programs' rows into one shared loop, so its
  // upper bound must be uniform across lanes.
  if (!guard::isLaneUniform(loop.upper, gridAxis))
    return reject("VARYING_LOOP_BOUND");

  return BatchResult<BatchLogicalAxis>::success(
      {BatchLogicalAxis::Cyclic, loop.id, gridAxis, *perProgram});
}

ArrayAttr normalizeBatchAccessOnLogicalAxis(ArrayAttr e,
                                            const BatchLoopFact &loop) {
  return normalizeBatchAccessOnLogicalAxis(e, {}, loop).first;
}

std::pair<ArrayAttr, ArrayAttr>
normalizeBatchAccessOnLogicalAxis(ArrayAttr offset, ArrayAttr mask,
                                  const BatchLoopFact &loop) {
  AttrTypeReplacer replacer;
  replacer.addReplacement(
      [&](ArrayAttr node) -> std::optional<std::pair<Attribute, WalkResult>> {
        if (guard::tag(node) != "iv" || guard::number(node) != loop.id)
          return std::nullopt;
        auto shifted =
            guard::arithmetic("addi", guard::number(node, 2), loop.lower, node);
        return std::make_pair(shifted, WalkResult::skip());
      });
  auto replace = [&](ArrayAttr a) {
    return a ? dyn_cast_or_null<ArrayAttr>(replacer.replace(a)) : ArrayAttr{};
  };
  return {replace(offset), replace(mask)};
}
} // namespace mlir::triton::cfg
