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
Value stripWidening(Value e) {
  while (e &&
         isa_and_nonnull<arith::ExtSIOp, arith::ExtUIOp>(e.getDefiningOp()))
    e = e.getDefiningOp()->getOperand(0);
  return e;
}

template <class Op, typename Matches>
Value otherOperand(Value e, Matches matches) {
  auto v = stripWidening(e);
  auto op = v ? v.getDefiningOp<Op>() : Op{};
  if (!op)
    return {};
  if (matches(op.getLhs()))
    return op.getRhs();
  return matches(op.getRhs()) ? op.getLhs() : Value{};
}

// Blocked bounds are either uniform or p*R to min((p+1)*R, cap).
// A uniform upper bound is also legal with a per-program lower bound.
bool hasBlockedBounds(const BatchLoopFact &loop, int axis) {
  auto &ir = *loop.projection;
  auto uniform = [&](Value v) { return ir.isLaneUniform(v, axis); };
  auto program = [&](Value v) {
    auto p = stripWidening(v);
    return p && isa<BlockArgument>(p) &&
           ir.binding(p).kind == BatchInput::Program &&
           ir.binding(p).id == axis;
  };
  if (uniform(loop.lower))
    return uniform(loop.upper);
  auto width = otherOperand<arith::MulIOp>(loop.lower, program);
  if (!uniform(width))
    return false;
  if (uniform(loop.upper))
    return true;
  auto end = otherOperand<arith::MinSIOp>(loop.upper, uniform);
  auto next =
      otherOperand<arith::MulIOp>(end, [&](Value v) { return width == v; });
  auto increment = otherOperand<arith::AddIOp>(next, program);
  return literal(stripWidening(increment)) == 1;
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
  if (!loop.owner() || !loop.lower || !loop.upper || !loop.step ||
      gridAxis < 0 || gridAxis >= 3)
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
  auto soleCoefficient = [&](Value e,
                             BatchInput::Kind kind) -> std::optional<int64_t> {
    auto form =
        BatchAffineForm::project(*loop.projection, e, budget, kBatchLoopLeaves,
                                 BatchAffineForm::Profile::Integer);
    if (!form || !form->offset.is(0) || form->terms.size() != 1)
      return std::nullopt;
    const auto &term = form->terms.front();
    if (term.key != BatchAffineForm::Key{kind, gridAxis, 0})
      return std::nullopt;
    return term.coefficient.constant;
  };
  auto perProgram = soleCoefficient(loop.lower, BatchInput::Program);
  auto perStep = soleCoefficient(loop.step, BatchInput::Grid);
  if (!perProgram || !perStep || *perProgram != *perStep)
    return reject("UNPROVEN_LOOP_COALESCING");

  // Cyclic batching folds F programs' rows into one shared loop, so its
  // upper bound must be uniform across lanes.
  if (!loop.projection->isLaneUniform(loop.upper, gridAxis))
    return reject("VARYING_LOOP_BOUND");

  return BatchResult<BatchLogicalAxis>::success(
      {BatchLogicalAxis::Cyclic, loop.id, gridAxis, *perProgram});
}

Value normalizeBatchAccessOnLogicalAxis(Value e, const BatchLoopFact &loop) {
  return normalizeBatchAccessOnLogicalAxis(e, {}, loop).first;
}

std::pair<Value, Value>
normalizeBatchAccessOnLogicalAxis(Value offset, Value mask,
                                  const BatchLoopFact &loop) {
  auto *ir = loop.owner();
  if (!ir || !loop.bits || !ir->owns({offset, mask}))
    return {};
  IRMapping substitution;
  bindBatchLogicalAxis(loop, substitution);
  return {ir->remap(offset, substitution), ir->remap(mask, substitution)};
}

void bindBatchLogicalAxis(const BatchLoopFact &loop, IRMapping &mapping) {
  auto *ir = loop.owner();
  if (!ir || !loop.bits)
    return;
  auto iv = ir->input(BatchInput::Induction, loop.id, loop.bits);
  if (!mapping.contains(iv)) {
    Value lower = ir->remap(loop.lower, mapping);
    mapping.map(iv, ir->combine<arith::AddIOp>(lower, iv, loop.bits));
  }
}
} // namespace mlir::triton::cfg
