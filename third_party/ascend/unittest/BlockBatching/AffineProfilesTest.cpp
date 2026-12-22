// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/Analysis/AffineCoefficient.h"
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include "TritonToGraph/BlockBatching/BatchLayoutPlan.h"
#include "TritonToGraph/BlockBatching/BatchLoopLegality.h"
#include "TritonToGraph/BlockBatching/BatchPlan.h"
#include <cassert>
#include <limits>

using namespace mlir::triton::cfg;
using mlir::Value;
using K = BatchInput;
namespace arith = mlir::arith;
using Profile = BatchAffineForm::Profile;

static void checkCoefficients(const std::shared_ptr<BatchProjection> &storage) {
  auto &ir = *storage;
  auto iv = ir.input(K::Induction, 3);
  BatchLoopFact loop{3,
                     32,
                     ir.constant(-3, 32),
                     ir.constant(9, 32),
                     ir.constant(1, 32),
                     false,
                     storage};
  Value shifted = normalizeBatchAccessOnLogicalAxis(iv, loop);
  unsigned budget = 3;
  auto mapped = BatchAffineForm::project(ir, shifted, budget, kAddressLeaves,
                                         Profile::Parameter);
  assert(mapped && mapped->offset.is(-3) && !budget);
  assert(mapped->lookup({K::Induction, 3, 0}).is(1));
  budget = 2;
  assert(!BatchAffineForm::project(ir, shifted, budget, kAddressLeaves,
                                   Profile::Parameter));
  auto arg = ir.input(K::Argument, 7, 32);
  BatchAffineForm form;
  form.columns.emplace_back(0, arg);
  BatchCoefficient stride{6, {-4}};
  BatchCoefficient half{3, {-2}};
  auto scaled =
      ir.combine<arith::MulIOp>(ir.castWidth(arg, 64), ir.constant(-4));
  assert(form.emit(ir, stride) ==
         ir.combine<arith::AddIOp>(ir.constant(6), scaled));
  assert(stride.divide(2) == half && !stride.divide(3) && !stride.divide(0));
}

static void checkLoopDistributions(std::shared_ptr<BatchProjection> storage) {
  auto &ir = *storage;
  auto c = [&](int64_t n) { return ir.constant(n, 32); };
  auto pid = ir.input(K::Program, 0, 32);
  auto grid = ir.input(K::Grid, 0, 32);
  BatchLoopFact loop{7,
                     32,
                     ir.make<arith::MulIOp>(pid, c(4)),
                     c(128),
                     ir.make<arith::MulIOp>(grid, c(4)),
                     true,
                     storage};
  auto check = [&](BatchLogicalAxis::Distribution distribution, int64_t chunk,
                   BatchSchedule schedule) {
    auto proof = normalizeBatchLoopCoordinates(loop, 0);
    assert(proof.hasValue());
    auto axis = std::move(proof).takeValue();
    assert(axis.distribution == distribution && axis.chunk == chunk);
    assert(selectBatchLoopLowering(&loop, &axis, 3) == schedule);
  };
  check(BatchLogicalAxis::Cyclic, 4, BatchSchedule::SequentialIterations);
  loop.step = ir.make<arith::MulIOp>(grid, c(2));
  assert(!normalizeBatchLoopCoordinates(loop, 0).hasValue());

  loop.step = c(1);
  auto next = ir.make<arith::AddIOp>(pid, c(1));
  loop.upper =
      ir.make<arith::MinSIOp>(ir.make<arith::MulIOp>(next, c(4)), c(128));
  check(BatchLogicalAxis::Blocked, 1, BatchSchedule::ProgramLanes);
  loop.lower = ir.make<arith::MulIOp>(c(4), pid);
  next = ir.make<arith::AddIOp>(c(1), pid);
  loop.upper =
      ir.make<arith::MinSIOp>(c(128), ir.make<arith::MulIOp>(c(4), next));
  check(BatchLogicalAxis::Blocked, 1, BatchSchedule::ProgramLanes);
  loop.lower = ir.make<arith::MulIOp>(c(8), pid);
  auto mismatch = normalizeBatchLoopCoordinates(loop, 0);
  assert(!mismatch.hasValue() &&
         mismatch.diagnostic().reason == "UNPROVEN_LANE_SEGMENT_BOUND");
  loop.lower = c(0);
  assert(!normalizeBatchLoopCoordinates(loop, 0).hasValue());
  loop.upper = c(128);
  check(BatchLogicalAxis::Blocked, 1, BatchSchedule::SequentialIterations);
}

static void checkLoopArithmetic(std::shared_ptr<BatchProjection> storage) {
  auto &ir = *storage;
  using Result = BatchLoopArithmetic;
  auto c = [&](int64_t n) { return ir.constant(n, 64); };
  BatchLoopFact loop{0, 64, c(2), c(10), c(3), true, storage};
  auto check = [&](Result expected, std::optional<int64_t> trips) {
    auto [status, count] = BatchLoopConstants::get(loop).checkGrouping(3);
    assert(status == expected && count == trips);
    assert(batchLoopIterationArithmetic(loop, 3) == status);
  };
  check(Result::StaticSafe, 3);
  assert(!batchLoopBoundsAreLaneUniform(loop, 32));
  loop.upper = c(2);
  check(Result::StaticSafe, 0);
  loop.upper = ir.input(K::Argument, 0, 64);
  check(Result::NeedsRuntimeGuard, {});
  loop.step = c(INT64_MAX / 3 + 1);
  check(Result::Unsafe, {});
  loop = {0,    32,     c(INT32_MIN), c(0), ir.input(K::Argument, 0, 32),
          true, storage};
  check(Result::Unsafe, {});
  loop = {0, 64, c(INT64_MIN), c(INT64_MAX), c(1), true, storage};
  check(Result::Unsafe, {});
  assert(!batchLoopConstantTripCount(loop));
  loop.step = c(3);
  check(Result::Unsafe, {});
  // A representable trip count alone does not prove grouped arithmetic safe.
  assert(batchLoopConstantTripCount(loop) ==
         static_cast<int64_t>(UINT64_MAX / 3));
}

static void checkSharedGeometry(std::shared_ptr<BatchProjection> storage) {
  auto &ir = *storage;
  auto x = ir.input(K::Coordinate, 0, 32, 2),
       y = ir.input(K::Coordinate, 1, 32, 4);
  auto pid = ir.input(K::Program, 0);
  auto add = [&](Value a, Value b) { return ir.make<arith::AddIOp>(a, b); };
  auto scale = [&](Value v, int n) {
    return ir.make<arith::MulIOp>(v, ir.constant(n, 32));
  };
  auto bound = [&](Value v) {
    return ir.make<arith::CmpIOp>(arith::CmpIPredicate::slt, v,
                                  ir.input(K::Argument, 2));
  };
  auto linear = add(scale(pid, 8), ir.range(0, add(scale(x, 4), y)));
  BatchFacts::Access source;
  source.shape = {2, 4};
  source.bytes = 4;
  source.byteOffset = scale(linear, 4);
  source.mask = bound(linear);
  llvm::SmallVector<BatchFacts::Access, 0> group(13, source);
  group[1].write = true;
  group[1].root = 1;
  group[2].bytes = 8;
  group[3].shape = {4, 2};
  group[4].mask = ir.make<arith::AndIOp>(source.mask, source.mask);
  group[5].mask =
      bound(add(scale(pid, 8), add(scale(ir.range(0, x), 4), ir.range(0, y))));
  // A missing local or program coefficient must break the chain even
  // when the innermost stride is unchanged. A canceled term contributes zero.
  group[6].byteOffset = scale(add(scale(pid, 8), add(scale(x, 3), y)), 4);
  group[7].byteOffset = scale(add(scale(pid, 7), add(scale(x, 4), y)), 4);
  auto other = ir.input(K::Program, 1);
  group[8].mask = bound(add(linear, ir.make<arith::SubIOp>(other, other)));
  // A residual split uses the selected axis even without a bare pid.
  for (int axis : {0, 1}) {
    Value residual = bound(ir.input(K::Quotient, axis, 32, 4));
    group[9 + axis].mask = ir.make<arith::AndIOp>(residual, source.mask);
  }
  auto unsign = ir.make<arith::CmpIOp>(arith::CmpIPredicate::ult, other,
                                       ir.constant(4, 32));
  group[11].mask = ir.make<arith::AndIOp>(source.mask, unsign);
  group[12].mask = ir.make<arith::CmpIOp>(
      arith::CmpIPredicate::slt, linear,
      ir.castWidth(ir.input(K::Argument, 3, 16), 32, false));
  auto facts = BatchFacts::createChecked(std::move(group), {}, storage);
  assert(facts);
  BatchLayoutPlanner planner(*facts);
  auto plans = planner.plan(0, 2);
  assert(plans[0].geometry->action == BatchLayoutPlan::MemoryView &&
         plans[0].geometry->tileExtent == 8);
  assert(plans[0].accessID == 0 && plans[1].accessID == 1 &&
         plans[0].geometry == plans[1].geometry &&
         literal(plans[0].geometry->elementStride) == 1 &&
         plans[0].geometry != plans[8].geometry);
  assert(plans[0].geometry->targetShape == SmallVector<int64_t>({16}) &&
         plans[0].geometry->targetShape == plans[1].geometry->targetShape &&
         !plans[0].geometry->mappedAxis(0) &&
         !plans[0].geometry->mappedAxis(1) &&
         !plans[0].geometry->mappedAxis(2) &&
         !plans[2].geometry->canMaterialize());
  // A direct view needs no extra arithmetic to be kept by the planner.
  assert(plans[0].geometry->addressTerms.empty() &&
         plans[0].geometry->maskTerms.empty());
  auto semantic = planner.plan(0, 2, false);
  assert(semantic[0].geometry->addressTerms.empty() &&
         semantic[0].geometry->maskTerms.empty() &&
         semantic[0].geometry->targetShape == plans[0].geometry->targetShape);
  BatchEffects effects;
  effects.invariantLoads.assign(plans.size(), false);
  auto wrong =
      BatchPlan::createChecked(std::make_shared<const BatchFacts>(*facts), 0, 3,
                               BatchStrategy::VectorLanes, std::nullopt,
                               std::move(plans), std::move(effects));
  assert(!wrong.hasValue() &&
         wrong.diagnostic().reason == "INVALID_BATCH_LAYOUT_GEOMETRY");
  plans = planner.plan(0, 2);
  assert(planner.plan(0, 3).front().geometry->targetShape ==
         SmallVector<int64_t>({24}));
  assert(!plans[2].geometry->elementStride &&
         plans[2].geometry->reason == "NON_ELEMENT_ALIGNED_LAYOUT");
  assert(plans[3].geometry->action == BatchLayoutPlan::Keep);
  assert(plans[4].geometry->reason == "MASK_NOT_INTERVAL_OR_RECTANGLE");
  assert(plans[5].geometry->reason == "MULTI_AXIS_PROVENANCE_UNPROVEN");
  assert(plans[6].geometry->reason == "STRIDE_CHAIN_UNPROVEN" &&
         plans[7].geometry->reason == "STRIDE_CHAIN_UNPROVEN" &&
         plans[8].geometry->reason == plans[0].geometry->reason &&
         plans[8].geometry->canMaterialize());
  for (unsigned i : {9, 10, 11, 12}) {
    assert(plans[i].geometry->reason == plans[0].geometry->reason);
    assert(plans[i].geometry->canMaterialize() == (i == 10));
  }
  auto shared = planner.plan(1, 2);
  assert(shared.front().geometry->reason == "SHARED_ACCESS" &&
         shared.front().geometry->maskClass == BatchLayoutPlan::Shared);
  assert(planner.plan(0, 1 << 20).front().geometry->reason ==
         "ANALYSIS_BUDGET_EXCEEDED");
}

static void checkLocalReuse(mlir::MLIRContext &context) {
  mlir::Block left, right;
  mlir::triton::graph::BlockValueBuilder builder(&context);
  auto loc = builder.getUnknownLoc();
  auto make = [&](int n) {
    return builder.make<arith::ConstantIntOp>(loc, n, 32);
  };
  builder.setInsertionPointToEnd(&left);
  Value x = make(1), y = make(2);
  assert(make(1) == x);
  auto sum = builder.make<arith::AddIOp>(loc, x, y);
  assert(builder.make<arith::AddIOp>(loc, x, y) == sum);
  assert(builder.make<arith::AddIOp>(loc, y, x) != sum);
  builder.setInsertionPointToStart(&left);
  Value early = make(1);
  assert(early != x &&
         early.getDefiningOp()->isBeforeInBlock(x.getDefiningOp()));
  builder.setInsertionPointToEnd(&right);
  assert(make(1) != x && make(1) != early);
}

static void checkMissingLoop() {
  auto straight = isSafeToBatchLoop(nullptr, 0);
  assert(straight.hasValue() && !std::move(straight).takeValue());
  BatchLoopFact invalid;
  assert(!batchLoopConstantStep(invalid));
  assert(!batchLoopHasProvenPositiveStep(invalid));
  assert(!batchLoopBoundsAreLaneUniform(invalid, 0));
  assert(!batchLoopConstantTripCount(invalid));
  assert(batchLoopTripCountDivisor(invalid) == 1);
  assert(batchLoopIterationArithmetic(invalid, 2) ==
         BatchLoopArithmetic::Unsafe);
  BatchLogicalAxis axis{BatchLogicalAxis::Cyclic, 0, 0, 1};
  assert(selectBatchLoopLowering(&invalid, &axis, 2) ==
         BatchSchedule::ProgramLanes);
  mlir::IRMapping missing;
  bindBatchLogicalAxis(invalid, missing);
  assert(missing.getValueMap().empty());
  auto refusal = isSafeToBatchLoop(&invalid, 0);
  assert(!refusal.hasValue() &&
         refusal.diagnostic().reason == "UNPROVEN_LOOP_COALESCING");
}

int main() {
  checkMissingLoop();
  mlir::MLIRContext context;
  auto storage = std::make_shared<BatchProjection>(&context);
  checkLocalReuse(context);
  auto &ir = *storage;
  checkLoopArithmetic(storage);
  checkSharedGeometry(storage);
  checkCoefficients(storage);
  checkLoopDistributions(storage);
  auto value = [&](int64_t n) { return ir.constant(n, 64); };
  assert(ir.constant(1, 1) == ir.constant(-1, 1));
  assert(ir.constant(-1, 32) == ir.constant(UINT32_MAX, 32));
  assert(ir.constant(-1, 32) != ir.constant(-1, 64));
  assert(ir.uses(ir.constant(1, 1)).booleanOp);
  assert(!ir.uses(ir.constant(1, 32)).booleanOp);
  auto arg = ir.input(K::Argument, 1, 32);
  auto pid = ir.input(K::Program, 0, 32);
  auto compare = [&](arith::CmpIPredicate pred) {
    return ir.make<arith::CmpIOp>(pred, pid, arg);
  };
  auto slt = compare(arith::CmpIPredicate::slt);
  auto ult = compare(arith::CmpIPredicate::ult);
  assert(!ir.uses(slt).unsignedLessThan && ir.uses(slt).booleanOp);
  assert(ir.uses(ir.make<arith::AndIOp>(ult, slt)).unsignedLessThan);
  assert(!ir.uses(ir.castWidth(arg, 64)).zeroExtendOrTruncate);
  assert(ir.uses(ir.castWidth(arg, 64, false)).zeroExtendOrTruncate);
  assert(ir.uses(ir.castWidth(pid, 16)).zeroExtendOrTruncate);
  auto ordered = ir.make<arith::AddIOp>(pid, arg);
  assert(ordered == ir.make<arith::AddIOp>(pid, arg));
  assert(ordered != ir.make<arith::AddIOp>(arg, pid));
  BatchProjection next(&context);
  assert(pid != next.input(K::Program, 0));
  assert(ir.input(K::Coordinate, 1, 32, 8) !=
         ir.input(K::Coordinate, 1, 32, 16));
  auto x = ir.input(K::Coordinate, 0, 32, 16);
  auto y = ir.input(K::Coordinate, 1, 32, 16);
  auto both = ir.range(0, ir.make<arith::AddIOp>(x, y));
  assert(ir.uses(both).group == 3);
  assert(ir.uses(ir.make<arith::SubIOp>(both, both)).group == 3);
  assert(ir.uses(ir.make<arith::SubIOp>(both, x)).group == 0);
  assert(ir.uses(ir.make<arith::AddIOp>(y, both)).group == 0);
  assert(ir.binding(ir.input(K::Argument, 1, 64)).id == 1 &&
         ir.input(K::Argument, 1, 64) != arg);
  auto sub = ir.combine<arith::SubIOp>(pid, pid);
  auto range = ir.range(0, pid);
  assert(range != ir.make<arith::AddIOp>(ir.constant(0, 32), pid));
  assert(range.getDefiningOp<arith::AddIOp>());
  auto iv = ir.input(K::Induction, 2, 32);
  BatchLoopFact loop{2, 32, pid, value(12), value(1), true, storage};
  BatchProjection foreign(pid.getContext());
  auto external = foreign.input(K::Induction, 2, 32);
  assert(!normalizeBatchAccessOnLogicalAxis(external, loop));
  auto normalized = normalizeBatchAccessOnLogicalAxis(iv, iv, loop);
  assert(normalized.first == normalized.second &&
         normalized.first == ir.make<arith::AddIOp>(pid, iv));
  auto nested = ir.input(K::Induction, 1, 32);
  BatchLoopFact child{1, 32, iv, value(12), value(1), true, storage};
  mlir::IRMapping nest;
  bindBatchLogicalAxis(loop, nest);
  bindBatchLogicalAxis(child, nest);
  // The inner bound is the logical outer IV. Repeating the binding cannot
  // add a second copy of either lower bound.
  bindBatchLogicalAxis(child, nest);
  auto logicalChild = ir.make<arith::AddIOp>(normalized.first, nested);
  assert(ir.remap(nested, nest) == logicalChild);
  assert(ir.remap(ir.make<arith::SubIOp>(nested, iv), nest) ==
         ir.make<arith::SubIOp>(logicalChild, normalized.first));
  loop.lower = {};
  assert(!normalizeBatchAccessOnLogicalAxis(iv, loop));
  auto prove = [&](Value expr, Profile profile) {
    unsigned budget = 256;
    return BatchAffineForm::project(ir, expr, budget, kAddressLeaves, profile);
  };
  // The same SSA subgraph has one set of columns, even when reused on
  // opposite sides. The expansion budget still charges all seven visits.
  for (auto profile :
       {Profile::Integer, Profile::Parameter, Profile::Coordinates}) {
    auto pair = ir.make<arith::AddIOp>(ordered, ordered);
    for (unsigned limit : {6, 7, 8}) {
      unsigned budget = limit;
      auto form = BatchAffineForm::project(ir, pair, budget, kAddressLeaves,
                                           profile, 1);
      assert(bool(form) == (limit >= 7));
      assert(budget == (limit > 7));
      if (form && profile != Profile::Coordinates)
        assert(form->lookup({K::Program, 0, 0}).is(2));
    }
  }
  // At zero weight, integer loop proofs still observe the key. Parameter
  // layout proofs cancel it before multiplying sparse coordinate expressions.
  assert(prove(sub, Profile::Integer)->terms.size() == 1);
  assert(prove(sub, Profile::Parameter)->terms.empty());
  auto many = value(0);
  for (int i = 0; i < 32; ++i)
    many = ir.combine<arith::AddIOp>(many, ir.input(K::Coordinate, i, 32));
  assert(prove(many, Profile::Parameter)->terms.size() == 32);
  many = ir.combine<arith::AddIOp>(many, pid);
  assert(!prove(many, Profile::Parameter));
  assert(prove(many, Profile::Integer)->terms.size() == 33);
  assert(!prove(ir.combine<arith::SubIOp>(many, pid), Profile::Parameter));
  auto coord = ir.input(K::Coordinate, 0, 32, 16);
  auto project = [&](Value x) {
    unsigned budget = 4096;
    return BatchAffineForm::project(ir, x, budget, kAddressLeaves,
                                    Profile::Coordinates, 1);
  };
  auto mul = [&](Value a, Value b) { return ir.combine<arith::MulIOp>(a, b); };
  assert(project(mul(arg, arg))->terms.empty());
  assert(project(mul(coord, value(4)))->lookup({K::Coordinate, 0, 0}).is(4));
  assert(!project(mul(coord, ir.combine<arith::AddIOp>(value(2), value(2)))));
  assert(!project(mul(coord, arg)));
  assert(project(mul(ir.combine<arith::SubIOp>(coord, coord), arg))
             ->terms.empty());
  assert(project(mul(ir.input(K::Coordinate, 1, 32, 8), arg))->terms.empty());
  auto scaled = ir.combine<arith::MulIOp>(pid, arg);
  auto sorted =
      prove(ir.combine<arith::AddIOp>(ir.input(K::Argument, 7, 32), arg),
            Profile::Parameter);
  assert(sorted && sorted->columns.front().second == arg);
  auto other = ir.input(K::Argument, 7, 32);
  auto mixedRow =
      prove(ir.combine<arith::AddIOp>(other, scaled), Profile::Parameter);
  assert(mixedRow &&
         mixedRow->emit(ir, mixedRow->offset) == ir.castWidth(other, 64));
  assert(mixedRow->emit(ir, mixedRow->lookup({K::Program, 0, 0})) ==
         ir.castWidth(arg, 64));
  auto symbolic = prove(scaled, Profile::Parameter);
  assert(symbolic && symbolic->symbolic() && symbolic->terms.size() == 1);
  assert(!prove(scaled, Profile::Integer));
  auto huge = value(int64_t{1} << 62);
  auto large = mul(arg, value((int64_t{1} << 62) + 2));
  auto small = mul(arg, huge);
  auto reducedPitch = ir.combine<arith::SubIOp>(large, small);
  auto reduced = prove(mul(pid, reducedPitch), Profile::Parameter);
  assert(reduced &&
         reduced->lookup({K::Program, 0, 0}).parameters.front() == 2);
  assert(!prove(ir.combine<arith::AddIOp>(large, small), Profile::Parameter));
  assert(!prove(mul(reducedPitch, arg), Profile::Parameter));
  // Each child fits, but the uncompressed product of the bounds does not.
  // Normalize both orientations and reject true overflow after compression.
  auto part = mul(arg, value(int64_t{1} << 61));
  auto one =
      ir.combine<arith::SubIOp>(ir.combine<arith::AddIOp>(part, arg), part);
  auto negativeStride = mul(pid, value(-3));
  for (Value product : {mul(one, negativeStride), mul(negativeStride, one)}) {
    auto row = prove(product, Profile::Parameter);
    assert(row && row->lookup({K::Program, 0, 0}).parameters.front() == -3);
  }
  assert(!prove(mul(part, mul(pid, value(4))), Profile::Parameter));
  assert(!prove(ir.combine<arith::SubIOp>(value(-1), value(INT64_MAX)),
                Profile::Parameter));
  auto mixedSum = ir.combine<arith::AddIOp>(pid, arg);
  auto cancel = [&](Value a, Value b) {
    return prove(mul(ir.combine<arith::SubIOp>(mixedSum, a), b),
                 Profile::Parameter);
  };
  for (auto reduced : {cancel(pid, pid), cancel(arg, arg)}) {
    assert(reduced && reduced->offset.is(0) && reduced->terms.size() == 1);
    assert(reduced->lookup({K::Program, 0, 0}) ==
           symbolic->lookup({K::Program, 0, 0}));
  }
  assert(!cancel(pid, arg) && !cancel(arg, pid));
  auto biased = ir.combine<arith::AddIOp>(scaled, arg);
  auto onlyArg = ir.combine<arith::SubIOp>(biased, scaled);
  auto restored = prove(mul(onlyArg, pid), Profile::Parameter);
  assert(restored && restored->terms.size() == 1 &&
         restored->terms.front().input == pid &&
         restored->terms.front().key == symbolic->terms.front().key &&
         restored->terms.front().coefficient ==
             symbolic->terms.front().coefficient);
  assert(!prove(mul(onlyArg, arg), Profile::Parameter));
  assert(!prove(ir.combine<arith::MulIOp>(arg, arg), Profile::Parameter));
  assert(!prove(ir.input(K::Argument, 1, 16), Profile::Parameter));
  assert(prove(ir.input(K::Argument, 1, 16), Profile::Integer));
  auto quotient = ir.input(K::Quotient, 1, 32, 4);
  assert(
      prove(quotient, Profile::Parameter)->lookup({K::Quotient, 1, 4}).is(1));
  // Integer callers specify the complete allowed-leaf set. Production loop
  // masks exclude divisions, while the generic decomposition retains its
  // contract.
  assert(prove(quotient, Profile::Integer)->lookup({K::Quotient, 1, 0}).is(1));
  // Axis legality belongs to the planner, before mathematical cancellation.
  auto split = ir.input(K::Quotient, 0, 32, 4);
  auto cancelled = ir.make<arith::SubIOp>(split, split);
  assert(ir.uses(cancelled).splits == 1);
  assert(prove(cancelled, Profile::Parameter)->terms.empty());
  auto pitch = ir.combine<arith::AddIOp>(arg, value(3));
  auto product = ir.combine<arith::MulIOp>(
      pitch, ir.combine<arith::AddIOp>(pid, value(4)));
  auto affine = prove(product, Profile::Parameter);
  assert(affine && affine->offset.constant == 12);
  assert(affine->offset.parameters.front() == 4);
  auto &coefficient = affine->lookup({K::Program, 0, 0});
  assert(coefficient.constant == 3 && coefficient.parameters.front() == 1);
  assert(!prove(ir.input(K::Remainder, 1, 32, 0), Profile::Parameter));
  for (auto profile : {Profile::Integer, Profile::Parameter}) {
    unsigned budget = 2;
    assert(
        !BatchAffineForm::project(ir, sub, budget, kBatchLoopLeaves, profile));
    assert(budget == 0);
    assert(!prove(ir.combine<arith::SubIOp>(value(-1), value(INT64_MIN)),
                  profile));
    assert(
        !prove(ir.combine<arith::MulIOp>(value(INT64_MAX), value(2)), profile));
  }
  assert(!ir.isLaneUniform(scaled, 0));
  assert(ir.isLaneUniform(scaled, 1));
  for (auto kind : {K::Unknown, K::Coordinate, K::Quotient, K::Remainder})
    assert(!ir.isLaneUniform(ir.input(kind, 1, 32), 0));
  for (bool bit : {false, true})
    assert(!ir.isLaneUniform(ir.constant(bit, 1), 0));
  assert(ir.isLaneUniform(iv, 0));
  // A shared DAG must not expand into 2^64 visits for any one query.
  auto shared = ir.input(K::Program, 1, 32);
  for (unsigned i = 0; i < 64; ++i)
    shared = ir.make<arith::MinSIOp>(shared, shared);
  assert(ir.isLaneUniform(shared, 0) && !ir.isLaneUniform(shared, 1));
  assert(ir.integerFacts(shared).range && !ir.integerFacts(shared).constant);
  assert(ir.integerFacts(shared).divisor == 1);
  assert(!ir.integerFacts(ir.combine<arith::AddIOp>(value(INT64_MAX), value(1)))
              .constant);
  assert(ir.integerFacts(value(-24)).divisor == 24);
  assert(ir.integerFacts(value(INT64_MIN)).divisor == 1);
  auto dynamic = mul(arg, value(12));
  auto mixed = ir.combine<arith::MinSIOp>(dynamic, value(18));
  assert(!ir.integerFacts(mixed).constant &&
         ir.integerFacts(mixed).divisor == 6);
  assert(ir.integerFacts(mul(dynamic, value(INT64_MAX))).divisor == INT64_MAX);
  auto negative = ir.castWidth(ir.constant(-1, 32), 64, false);
  assert(ir.integerFacts(negative).constant == UINT32_MAX);
  assert(ir.integerFacts(negative).range ==
         std::make_optional(std::pair<int64_t, int64_t>{0, UINT32_MAX}));
  auto narrow = ir.castWidth(value(UINT32_MAX), 32);
  assert(!ir.integerFacts(narrow).range &&
         ir.integerFacts(narrow).constant == -1);
  assert(ir.integerFacts(ir.input(K::Coordinate, 0, 32, 8)).range ==
         std::make_optional(std::pair<int64_t, int64_t>{0, 7}));
  auto singleton = ir.input(K::Coordinate, 1, 32, 1);
  assert(!ir.integerFacts(singleton).constant);
  auto span = ir.input(K::Coordinate, 1, 32, 13);
  for (int64_t a = -9; a <= 9; ++a) {
    auto x = ir.combine<arith::SubIOp>(span, value(5));
    auto y = ir.combine<arith::AddIOp>(span, value(a));
    auto check = [&](Value v, int64_t lo, int64_t hi) {
      assert(!ir.integerFacts(v).constant);
      assert(ir.integerFacts(v).range ==
             std::make_optional(std::make_pair(lo, hi)));
    };
    check(ir.combine<arith::AddIOp>(x, y), a - 5, 19 + a);
    check(ir.combine<arith::SubIOp>(x, y), -17 - a, 7 - a);
    check(ir.combine<arith::MinSIOp>(x, y), std::min<int64_t>(-5, a),
          std::min<int64_t>(7, a + 12));
    check(ir.combine<arith::MaxSIOp>(x, y), std::max<int64_t>(-5, a),
          std::max<int64_t>(7, a + 12));
    auto endpoints = std::minmax({-5 * a, -5 * (a + 12), 7 * a, 7 * (a + 12)});
    check(mul(x, y), endpoints.first, endpoints.second);
  }
  assert(!ir.integerFacts(mul(value(INT64_MIN), value(-1))).range);
  auto wide = ir.combine<arith::AddIOp>(ir.constant(INT32_MAX, 32),
                                        ir.constant(1, 32), 32);
  assert(ir.integerFacts(wide).constant == int64_t(INT32_MAX) + 1);
  assert(ir.integerFacts(mul(narrow, value(5))).constant == -5);
  assert(ir.integerFacts(mul(negative, value(-1))).constant ==
         -int64_t(UINT32_MAX));
}
