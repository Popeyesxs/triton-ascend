// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/Analysis/AffineCoefficient.h"
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include "TritonToGraph/BlockBatching/BatchLoopLegality.h"
#include <cassert>
#include <limits>

using namespace mlir::triton::cfg;
using mlir::ArrayAttr;
using Profile = BatchAffineForm::Profile;

static void checkCoefficients() {
  BatchCoefficient stride{6, {{{7, 32}, -4}}};
  BatchCoefficient half{3, {{{7, 32}, -2}}};
  auto value = stride.emit([](int64_t n) { return n; },
                           [](int64_t id, unsigned bits) -> int64_t {
                             assert(id == 7 && bits == 32);
                             return 5;
                           },
                           [](llvm::StringRef name, int64_t x, int64_t y) {
                             return name == "muli" ? x * y : x + y;
                           });
  assert(value == -14);
  assert(stride.divide(2) == half && !stride.divide(3) && !stride.divide(0));
}

static void checkLoopDistributions(mlir::MLIRContext &context) {
  auto c = [&](int64_t n) { return guard::leaf(&context, "const", n, 32); };
  auto pid = guard::leaf(&context, "pid", 0, 32);
  auto grid = guard::leaf(&context, "grid", 0, 32);
  BatchLoopFact loop{7,
                     32,
                     guard::arithmetic("muli", 32, pid, c(4)),
                     c(128),
                     guard::arithmetic("muli", 32, grid, c(4)),
                     true};
  auto check = [&](BatchLogicalAxis::Distribution distribution, int64_t chunk,
                   BatchSchedule schedule) {
    auto proof = normalizeBatchLoopCoordinates(loop, 0);
    assert(proof.hasValue());
    auto axis = std::move(proof).takeValue();
    assert(axis.distribution == distribution && axis.chunk == chunk);
    assert(selectBatchLoopLowering(&loop, &axis, 3) == schedule);
  };
  check(BatchLogicalAxis::Cyclic, 4, BatchSchedule::SequentialIterations);
  loop.step = guard::arithmetic("muli", 32, grid, c(2));
  assert(!normalizeBatchLoopCoordinates(loop, 0).hasValue());

  loop.step = c(1);
  auto next = guard::arithmetic("addi", 32, pid, c(1));
  loop.upper = guard::arithmetic(
      "minsi", 32, guard::arithmetic("muli", 32, next, c(4)), c(128));
  check(BatchLogicalAxis::Blocked, 1, BatchSchedule::ProgramLanes);
  loop.lower = guard::arithmetic("muli", 32, c(4), pid);
  next = guard::arithmetic("addi", 32, c(1), pid);
  loop.upper = guard::arithmetic("minsi", 32, c(128),
                                 guard::arithmetic("muli", 32, c(4), next));
  check(BatchLogicalAxis::Blocked, 1, BatchSchedule::ProgramLanes);
  loop.lower = guard::arithmetic("muli", 32, c(8), pid);
  auto mismatch = normalizeBatchLoopCoordinates(loop, 0);
  assert(!mismatch.hasValue() &&
         mismatch.diagnostic().reason == "UNPROVEN_LANE_SEGMENT_BOUND");
  loop.lower = c(0);
  assert(!normalizeBatchLoopCoordinates(loop, 0).hasValue());
  loop.upper = c(128);
  check(BatchLogicalAxis::Blocked, 1, BatchSchedule::SequentialIterations);
}

static void checkLoopArithmetic(mlir::MLIRContext &context) {
  using Result = BatchLoopArithmetic;
  auto c = [&](int64_t n) { return guard::leaf(&context, "const", n, 64); };
  BatchLoopFact loop{0, 64, c(2), c(10), c(3)};
  auto check = [&](Result expected, std::optional<int64_t> trips) {
    auto [status, count] = BatchLoopConstants::get(loop).checkGrouping(3);
    assert(status == expected && count == trips);
    assert(batchLoopIterationArithmetic(loop, 3) == status);
  };
  check(Result::StaticSafe, 3);
  loop.upper = c(2);
  check(Result::StaticSafe, 0);
  loop.upper = guard::leaf(&context, "arg", 0, 64);
  check(Result::NeedsRuntimeGuard, {});
  loop.step = c(INT64_MAX / 3 + 1);
  check(Result::Unsafe, {});
  loop = {0, 32, c(INT32_MIN), c(0), guard::leaf(&context, "arg", 0, 32)};
  check(Result::Unsafe, {});
  loop = {0, 64, c(INT64_MIN), c(INT64_MAX), c(1)};
  check(Result::Unsafe, {});
  assert(!batchLoopConstantTripCount(loop));
  loop.step = c(3);
  check(Result::Unsafe, {});
  // A representable trip count alone does not prove grouped arithmetic safe.
  assert(batchLoopConstantTripCount(loop) ==
         static_cast<int64_t>(UINT64_MAX / 3));
}

int main() {
  mlir::MLIRContext context;
  checkLoopArithmetic(context);
  checkCoefficients();
  checkLoopDistributions(context);
  auto value = [&](int64_t n) { return guard::leaf(&context, "const", n, 64); };
  auto arg = guard::leaf(&context, "arg", 1, 32);
  auto pid = guard::leaf(&context, "pid", 0, 32);
  auto sub = guard::arithmetic("subi", 64, pid, pid);
  auto range = guard::arithmetic("range", 32, value(0), pid);
  assert(range != guard::arithmetic("addi", 32, value(0), pid));
  assert(guard::op(range) == "addi");
  auto iv = guard::leaf(&context, "iv", 2, 32);
  BatchLoopFact loop{2, 32, pid, value(12), value(1)};
  auto normalized = normalizeBatchAccessOnLogicalAxis(iv, iv, loop);
  assert(normalized.first == normalized.second &&
         normalized.first == guard::arithmetic("addi", 32, pid, iv));
  loop.lower = {};
  assert(!normalizeBatchAccessOnLogicalAxis(iv, loop));
  auto prove = [](ArrayAttr expr, Profile profile) {
    unsigned budget = 256;
    return BatchAffineForm::fromExpr(expr, budget, kAddressLeaves, profile);
  };
  // At zero weight, integer loop proofs still observe the key. Parameter
  // layout proofs cancel it before multiplying sparse coordinate expressions.
  assert(prove(sub, Profile::Integer)->terms.size() == 1);
  assert(prove(sub, Profile::Parameter)->terms.empty());
  auto many = value(0);
  for (int i = 0; i < 32; ++i)
    many = guard::arithmetic("addi", 64, many,
                             guard::leaf(&context, "coord", i, 32));
  assert(prove(many, Profile::Parameter)->terms.size() == 32);
  many = guard::arithmetic("addi", 64, many, pid);
  assert(!prove(many, Profile::Parameter));
  assert(prove(many, Profile::Integer)->terms.size() == 33);
  assert(!prove(guard::arithmetic("subi", 64, many, pid), Profile::Parameter));
  auto coord = guard::leaf(&context, "coord", 0, 32, 16);
  auto project = [&](ArrayAttr x) {
    unsigned budget = 4096;
    return BatchAffineForm::fromExpr(x, budget, kAddressLeaves,
                                     Profile::Coordinates, 1);
  };
  auto mul = [&](ArrayAttr a, ArrayAttr b) {
    return guard::arithmetic("muli", 64, a, b);
  };
  assert(project(mul(arg, arg))->terms.empty());
  assert(project(mul(coord, value(4)))->lookup({"coord", 0, 0}).is(4));
  assert(
      !project(mul(coord, guard::arithmetic("addi", 64, value(2), value(2)))));
  assert(!project(mul(coord, arg)));
  assert(project(mul(guard::arithmetic("subi", 64, coord, coord), arg))
             ->terms.empty());
  assert(project(mul(guard::leaf(&context, "coord", 1, 32, 8), arg))
             ->terms.empty());
  auto scaled = guard::arithmetic("muli", 64, pid, arg);
  auto symbolic = prove(scaled, Profile::Parameter);
  assert(symbolic && symbolic->symbolic() && symbolic->terms.size() == 1);
  assert(!prove(scaled, Profile::Integer));
  auto huge = value(int64_t{1} << 62);
  auto large = mul(arg, value((int64_t{1} << 62) + 2));
  auto small = mul(arg, huge);
  auto reducedPitch = guard::arithmetic("subi", 64, large, small);
  auto reduced = prove(mul(pid, reducedPitch), Profile::Parameter);
  assert(reduced && reduced->lookup({"pid", 0, 0}).parameters.at({1, 32}) == 2);
  assert(
      !prove(guard::arithmetic("addi", 64, large, small), Profile::Parameter));
  assert(!prove(mul(reducedPitch, arg), Profile::Parameter));
  auto mixedSum = guard::arithmetic("addi", 64, pid, arg);
  auto cancel = [&](ArrayAttr a, ArrayAttr b) {
    return prove(mul(guard::arithmetic("subi", 64, mixedSum, a), b),
                 Profile::Parameter);
  };
  for (auto reduced : {cancel(pid, pid), cancel(arg, arg)}) {
    assert(reduced && reduced->offset.is(0) && reduced->terms.size() == 1);
    assert(reduced->lookup({"pid", 0, 0}) == symbolic->lookup({"pid", 0, 0}));
  }
  assert(!cancel(pid, arg) && !cancel(arg, pid));
  auto biased = guard::arithmetic("addi", 64, scaled, arg);
  auto onlyArg = guard::arithmetic("subi", 64, biased, scaled);
  assert(prove(mul(onlyArg, pid), Profile::Parameter)->terms ==
         symbolic->terms);
  assert(!prove(mul(onlyArg, arg), Profile::Parameter));
  assert(!prove(guard::arithmetic("muli", 64, arg, arg), Profile::Parameter));
  assert(!prove(guard::leaf(&context, "arg", 1, 16), Profile::Parameter));
  assert(prove(guard::leaf(&context, "arg", 1, 16), Profile::Integer));
  auto quotient = guard::leaf(&context, "pid_div", 1, 32, 4);
  assert(prove(quotient, Profile::Parameter)->terms.count({"pid_div", 1, 4}) ==
         1);
  // Integer callers specify the complete allowed-leaf set. Production loop
  // masks exclude divisions, while the generic decomposition retains its
  // contract.
  assert(prove(quotient, Profile::Integer)->terms.count({"pid_div", 1, 0}) ==
         1);
  // Axis legality belongs to the planner, before mathematical cancellation.
  auto split = guard::leaf(&context, "pid_div", 0, 32, 4);
  auto cancelled = guard::arithmetic("subi", 32, split, split);
  assert(guard::contains(cancelled, "pid_div", 0));
  assert(prove(cancelled, Profile::Parameter)->terms.empty());
  auto pitch = guard::arithmetic("addi", 64, arg, value(3));
  auto product = guard::arithmetic(
      "muli", 64, pitch, guard::arithmetic("addi", 64, pid, value(4)));
  auto affine = prove(product, Profile::Parameter);
  assert(affine && affine->offset.constant == 12);
  assert(affine->offset.parameters.at({1, 32}) == 4);
  auto &coefficient = affine->lookup({"pid", 0, 0});
  assert(coefficient.constant == 3 && coefficient.parameters.at({1, 32}) == 1);
  assert(
      !prove(guard::leaf(&context, "pid_rem", 1, 32, 0), Profile::Parameter));
  for (auto profile : {Profile::Integer, Profile::Parameter}) {
    unsigned budget = 2;
    assert(!BatchAffineForm::fromExpr(sub, budget, kBatchLoopLeaves, profile));
    assert(budget == 0);
    assert(!prove(guard::arithmetic("subi", 64, value(-1), value(INT64_MIN)),
                  profile));
    assert(!prove(guard::arithmetic("muli", 64, value(INT64_MAX), value(2)),
                  profile));
  }
  assert(!guard::isLaneUniform(scaled, 0));
  assert(guard::isLaneUniform(scaled, 1));
  for (auto name : {"unknown", "coord", "true", "false", "pid_div", "pid_rem"})
    assert(!guard::isLaneUniform(guard::leaf(&context, name, 1, 32), 0));
  assert(guard::isLaneUniform(iv, 0));
  // A shared DAG must not expand into 2^64 visits for any one query.
  auto shared = guard::leaf(&context, "pid", 1, 32);
  for (unsigned i = 0; i < 64; ++i)
    shared = guard::arithmetic("minsi", 32, shared, shared);
  assert(guard::isLaneUniform(shared, 0) && !guard::isLaneUniform(shared, 1));
  assert(guard::rangeOf(shared) && !guard::constant(shared));
  assert(guard::largestKnownDivisor(shared) == 1);
  assert(!guard::constant(
      guard::arithmetic("addi", 64, value(INT64_MAX), value(1))));
  assert(guard::largestKnownDivisor(value(-24)) == 24);
  assert(guard::largestKnownDivisor(value(INT64_MIN)) == 1);
  auto dynamic = mul(arg, value(12));
  auto mixed = guard::arithmetic("minsi", 64, dynamic, value(18));
  assert(!guard::constant(mixed) && guard::largestKnownDivisor(mixed) == 6);
  assert(guard::largestKnownDivisor(mul(dynamic, value(INT64_MAX))) ==
         INT64_MAX);
  auto negative = guard::extend("extui", 64, value(-1), 32);
  assert(guard::constant(negative) == UINT32_MAX);
  assert(guard::rangeOf(negative) ==
         std::make_optional(std::pair<int64_t, int64_t>{0, UINT32_MAX}));
  auto narrow = guard::extend("trunci", 32, value(UINT32_MAX), 64);
  assert(!guard::rangeOf(narrow) && guard::constant(narrow) == -1);
  assert(guard::rangeOf(guard::leaf(&context, "coord", 0, 32, 8)) ==
         std::make_optional(std::pair<int64_t, int64_t>{0, 7}));
  auto straight = isSafeToBatchLoop(nullptr, 0);
  assert(straight.hasValue() && !std::move(straight).takeValue());
  BatchLoopFact invalid;
  auto refusal = isSafeToBatchLoop(&invalid, 0);
  assert(!refusal.hasValue() &&
         refusal.diagnostic().reason == "UNPROVEN_LOOP_COALESCING");
}
