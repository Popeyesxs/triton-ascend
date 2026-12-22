// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchFactsJSON.h"
#include "TritonToGraph/BlockBatching/BatchPlan.h"
#include <cstdlib>
#include <iostream>
#include <optional>
#include <type_traits>
#include <utility>

using namespace mlir::triton::cfg;

template <typename T, typename = void> struct HasOperation : std::false_type {};
template <typename T>
struct HasOperation<T, std::void_t<decltype(std::declval<T>().operation)>>
    : std::true_type {};
static_assert(!HasOperation<BatchFacts::Access>::value,
              "owned access facts must not retain an IR operation");

static void check(bool ok, const char *message) {
  if (!ok) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

template <typename T, typename = void>
struct CanEncodeGuard : std::false_type {};
template <typename T>
struct CanEncodeGuard<T, std::void_t<decltype(&T::encodeGuard)>>
    : std::true_type {};
static_assert(!CanEncodeGuard<BatchGuardWriter>::value,
              "the executable guard requires final verification");
static_assert(!std::is_copy_constructible_v<BatchPlan>);

static void checkLoopWire(mlir::MLIRContext &context) {
  BatchLoopFact loop;
  loop.bits = 64;
  loop.projection = std::make_shared<BatchProjection>(&context);
  auto &ir = *loop.projection;
  loop.lower = ir.constant(INT64_MIN);
  loop.step = ir.constant(1);
  auto input = ir.input(BatchInput::Argument, 0, 64);
  loop.upper = input;
  for (unsigned i = 0; i < 767; ++i)
    loop.upper = ir.combine<mlir::arith::AddIOp>(loop.upper, loop.step);
  auto result = batchLoopJSON(loop);
  auto *object = result.getAsObject();
  check(object && object->getArray("lower") &&
            (*object->getArray("lower"))[1].getAsInteger() == INT64_MIN &&
            object->getArray("upper"),
        "the last legal depth and signed extrema must round-trip");
  loop.upper = ir.combine<mlir::arith::AddIOp>(loop.upper, loop.step);
  check(batchLoopText(loop) == "null" &&
            batchLoopJSON(loop).getAsNull().has_value(),
        "a depth refusal must not expose a partial loop");
  // A small SSA diamond can still overflow the v3 expansion budget.
  loop.upper = input;
  for (unsigned i = 0; i < 20; ++i)
    loop.upper = ir.combine<mlir::arith::AddIOp>(loop.upper, loop.upper);
  check(batchLoopText(loop) == "null", "charge expanded uses of shared SSA");
}

int main() {
  mlir::MLIRContext context;
  checkLoopWire(context);
  std::optional<BatchFacts> vv;
  {
    auto storage = std::make_shared<BatchProjection>(&context);
    auto &ir = *storage;
    BatchFacts::Access source;
    source.root = 2;
    source.bytes = 4;
    source.write = true;
    source.shape = {8};
    source.byteOffset = ir.input(BatchInput::Argument, 3, 64);
    source.pointerChecks = {source.byteOffset};
    // The wire order is innermost first, not numeric LoopId order.
    BatchLoopFact inner, outer;
    inner.projection = outer.projection = storage;
    inner.id = 7;
    outer.id = 2;
    inner.bits = outer.bits = 32;
    inner.lower = outer.lower = ir.constant(0, 32);
    inner.upper = outer.upper = ir.input(BatchInput::Argument, 4, 32);
    inner.step = outer.step = ir.constant(1, 32);
    source.loopIDs = {inner.id, outer.id};
    llvm::SmallVector<BatchFacts::Access, 0> accesses{source, source};
    accesses[1].joint.mask = ir.constant(0, 1);
    vv = BatchFacts::createChecked(
        std::move(accesses), llvm::SmallVector<BatchLoopFact, 0>{inner, outer},
        storage);
  }
  check(vv.has_value(), "sparse valid loop IDs must freeze");
  auto wire = batchEffectsJSON(*vv);
  auto *object = wire.getAsObject();
  auto *accesses = object->getArray("accesses");
  check(object->getInteger("version") == 2 && accesses->size() == 2,
        "legacy access protocol and member slots must remain intact");
  auto *covered = (*accesses)[1].getAsObject();
  check(covered->getInteger("root") == 2 &&
            covered->getBoolean("write") == true,
        "covered member must preserve its effect identity");
  check(covered->getArray("mask")->front().getAsString() == "false",
        "covered member suppresses only its redundant alias hull");
  check(covered->getArray("pointer_checks")->size() == 1,
        "covered member must still retain original pointer arithmetic");
  auto *loops = covered->getArray("loops");
  check((*loops)[0].getAsObject()->getInteger("id") == 7 &&
            (*loops)[1].getAsObject()->getInteger("id") == 2,
        "inner-to-outer loop order must not change");
  check(!(*loops)[0].getAsObject()->get("carriesValues"),
        "compiler-only facts must not leak into the runtime ABI");
  check(vv->loops().size() == 2 && vv->accesses().size() == 2,
        "one loop table must serve all original accesses and effects");
  check(vv->accesses()[1].loopIDs[0] == 7 &&
            vv->accesses()[1].loopIDs[1] == 2 &&
            vv->projection().binding(vv->findLoop(7)->upper).id == 4,
        "stable sparse IDs must survive source destruction");
  check(!vv->accesses()[1].mask && literal(vv->access(1).joint.mask) == 0,
        "guard normalization must not modify original facts");
  check(vv->loops()[0].id == 2 && vv->loops()[1].id == 7,
        "loop table order is independent of the access nesting order");
  BatchFacts::Access dangling;
  auto owner = std::make_shared<BatchProjection>(&context);
  auto borrowed = vv->access(0);
  borrowed.loopIDs.clear();
  check(!BatchFacts::createChecked({borrowed}, {}, owner),
        "the borrowed offset belongs to an older projection");
  borrowed.byteOffset = owner->constant(0);
  check(!BatchFacts::createChecked({borrowed}, {}, owner),
        "a pointer check cannot outlive its original block");
  borrowed.pointerChecks.clear();
  borrowed.mask = vv->projection().constant(0, 1);
  check(!BatchFacts::createChecked({borrowed}, {}, owner),
        "a predicate cannot be imported from another projection");
  borrowed.joint.mask = borrowed.mask;
  borrowed.mask = {};
  check(!BatchFacts::createChecked({borrowed}, {}, owner),
        "joint writes require the same projection");
  auto staleLoop = vv->loops().front();
  staleLoop.projection = owner;
  auto stale = batchLoopJSON(staleLoop);
  check(stale.getAsObject()->get("lower")->getAsNull().has_value(),
        "foreign loop values cannot be serialized as proof");
  check(!BatchFacts::createChecked({}, {staleLoop}, owner),
        "updating the owner cannot rebind old bounds");
  auto emptyLoop = batchLoopJSON({});
  check(emptyLoop.getAsObject()->get("step")->getAsNull().has_value(),
        "missing bounds have no serialized proof");
  dangling.joint.width = 2;
  check(!BatchFacts::createChecked({dangling}, {}, owner),
        "a joint store must carry its replacement byte offset");
  dangling.joint = {};
  dangling.loopIDs.push_back(9);
  check(!BatchFacts::createChecked({dangling}, {}, owner),
        "unknown loop ID must fail");
  auto facts = std::make_shared<const BatchFacts>(*vv);
  llvm::SmallVector<BatchAccessLayout, 0> layouts(2);
  BatchLayoutPlan shape;
  shape.projection = &facts->projection();
  for (auto &layout : layouts)
    layout.geometry = std::make_shared<const BatchLayoutPlan>(shape);
  layouts[0].accessID = 0;
  layouts[1].accessID = 1;
  using Strategy = BatchStrategy;
  const llvm::SmallVector<bool, 0> effects(2, false);
  const BatchLogicalAxis loopAxis{BatchLogicalAxis::Blocked, 7, 1, 1};
  auto planFor = [&](Strategy strategy, int axis, int64_t factor,
                     std::optional<BatchLogicalAxis> loop,
                     llvm::SmallVector<BatchAccessLayout, 0> layout,
                     llvm::SmallVector<bool, 0> obligations,
                     llvm::SmallVector<unsigned, 0> terminalReads = {}) {
    auto result = BatchPlan::createChecked(
        facts, axis, factor, strategy, loop, std::move(layout),
        {std::move(obligations), std::move(terminalReads)});
    if (!result.hasValue()) {
      check(result.status() == decltype(result)::Status::InternalError &&
                result.diagnostic().stage == "plan" &&
                !result.diagnostic().reason.empty(),
            "contradictory planner evidence is an internal error");
      return std::shared_ptr<const BatchPlan>{};
    }
    return std::move(result).takeValue();
  };
  {
    auto access = facts->access(0);
    access.shape = {2, 4};
    access.byteOffset = owner->constant(0);
    access.loopIDs.clear();
    access.mask = {};
    access.joint = {};
    access.pointerChecks = {access.byteOffset};
    auto source = BatchFacts::createChecked({access}, {}, owner);
    check(bool(source), "control source");
    auto fixture = std::make_shared<const BatchFacts>(*source);
    auto accepts = [&](BatchLayoutPlan trial) {
      llvm::SmallVector<BatchAccessLayout, 0> slots(1);
      slots.front().geometry = std::make_shared<const BatchLayoutPlan>(trial);
      auto result =
          BatchPlan::createChecked(fixture, 0, 2, Strategy::VectorLanes, {},
                                   std::move(slots), {{false}, {}});
      return result.hasValue();
    };
    BatchLayoutPlan base;
    base.gridAxis = 0;
    base.projection = &fixture->projection();
    base.shape = access.shape;
    base.localAxes = {0};
    base.tileExtent = 2;
    base.targetShape = {4, 4};
    base.action = BatchLayoutPlan::MemoryView;
    base.elementStride = owner->constant(4);
    base.linearMemoryView = true;
    check(accepts(base), "valid leading view");
    auto invalid = base;
    invalid.targetShape[1] = 7;
    check(!accepts(invalid), "cannot change the trailing dimension");
    invalid = base;
    invalid.elementStride = facts->projection().constant(4);
    check(!accepts(invalid), "stride must belong to the plan");
    invalid = base;
    invalid.tileExtent = 3;
    invalid.targetShape[0] = 6;
    check(!accepts(invalid), "tile must be the fused source extent");
    invalid = base;
    invalid.targetShape = {4};
    invalid.localAxes = {0, 0};
    check(!accepts(invalid), "axes must not repeat");
    invalid.localAxes = {0, 9};
    check(!accepts(invalid), "axes must be in range");
    base.action = BatchLayoutPlan::PointwiseRegion;
    base.localAxes = {1};
    base.tileExtent = 4;
    base.targetShape = {2, 8};
    check(accepts(base), "valid column view");
  }
  auto foreign = layouts;
  BatchProjection otherGeneration(&context);
  check(!planFor(Strategy::VectorLanes, 1, 4, loopAxis, {{}, {}}, effects),
        "missing geometry cannot be bound");
  shape.projection = &otherGeneration;
  foreign[1].geometry = std::make_shared<const BatchLayoutPlan>(shape);
  check(!planFor(Strategy::VectorLanes, 1, 4, loopAxis, foreign, effects),
        "projected values must belong to the accepted source generation");
  auto program =
      planFor(Strategy::VectorLanes, 1, 4, loopAxis, layouts, effects);
  auto sequential =
      planFor(Strategy::SequentialLoop, 1, 4, loopAxis, {}, effects);
  check(program && sequential && !program->groupedLoop() &&
            program->logicalAxis()->loopID == 7 && program->factor() == 4 &&
            !program->preservesGrid() && program->hiddenExtentCount() == 3 &&
            sequential->groupedLoop()->id == 7 && sequential->preservesGrid() &&
            sequential->hiddenExtentCount() == 0,
        "lowering and guard must use the accepted coordinates and derived ABI");
  check(!planFor(Strategy::VectorLanes, 3, 4, {}, layouts, effects) &&
            !planFor(Strategy::VectorLanes, 0, 1, {}, layouts, effects) &&
            !planFor(Strategy::VectorLanes, 0, 4, {}, {}, effects) &&
            !planFor(Strategy::SequentialLoop, 0, 4, {}, {}, effects) &&
            !planFor(Strategy::SequentialLoop, 0, 4, loopAxis, {}, effects),
        "invalid axes, factors, missing layouts or loop coordinates must fail");
  auto badLoop = loopAxis;
  badLoop.loopID = 99;
  check(!planFor(Strategy::SequentialLoop, 1, 4, badLoop, {}, effects),
        "an unknown grouped loop must fail");
  auto invalidEffects = effects;
  invalidEffects[1] = true; // A store cannot be an invariant load.
  check(!planFor(Strategy::VectorLanes, 0, 4, {}, layouts, {false}),
        "an incomplete effect mapping cannot be published");
  check(
      !planFor(Strategy::VectorLanes, 0, 4, {}, layouts, invalidEffects) &&
          !planFor(Strategy::SequentialLoop, 1, 4, loopAxis, {}, effects, {2}),
      "inconsistent effect identity and terminal read IDs must fail");
  auto matrix = planFor(Strategy::MatrixBatch, 0, 4, {}, layouts, effects);
  auto spatial = planFor(Strategy::MatrixSpatial, 0, 4, {}, {}, effects);
  auto cloned = planFor(Strategy::MatrixStaticLanes, 0, 4, {}, {}, effects);
  check(matrix && spatial && cloned && matrix->isMatrix() &&
            !program->isMatrix() && !spatial->preservesGrid() &&
            cloned->hiddenExtentCount() == 3,
        "matrix and vector plans must share the grid and hidden ABI model");
  check(!planFor(Strategy::MatrixBatch, 0, 4, {}, {}, effects) &&
            !planFor(Strategy::MatrixSpatial, 0, 4, {}, layouts, effects) &&
            !planFor(Strategy::MatrixStaticLanes, 0, 4, {}, {}, invalidEffects),
        "invalid layouts or effect evidence must not form matrix plans");
  BatchEffects owned{effects, {1}};
  const auto *storage = owned.invariantLoads.data();
  auto readStorage = owned.terminalReads.data();
  layouts[1].accessID = 0;
  auto refused =
      BatchPlan::createChecked(facts, 1, 4, Strategy::VectorLanes, {},
                               std::move(layouts), std::move(owned));
  check(!refused.hasValue() &&
            refused.status() == decltype(refused)::Status::InternalError &&
            refused.diagnostic().sourceID == 1 &&
            owned.invariantLoads.data() == storage &&
            owned.terminalReads.data() == readStorage &&
            owned.invariantLoads.size() == 2 &&
            owned.terminalReads.front() == 1,
        "a refused plan must leave the source proof available for diagnostics");
  layouts[1].accessID = 1;
  auto frozen = BatchPlan::createChecked(facts, 1, 4, Strategy::VectorLanes, {},
                                         std::move(layouts), std::move(owned));
  check(frozen.hasValue(), "valid proof must freeze");
  auto accepted = std::move(frozen).takeValue();
  check(accepted && accepted->effects().invariantLoads.data() == storage &&
            accepted->effects().terminalReads.data() == readStorage,
        "freezing transfers evidence storage into the shared accepted plan");
  vv.reset();
  facts.reset();
  check(program->facts().accesses().size() == 2 &&
            sequential->groupedLoop()->id == 7,
        "accepted plans must own facts independently of the analysis producer");
  std::cout << "owned effect projection regressions passed\n";
}
