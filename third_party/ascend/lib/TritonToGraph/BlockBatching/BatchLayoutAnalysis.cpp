// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include "TritonToGraph/BlockBatching/BatchLayoutPlan.h"
#include "TritonToGraph/BlockBatching/BatchLoopSchedule.h"
#include "TritonToGraph/BlockBatching/ShapeModels.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"
#include <tuple>
#include <utility>
namespace mlir::triton::cfg {
namespace {
using Form = BatchAffineForm;
using K = BatchInput;
using Key = BatchAffineForm::Key;
using Bridge = BatchLayoutPlan::Bridge;
} // namespace

const Form *BatchLayoutPlanner::form(Value v, bool address) {
  auto [it, fresh] = (address ? addresses : directions).try_emplace(v);
  if (fresh) {
    unsigned budget = address ? 512 : 256;
    it->second = address ? Form::project(ir, v, budget, kAddressLeaves,
                                         Form::Profile::Parameter)
                         : Form::project(ir, v, budget, kBatchLoopLeaves,
                                         Form::Profile::Integer);
  }
  return it->second ? &*it->second : nullptr;
}

void BatchLayoutPlanner::conjuncts(Value mask, SmallVectorImpl<Value> &out) {
  if (!mask)
    return;
  if (auto both = mask.getDefiningOp<arith::AndIOp>()) {
    for (Value operand : both->getOperands())
      conjuncts(operand, out);
    return;
  }
  // Ignore -1 < x for direction matching only. Original width and mask
  // remain in the guard, including parameters and moving inductions.
  auto cmp = mask.getDefiningOp<arith::CmpIOp>();
  if (cmp && cmp.getPredicate() == arith::CmpIPredicate::slt &&
      literal(cmp.getLhs()) == -1) {
    auto uses = ir.uses(cmp.getRhs());
    auto *rhs = uses.induction || uses.parameter ? nullptr : form(cmp.getRhs());
    if (rhs && rhs->offset.constant >= 0 &&
        llvm::all_of(rhs->terms,
                     [](const auto &t) { return t.coefficient.constant >= 0; }))
      return;
  }
  out.push_back(mask);
}

// The cyclic schedule already absorbed pid*R. Other physical views use
// the widened difference from the original loop lower bound.
Value batchViewInduction(const BatchLoopFact &loop,
                         const BatchLogicalAxis *axis) {
  auto &ir = *loop.projection;
  Value iv = ir.input(K::Induction, loop.id, loop.bits);
  if (literal(loop.lower) == 0 ||
      (axis && axis->loopID == loop.id &&
       axis->distribution == BatchLogicalAxis::Cyclic))
    return iv;
  return ir.combine<arith::SubIOp>(iv, loop.lower);
}

struct BatchLayoutPlanner::LayoutProof {
  BatchLayoutPlanner &planner;
  BatchLayoutPlan &plan;
  const BatchFacts::Access &fact;
  int64_t factor;
  bool emit;
  const BatchLogicalAxis *logical;
  BatchProjection &ir = planner.ir;
  unsigned fused = 0;
  bool multiAxisProven = false, canLowerMasks = true;

  // Wide lanes can replay signed predicates and scalar bounds, without
  // narrowing or zero extension of an original intermediate.
  static bool canLower(const BatchUses &u) {
    return !u.unknown && !u.induction && !u.zeroExtendOrTruncate &&
           !u.unsignedLessThan;
  }

  // A coordinate bound singles out a program axis before byte scaling.
  const Form *bindProgramDirection(Value predicate) {
    auto cmp = predicate.getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt)
      return nullptr;
    auto upper = ir.uses(cmp.getRhs());
    if (upper.coordinates || upper.programs)
      return nullptr;
    auto *form = planner.form(cmp.getLhs());
    if (!form)
      return nullptr;
    int64_t extent = 1;
    SmallVector<int64_t> axes, shape, weights;
    for (const auto &[key, input, coefficient] : form->terms) {
      auto [kind, id, divisor] = key;
      int64_t value = coefficient.constant;
      if (!value)
        continue;
      if (kind == K::Coordinate && value > 0) {
        if (id < 0 || static_cast<uint64_t>(id) >= plan.shape.size() ||
            plan.shape[id] <= 0 ||
            llvm::MulOverflow(extent, plan.shape[id], extent))
          return nullptr;
        fused |= 1u << id;
        axes.push_back(id);
        shape.push_back(plan.shape[id]);
        weights.push_back(value);
      } else if (kind != K::Induction &&
                 key != Key{K::Program, plan.gridAxis, 0})
        return nullptr;
    }
    if (axes.empty() || weights != mlir::computeStrides(shape) ||
        form->lookup({K::Program, plan.gridAxis, 0}).constant != extent)
      return nullptr;
    plan.localAxes = std::move(axes);
    plan.tileExtent = extent;
    plan.origin = form->offset.constant;
    plan.upper = cmp.getRhs();
    multiAxisProven =
        plan.localAxes.size() == 1 || ir.uses(cmp.getLhs()).group == fused;
    canLowerMasks &= canLower(upper) && !upper.booleanOp && !upper.splits;
    return form;
  }

  // Only after the direction and stride checks can byte coefficients become
  // element offsets. Preserve the reason, action and partial proof on refusal.
  const char *planElementLayout(const Form &address, const Form &direction,
                                const BatchCoefficient &byteStride,
                                int64_t total) {
    plan.maskClass = BatchLayoutPlan::LinearPrefix;
    auto origin = address.offset.divide(fact.bytes);
    auto stride = byteStride.divide(fact.bytes);
    if (!origin || !stride)
      return "NON_ELEMENT_ALIGNED_LAYOUT";
    plan.elementStride = address.emit(ir, *stride);
    plan.symbolic = !address.columns.empty();
    // Parameter forms omit zero rows. Only a second grid axis adds a
    // uniform row origin to a rank-one tile.
    bool rowVector = fact.shape.size() == 1 && fact.loopIDs.empty() &&
                     llvm::any_of(address.terms, [&](const auto &term) {
                       auto [kind, id, divisor] = term.key;
                       return kind == K::Program && id != plan.gridAxis;
                     });
    bool contiguous = (plan.column() || rowVector) && stride->is(1);
    auto unsupported = [&]() {
      plan.symbolicBridge = Bridge::Unsupported;
      return "SYMBOLIC_LAYOUT_BRIDGE_UNSUPPORTED";
    };
    if (plan.symbolic && !plan.leading() && !contiguous)
      return unsupported();

    // Keep the full magnitude bound even if some terms preclude a simple view.
    auto magnitudeOf = [](int64_t n) {
      return n < 0 ? -__int128(n) : __int128(n);
    };
    __int128 maxCoordinate = (__int128(INT32_MAX) + factor) * plan.tileExtent;
    __int128 magnitude =
        maxCoordinate * stride->constant + magnitudeOf(origin->constant);
    bool simple = (plan.leading() || plan.column()) && fact.shape.size() <= 3;
    if (simple && canLowerMasks)
      plan.targetShape = plan.viewShape(total);
    auto &base = plan.scalarOffset;
    auto &offset = plan.tensorOffset;
    auto scale = [&](Value v, const BatchCoefficient &weight) {
      return weight.is(1)
                 ? v
                 : ir.combine<arith::MulIOp>(v, address.emit(ir, weight));
    };
    if (emit && plan.canMaterialize()) {
      base = ir.combine<arith::MulIOp>(ir.input(K::Program, plan.gridAxis),
                                       ir.constant(total));
      plan.local = offset =
          ir.input(K::Coordinate, plan.localAxes.front(), 32, total);
      plan.logical =
          plan.origin
              ? ir.combine<arith::AddIOp>(base, ir.constant(plan.origin))
              : base;
      // A moving mask uses the same widened IVs, independently of the pointer.
      plan.shifted = plan.logical;
      if (!fact.loopIDs.empty())
        for (const auto &[key, input, weight] : direction.terms) {
          auto [kind, id, extent] = key;
          if (kind == K::Induction && weight.constant) {
            Value iv =
                batchViewInduction(*planner.source.findLoop(id), logical);
            plan.shifted =
                ir.combine<arith::AddIOp>(plan.shifted, scale(iv, weight));
          }
        }
      if (!stride->is(1)) {
        base = ir.combine<arith::MulIOp>(base, plan.elementStride);
        offset = ir.combine<arith::MulIOp>(offset, plan.elementStride);
      }
      if (!origin->is(0))
        base = ir.combine<arith::AddIOp>(base, address.emit(ir, *origin));
    }
    // BatchInput order fixes the ABI order, then axis and divisor.
    for (const auto &[key, input, coefficient] : address.terms) {
      auto [kind, id, divisor] = key;
      if (key == Key{K::Program, plan.gridAxis, 0} ||
          (kind == K::Coordinate && uint64_t(id) < 32 && (fused & (1u << id))))
        continue;
      auto scaled = coefficient.divide(fact.bytes);
      if (!scaled) {
        simple = false;
        continue;
      }
      // A closed unit-column region may retain dynamic pitches. Loop induction
      // offsets and uniform program splits carry their own runtime proofs.
      bool division = kind == K::Quotient || kind == K::Remainder;
      if (kind != K::Induction && !division && !contiguous &&
          !scaled->parameters.empty())
        simple = false;
      plan.symbolic |= division;
      magnitude += (__int128(INT32_MAX) + 1) * magnitudeOf(scaled->constant);
      if (kind == K::Induction)
        plan.loopUnitsMatch &=
            origin->is(0) && (stride->is(1) || *scaled == *stride);
      if (!base || !simple)
        continue;
      Value v = input;
      if (kind == K::Coordinate) {
        auto dim = plan.mappedAxis(id);
        if (!dim)
          return "STRIDE_CHAIN_UNPROVEN";
        v = ir.input(kind, *dim, 32, plan.targetShape[*dim]);
      } else if (kind == K::Induction)
        v = batchViewInduction(*planner.source.findLoop(id), logical);
      Value &part = kind == K::Coordinate ? offset : base;
      part = ir.combine<arith::AddIOp>(part, scale(v, *scaled));
    }
    __int128 maxIndex = maxCoordinate + plan.origin;
    if ((!plan.symbolic && magnitude * fact.bytes > INT64_MAX) ||
        maxIndex > INT64_MAX || maxIndex < INT64_MIN)
      return "NEW_BYTE_ENDPOINT_UNPROVEN";
    if (plan.symbolic) {
      if (!simple)
        return unsupported();
      plan.symbolicBridge = Bridge::Proven;
    }
    plan.linearMemoryView = simple;
    plan.action = plan.localAxes.front() == 0 && !(rowVector && contiguous)
                      ? BatchLayoutPlan::MemoryView
                      : BatchLayoutPlan::PointwiseRegion;
    return plan.symbolic ? "PROVEN_SYMBOLIC_STRIDE_CHAIN"
                         : "PROVEN_DIRECTION_AND_STRIDE_CHAIN";
  }

  const char *planAccess(const Input &input) {
    if (!fact.loopIDs.empty() && !input.offset)
      return "LOOP_ORIGIN_UNPROVEN";
    unsigned bit = 1u << plan.gridAxis;
    auto offsetUses = ir.uses(input.offset);
    // Even a repeated SSA predicate counts twice.
    const Form *direction = nullptr;
    auto maskUses = ir.uses(input.mask);
    bool invalid = maskUses.unknown;
    unsigned residualAxes = 0;
    for (Value predicate : planner.clauses.find(input.mask)->second) {
      auto uses = ir.uses(predicate);
      if (!(uses.programs & bit)) {
        residualAxes |= uses.coordinates;
        canLowerMasks &= canLower(uses) && !(uses.splits & bit);
        plan.residualMasks.push_back(predicate);
      } else if (direction)
        invalid = true;
      else {
        direction = bindProgramDirection(predicate);
        invalid |= !direction;
      }
    }
    if (!(offsetUses.programs & bit)) {
      plan.maskClass = BatchLayoutPlan::Shared;
      return "SHARED_ACCESS";
    }
    if (invalid)
      return "MASK_NOT_INTERVAL_OR_RECTANGLE";
    if (!direction) {
      if (maskUses.programs & bit)
        return "DIRECTION_UNPROVEN";
      plan.maskClass = BatchLayoutPlan::Independent;
      return "ALREADY_STRUCTURED";
    }
    int64_t total;
    if (llvm::MulOverflow(plan.tileExtent, factor, total) ||
        total > kMaxBatchTileElements)
      return "ANALYSIS_BUDGET_EXCEEDED";
    if (!multiAxisProven)
      return "MULTI_AXIS_PROVENANCE_UNPROVEN";
    // Selected-axis splits remain illegal even after cancellation.
    auto *address = planner.form(input.offset, true);
    // A coupled column tail with an unproved parameterized pitch cannot
    // safely fall back to a full-tile read/select/write.
    if (!address && !plan.leading() && offsetUses.parameter)
      plan.symbolicBridge = Bridge::Unknown;
    if (!address || (offsetUses.splits & bit))
      return "STRIDE_CHAIN_UNPROVEN";
    Key unit{K::Coordinate, plan.localAxes.back(), 0};
    const auto &stride = address->lookup(unit);
    if (stride.parameters.empty() && stride.constant <= 0)
      return "STRIDE_CHAIN_UNPROVEN";
    // All nonzero grid and local terms share the last coordinate's byte
    // stride. The mask IV may move independently of the pointer.
    for (const auto &[key, input, coefficient] : direction->terms) {
      if (key == unit || !coefficient.constant ||
          std::get<0>(key) == K::Induction)
        continue;
      if (!(address->lookup(key).divide(coefficient.constant) == stride))
        return "STRIDE_CHAIN_UNPROVEN";
    }
    if (residualAxes & fused)
      return "MASK_NOT_INTERVAL_OR_RECTANGLE";
    return planElementLayout(*address, *direction, stride, total);
  }
};

BatchLayoutPlanner::BatchLayoutPlanner(const BatchFacts &facts)
    : source(facts), ir(facts.projection()) {
  // Axis and factor are common to one plan() call. Effect identity, source
  // location and control context stay per access, outside the geometry key.
  using Geometry =
      std::tuple<Value, Value, ArrayRef<int64_t>, unsigned, ArrayRef<unsigned>>;
  DenseMap<Geometry, unsigned> first;
  // The mask and offset use the same SCF induction variables and origins.
  IRMapping logical;
  for (const auto &fact : facts.accesses()) {
    if (ir.uses(fact.mask).induction || ir.uses(fact.byteOffset).induction)
      for (unsigned id : llvm::reverse(fact.loopIDs))
        bindBatchLogicalAxis(*facts.findLoop(id), logical);
    Value offset = ir.remap(fact.byteOffset, logical);
    Value mask = ir.remap(fact.mask, logical);
    auto [entry, fresh] = clauses.try_emplace(mask);
    if (fresh)
      conjuncts(mask, entry->second);
    Geometry key{offset, mask, fact.shape, fact.bytes, fact.loopIDs};
    unsigned owner = first.try_emplace(key, inputs.size()).first->second;
    inputs.push_back({fact, offset, mask, owner});
  }
}

SmallVector<BatchAccessLayout, 0>
BatchLayoutPlanner::plan(int axis, int64_t factor, bool emit,
                         const BatchLogicalAxis *logical) {
  SmallVector<BatchAccessLayout, 0> plans(inputs.size());
  for (auto [id, input] : llvm::enumerate(inputs)) {
    auto &slot = plans[id];
    slot.accessID = id;
    if (id != input.first) {
      slot.geometry = plans[input.first].geometry;
      continue;
    }
    auto plan = std::make_shared<BatchLayoutPlan>();
    plan->projection = &ir;
    plan->gridAxis = axis;
    plan->shape = input.fact.shape;
    plan->reason =
        LayoutProof{*this, *plan, input.fact, factor, emit, logical}.planAccess(
            input);
    if (!plan->linearMemoryView)
      plan->targetShape.clear();
    slot.geometry = std::move(plan);
  }
  return plans;
}
} // namespace mlir::triton::cfg
