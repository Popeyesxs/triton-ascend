// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "BatchRewrite.h"
#include "TritonToGraph/BlockBatching/BatchOpRegistry.h"
#include "TritonToGraph/BlockBatching/ElementwiseModels.h"
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "TritonToGraph/BlockBatching/ShapeModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"
namespace mlir::triton::cfg {
namespace {
// Pure closure on either the source or the lifted SSA. Probing an axis
// requires no rewriter or physical bindings.
struct ColumnRegion {
  explicit ColumnRegion(Block *block) : block(block) {}
  Block *block;
  SmallVector<int64_t> semanticShape;
  DenseSet<Operation *> loads, stores;
  bool needsActiveMask = false;
  // Keep the proven scalar or splat once for both variation and emission.
  DenseMap<Value, OpFoldResult> checked;
  unsigned budget = 4096;

  static OpFoldResult uniformInput(Value value) {
    for (unsigned depth = 0; depth < 64; ++depth) {
      if (!isa<RankedTensorType>(value.getType()))
        return getAsOpFoldResult(value);
      if (auto c = value.getDefiningOp<arith::ConstantOp>()) {
        auto splat = dyn_cast<SplatElementsAttr>(c.getValue());
        return splat ? splat.getSplatValue<Attribute>() : Attribute{};
      }
      Operation *op = value.getDefiningOp();
      if (!isa_and_nonnull<triton::SplatOp, triton::ExpandDimsOp,
                           triton::BroadcastOp, triton::ReshapeOp>(op))
        return {};
      value = op->getOperand(0);
    }
    return {};
  }

  // Prove producer closure once per tensor. Keep the exact uniform source for
  // both the source-axis check and rematerialization.
  bool supports(Value value) {
    if (!value || !isa<RankedTensorType>(value.getType()) ||
        checked.contains(value))
      return bool(value);
    auto *op = value.getDefiningOp();
    if (!op || op->getBlock() != block || !budget ||
        cast<RankedTensorType>(value.getType()).getShape() !=
            ArrayRef<int64_t>(semanticShape))
      return false;
    --budget;
    auto uniform = uniformInput(value);
    if (!loads.contains(op) && !uniform) {
      const auto *descriptor = lookupBatchOp(op->getName().getStringRef());
      if (!descriptor || descriptor->model != BatchModel::Elementwise ||
          op->getNumRegions() || op->getNumResults() != 1)
        return false;
      needsActiveMask |= needsBatchActiveMask(op, *descriptor);
      if (!llvm::all_of(op->getOperands(),
                        [&](Value v) { return supports(v); }))
        return false;
    }
    checked.try_emplace(value, uniform);
    return true;
  }

  bool proveClosedRegion(ArrayRef<BatchAccessLayout> plans,
                         ArrayRef<Operation *> accesses,
                         std::optional<int64_t> laneWidth = std::nullopt) {
    // The source probe sees [M,N]. The lane IR sees [F,M,N] and
    // materializes [M,F*N]. The same rule applies to a rank-one tile.
    for (const auto &slot : plans) {
      const auto &plan = *slot.geometry;
      if (laneWidth && plan.action != BatchLayoutPlan::PointwiseRegion)
        continue;
      Operation *op = accesses[slot.accessID];
      if (plan.action != BatchLayoutPlan::PointwiseRegion ||
          !plan.canMaterialize() ||
          (!laneWidth && (!plan.stride || !plan.stride->is(1))) ||
          !isa_and_nonnull<triton::LoadOp, triton::StoreOp>(op) ||
          op->getBlock() != block)
        return false;
      if (semanticShape.empty())
        semanticShape = plan.shape;
      else if (plan.shape != semanticShape)
        return false;
      (isa<triton::LoadOp>(op) ? loads : stores).insert(op);
    }
    if (semanticShape.empty() ||
        (!laneWidth && (loads.empty() || stores.empty())))
      return false;
    if (laneWidth)
      semanticShape.insert(semanticShape.begin(), *laneWidth);

    // Visit each edge, including non-data uses of shared store operands.
    llvm::SetVector<Value> pending;
    for (Operation *op : loads) {
      if (!supports(cast<triton::LoadOp>(op).getOther()))
        return false;
      pending.insert(op->getResult(0));
    }
    for (size_t i = 0; i < pending.size(); ++i)
      for (OpOperand &use : pending[i].getUses()) {
        auto *user = use.getOwner();
        if (stores.contains(user)) {
          if (&cast<triton::StoreOp>(user).getValueMutable() != &use)
            return false;
        } else {
          if (user->getNumResults() != 1 || !supports(user->getResult(0)))
            return false;
          pending.insert(user->getResult(0));
        }
      }
    return llvm::all_of(stores, [&](Operation *op) {
      return supports(cast<triton::StoreOp>(op).getValue());
    });
  }
};

struct ViewEmitter {
  triton::FuncOp function;
  const BatchPlan &batch;
  unsigned originalArgs;
  Value group, iterationLanes;
  SmallVectorImpl<BatchLayoutResult::Projection> &projections;
  BatchProjection &ir = batch.facts().projection();
  graph::BlockValueBuilder r{function.getContext()};
  Location loc = function.getLoc();
  ColumnRegion column{&function.getBody().front()};
  ArrayRef<int64_t> targetShape{};
  DenseMap<int64_t, Value> inductionVars{};
  IRMapping bindings{};
  struct View {
    Value scalar, tensor, mask;
    const BatchLayoutResult::Projection *proof = nullptr;
  };
  // A view binds a complete geometry. Different views can still share
  // common subexpressions in the same block and physical shape.
  struct {
    Operation *lastPointer = nullptr;
    DenseMap<const BatchLayoutPlan *, View> views{};
    IRMapping scalars, flat, tensors;
  } lowered{};

  Value constant(int64_t n) { return r.make<arith::ConstantIntOp>(loc, n, 64); }
  Value wide(Value value) {
    Value widened = castBatchAddressI64(r, loc, value);
    return widened && widened != value ? r.reuse(widened.getDefiningOp())
                                       : widened;
  }
  Value lower(Value v, bool flat = false) {
    v = sourceOperand(v);
    auto &mapping = !ir.uses(v).coordinates ? lowered.scalars
                    : flat                  ? lowered.flat
                                            : lowered.tensors;
    if (Value known = mapping.lookupOrNull(v))
      return known;
    Value result = materialize(v, flat);
    if (result)
      mapping.map(v, result);
    return result;
  }
  Value materialize(Value v, bool flat) {
    if (auto n = literal(v))
      return r.make<arith::ConstantIntOp>(loc, *n, scalarBits(v) == 1 ? 1 : 64);
    auto *op = ir.definition(v);
    if (!op) {
      using K = BatchInput;
      auto [kind, id, extent] = ir.binding(v);
      if (kind == K::Coordinate) {
        if (!flat && (id < 0 || size_t(id) >= targetShape.size() ||
                      targetShape[id] != extent))
          return {};
        Value range = flatRange(extent);
        return flat ? range : broadcast(range, id);
      }
      if (id < 0 || id >= (kind == K::Argument ? originalArgs : 3))
        return {};
      // The checked grid ABI appends three extents after the original args.
      if (kind == K::Argument || kind == K::Grid)
        return wide(
            function.getArgument(kind == K::Grid ? originalArgs + id : id));
      if (kind == K::Unknown || kind == K::Induction)
        return {};
      Value pid = wide(r.make<triton::GetProgramIdOp>(
          loc, static_cast<triton::ProgramIDDim>(id)));
      if (kind == K::Program)
        return pid;
      if (extent <= 0)
        return {};
      if (kind == K::Quotient)
        return r.make<arith::DivSIOp>(loc, pid, constant(extent));
      return r.make<arith::RemSIOp>(loc, pid, constant(extent));
    }
    Value a = lower(op->getOperand(0), flat);
    if (isa<arith::ExtSIOp>(op))
      return a;
    if (!a || op->getNumOperands() != 2)
      return {};
    Value b = lower(op->getOperand(1), flat);
    if (!b)
      return {};
    if (a.getType() != b.getType()) {
      a = broadcast(a, 0, b.getType());
      b = broadcast(b, 0, a.getType());
    }
    auto type =
        isa<arith::CmpIOp>(op) ? getI1SameShape(a.getType()) : a.getType();
    auto *copy = cloneBatchLeaf(r, op, {a, b}, type);
    copy->setLoc(loc);
    copy->removeAttr("batch.range");
    return r.reuse(copy);
  }
  Value broadcast(Value v, unsigned axis = 0, Type peer = {}) {
    if (!v || (peer && isa<RankedTensorType>(v.getType())))
      return v;
    auto tensor = dyn_cast_or_null<RankedTensorType>(peer);
    auto target =
        tensor ? tensor.clone(getElementTypeOrSelf(v))
               : RankedTensorType::get(targetShape, getElementTypeOrSelf(v));
    return broadcastBatchValue(r, loc, v, target, axis);
  }
  Value flatRange(int64_t extent) {
    auto type = RankedTensorType::get({extent}, r.getI32Type());
    Value indices = r.make<triton::MakeRangeOp>(loc, type, 0, extent);
    return r.make<arith::ExtSIOp>(loc, type.clone(r.getI64Type()), indices);
  }

  Value materializeRegion(Value value) {
    if (!value || !isa<RankedTensorType>(value.getType()))
      return value;
    if (Value mapped = bindings.lookupOrNull(value))
      return mapped;
    Operation *op = value.getDefiningOp();
    // Every tensor from a load must have been bound at its rewrite. Recreating
    // it as an elementwise op would lose its effect identity.
    auto known = column.checked.find(value);
    if (!op || known == column.checked.end() || column.loads.contains(op))
      return {};
    OpBuilder::InsertionGuard guard(r);
    r.setInsertionPoint(op);
    auto type = cast<RankedTensorType>(value.getType()).clone(targetShape);
    auto input = known->second;
    auto loc = op->getLoc();
    Value result;
    if (auto attr = dyn_cast_if_present<Attribute>(input))
      result = r.create<arith::ConstantOp>(
          loc, type, DenseElementsAttr::get(type, cast<TypedAttr>(attr)));
    else if (auto scalar = dyn_cast_if_present<Value>(input))
      result = r.create<triton::SplatOp>(loc, type, scalar);
    else {
      auto operands = llvm::map_to_vector(
          op->getOperands(), [&](Value v) { return materializeRegion(v); });
      if (llvm::is_contained(operands, Value{}))
        return {};
      result = cloneBatchLeaf(r, op, operands, type)->getResult(0);
    }
    bindings.map(value, result);
    return result;
  }

  LogicalResult rewriteMemoryView(Operation *op, const BatchAccessLayout &slot,
                                  BatchLayoutResult &result) {
    const auto &fact = batch.facts().access(slot.accessID);
    const auto &plan = *slot.geometry;
    if (originalArgs + 3 != function.getNumArguments() || fact.root < 0 ||
        static_cast<unsigned>(fact.root) >= originalArgs)
      return function.emitError("invalid planned memory shape or ABI");
    r.setInsertionPoint(op);
    loc = op->getLoc();
    // Every cached definition dominates the most recently built pointer.
    auto *last = lowered.lastPointer;
    if (last &&
        (last->getBlock() != op->getBlock() || !last->isBeforeInBlock(op) ||
         targetShape != ArrayRef<int64_t>(plan.targetShape)))
      lowered = {};
    targetShape = plan.targetShape;
    auto &view = lowered.views[&plan];
    if (!view.mask) {
      SmallVector<scf::ForOp, 4> enclosing;
      for (auto loop = op->getParentOfType<scf::ForOp>(); loop;
           loop = loop->getParentOfType<scf::ForOp>())
        enclosing.push_back(loop);
      bool mismatch = enclosing.size() != fact.loopIDs.size();
      if (mismatch || !plan.loopUnitsMatch) {
        result.refusal =
            mismatch ? "LOOP_NESTING_MISMATCH" : "LOOP_MASK_UNIT_MISMATCH";
        return success();
      }
      // Both endpoints can fit i32 even when their difference does not.
      for (auto [id, loop] : llvm::zip_equal(fact.loopIDs, enclosing)) {
        if (inductionVars.contains(id))
          continue; // Its defining subtraction dominates every use in this
                    // loop.
        OpBuilder::InsertionGuard guard(r);
        r.setInsertionPointToStart(loop.getBody());
        Value iv = wide(loop.getInductionVar());
        Value lower = wide(loop.getLowerBound());
        inductionVars[id] = r.create<arith::SubIOp>(loop.getLoc(), iv, lower);
      }
      if (failed(emitView(plan, fact, view)))
        return failure();
    }
    result.projection = view.proof;
    return replaceAccess(op, fact, plan, view);
  }

  LogicalResult emitView(const BatchLayoutPlan &plan,
                         const BatchFacts::Access &fact, View &view) {
    int axis = batch.axis();
    unsigned fusedTarget = plan.localAxes.front();
    int64_t count = targetShape[fusedTarget];
    using K = BatchInput;
    auto add = [&](Value a, Value b) {
      return ir.combine<arith::AddIOp>(a, b);
    };
    auto mul = [&](Value a, Value b) {
      return ir.combine<arith::MulIOp>(a, b);
    };
    auto origin = [&](Value v) {
      return plan.origin ? add(v, ir.constant(plan.origin)) : v;
    };
    auto iv = [&](Value v) {
      unsigned id = ir.binding(v).id;
      const auto &loop = *batch.facts().findLoop(id);
      // Cyclic domains absorb pid*R. Other IVs use the widened loop difference.
      const auto &logical = batch.logicalAxis();
      if (literal(loop.lower) != 0 &&
          !(logical && logical->loopID == id &&
            logical->distribution == BatchLogicalAxis::Cyclic))
        v = ir.combine<arith::SubIOp>(v, loop.lower);
      lowered.scalars.map(v, inductionVars.lookup(id));
      return v;
    };
    auto coordinate = [&](unsigned d) {
      return ir.input(K::Coordinate, d, 32, targetShape[d]);
    };
    Value pid = ir.input(K::Program, axis);
    lowered.scalars.map(pid, group);
    Value base = mul(pid, ir.constant(count)), local = coordinate(fusedTarget);
    Value logical = origin(base), shifted = logical;
    for (auto [input, weight] : plan.maskInductions)
      shifted = add(shifted, weight == 1 ? iv(input)
                                         : mul(iv(input), ir.constant(weight)));
    Value endpoint =
        origin(mul(ir.input(K::Grid, axis), ir.constant(plan.tileExtent)));
    Value limit = ir.combine<arith::MinSIOp>(plan.upper, endpoint);
    Value index = add(logical, local);
    bool moves = !plan.maskInductions.empty();
    Value shiftedIndex = moves ? add(shifted, local) : index;
    // Keep flat comparisons separate from the broadcast pointer arithmetic.
    auto bound = [&](Value position, Value end) -> Value {
      auto cmp = ir.make<arith::CmpIOp>(arith::CmpIPredicate::slt, position,
                                        ir.castWidth(end, 64, true, true));
      return broadcast(lower(cmp, true), fusedTarget);
    };
    Value mask = bound(shiftedIndex, moves ? plan.upper : limit);
    auto intersect = [&](Value other) {
      mask = mask && other ? r.make<arith::AndIOp>(loc, mask, other) : Value{};
    };
    if (moves)
      intersect(bound(index, endpoint));
    for (Value residual : plan.residualMasks) {
      unsigned coords = ir.uses(residual).coordinates;
      // A collapsed leading group in a rank <= 3 view leaves at most one
      // residual axis. Its flat range retains the original extent.
      if (llvm::isPowerOf2_32(coords)) {
        auto dim = plan.mappedAxis(llvm::countr_zero(coords));
        intersect(dim ? broadcast(lower(residual, true), *dim) : Value{});
      } else if (!coords || targetShape.size() == plan.shape.size())
        intersect(broadcast(lower(residual)));
      else
        return function.emitError("invalid collapsed residual axes");
    }
    if (iterationLanes &&
        llvm::is_contained(fact.loopIDs, batch.logicalAxis()->loopID)) {
      Value extent = r.make<arith::MulIOp>(loc, wide(iterationLanes),
                                           constant(plan.tileExtent));
      Value lanes = lower(local, true);
      intersect(broadcast(
          r.make<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, lanes,
                                broadcast(extent, 0, lanes.getType())),
          fusedTarget));
    }

    // Keep the scalar and tensor addptr steps separate. Lower the same values
    // used by the two byte endpoints and all intermediate no-wrap checks.
    Value offset = local;
    if (!plan.stride->is(1)) {
      base = mul(base, plan.elementStride);
      offset = mul(offset, plan.elementStride);
    }
    const auto &elements = plan.elements;
    if (!elements.offset.is(0))
      base = add(base, elements.emit(ir, elements.offset));
    for (const auto &[key, input, weight] : elements.terms) {
      Value v = input;
      auto [kind, id, divisor] = key;
      if (kind == K::Coordinate) {
        auto axis = plan.mappedAxis(id);
        if (!axis)
          return function.emitError("invalid projected axis");
        v = coordinate(*axis);
      } else if (kind == K::Induction)
        v = iv(v);
      Value &part = kind == K::Coordinate ? offset : base;
      part = add(part, weight.is(1) ? v : mul(v, elements.emit(ir, weight)));
    }
    view.scalar = lower(base);
    view.tensor = lower(offset);
    view.mask = mask;
    if (!view.scalar || !view.tensor || !mask)
      return function.emitError("invalid projected memory access");
    Value bytes = ir.constant(fact.bytes);
    auto &proof = projections.emplace_back();
    proof.checks = {logical, index, endpoint, limit, base, offset};
    if (moves)
      proof.checks.push_back(shiftedIndex);
    proof.byteBase = mul(base, bytes);
    proof.byteOffset = mul(add(base, offset), bytes);
    view.proof = &proof;
    return success();
  }

  LogicalResult replaceAccess(Operation *op, const BatchFacts::Access &fact,
                              const BatchLayoutPlan &plan, const View &view) {
    Value root = function.getArgument(fact.root);
    const auto memory = batchMemoryAccess(op);
    auto tensorPointer = dyn_cast<RankedTensorType>(memory.ptr.getType());
    if (!tensorPointer)
      return function.emitError("invalid semantic pointer type");
    auto targetPointer = tensorPointer.getElementType();
    // A normalized byte load steps in the units preceding its final cast.
    Value source = batchBoolLoadSource(op);
    if (!source && op->hasAttr("was_bool_to_int8"))
      return function.emitError("invalid normalized bool load");
    Type stepPointer = source ? getElementTypeOrSelf(source) : targetPointer;
    if (root.getType() != stepPointer)
      root = r.create<triton::BitcastOp>(loc, stepPointer, root);
    // Keep the uniform address base scalar as well. This exposes a normal
    // strided tensor offset to the existing structured pointer analysis.
    root = r.create<triton::AddPtrOp>(loc, root.getType(), root, view.scalar);
    auto pointerType = tensorPointer.clone(targetShape, root.getType());
    Value pointer = r.create<triton::AddPtrOp>(loc, pointerType,
                                               broadcast(root), view.tensor);
    if (!fact.bytes || batchElementBytes(pointer, bool(source)) != fact.bytes)
      return function.emitError("inconsistent memory view stride");
    if (source)
      pointer = r.create<triton::BitcastOp>(
          loc, pointerType.clone(targetPointer), pointer);
    lowered.lastPointer = pointer.getDefiningOp();

    bool inColumnRegion = plan.action == BatchLayoutPlan::PointwiseRegion;
    auto load = dyn_cast<triton::LoadOp>(op);
    Value data = load ? load.getResult() : cast<triton::StoreOp>(op).getValue();
    auto type = dyn_cast<RankedTensorType>(data.getType());
    if (!type || !type.getRank() || type.getDimSize(0) != batch.factor() ||
        type.getShape().drop_front() != ArrayRef<int64_t>(plan.shape))
      return function.emitError(
          load ? "invalid semantic load shape for memory view"
               : "invalid semantic store shape for memory view");
    auto target = type.clone(targetShape);
    Value input = load ? memory.other : data;
    if (!input || (!inColumnRegion && !isa<RankedTensorType>(input.getType())))
      return function.emitError("invalid semantic load fallback type");
    Value value =
        inColumnRegion
            ? materializeRegion(input)
            : r.create<triton::ReshapeOp>(loc, target, input).getResult();
    if (!value)
      return function.emitError(load ? "missing pointwise load fallback mapping"
                                     : "missing pointwise store value mapping");
    // The semantic load already has mask and other. Keep its operand segments,
    // policy, bool marker and effect identity intact when changing the shape.
    if (load) {
      if (!memory.mask)
        return function.emitError("missing semantic load mask");
      Value result = cloneBatchLeaf(r, op, {pointer, view.mask, value}, target)
                         ->getResult(0);
      if (inColumnRegion)
        bindings.map(data, result);
      else
        r.replaceOpWithNewOp<triton::ReshapeOp>(op, type, result);
    } else {
      r.modifyOpInPlace(op,
                        [&] { op->setOperands({pointer, value, view.mask}); });
    }
    return success();
  }

  LogicalResult eraseColumnSources() {
    for (Operation &op :
         llvm::make_early_inc_range(llvm::reverse(*column.block))) {
      bool load = column.loads.contains(&op);
      if (load && !op.use_empty())
        return function.emitError(
            "pointwise layout left an unbridged semantic load");
      if (op.use_empty() &&
          (load || (op.getNumResults() == 1 &&
                    column.checked.contains(op.getResult(0)))))
        r.eraseOp(&op);
    }
    return success();
  }
};
} // namespace

bool BatchRewrite::probeColumnRegion(
    ArrayRef<BatchAccessLayout> plans,
    llvm::function_ref<bool()> analyzeVariation) {
  ColumnRegion region(&function.getBody().front());
  if (!region.proveClosedRegion(plans, workspace.sourceAccesses()) ||
      region.needsActiveMask || !analyzeVariation())
    return false;
  return llvm::none_of(region.checked, [&](const auto &entry) {
    auto source = dyn_cast_if_present<Value>(entry.second);
    return source && workspace.isVarying(source);
  });
}

LogicalResult
BatchRewrite::rewriteViews(MutableArrayRef<BatchLayoutResult> results,
                           Value group) {
  const auto &batch = *plan;
  auto plans = batch.layouts();
  auto accesses = ArrayRef<Operation *>(workspace.semanticAccesses);
  // verifyEmission already matched every typed effect to its source slot.
  if (plans.size() != accesses.size() || results.size() != plans.size() ||
      !group || !group.getType().isInteger(64))
    return function.emitError("incomplete memory view access mapping");
  bool columnRegion = llvm::any_of(plans, [](const BatchAccessLayout &slot) {
    return slot.geometry->linearMemoryView &&
           slot.geometry->action == BatchLayoutPlan::PointwiseRegion;
  });
  // At most one new proof per slot. Keep every recorded address stable.
  projections.reserve(projections.size() + plans.size());
  ViewEmitter edit{
      function,   batch, originalArgCount, group, workspace.iterationLanes,
      projections};
  bool closed = columnRegion &&
                edit.column.proveClosedRegion(plans, accesses, batch.factor());
  // Each access may decline only before its first insertion. A hard failure
  // aborts the enclosing candidate, including mutations to earlier accesses.
  for (auto [slot, result, op] : llvm::zip_equal(plans, results, accesses)) {
    const auto &plan = *slot.geometry;
    if (plan.action == BatchLayoutPlan::PointwiseRegion && !closed) {
      if (columnRegion)
        result.refusal = "EXPENSIVE_LAYOUT_BRIDGE";
      continue;
    }
    if (plan.action != BatchLayoutPlan::Keep && plan.canMaterialize() &&
        failed(edit.rewriteMemoryView(op, slot, result)))
      return failure();
  }
  return closed ? edit.eraseColumnSources() : success();
}

} // namespace mlir::triton::cfg
