// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "BatchRewrite.h"
#include "TritonToGraph/BlockBatching/BatchOpRegistry.h"
#include "TritonToGraph/BlockBatching/ElementwiseModels.h"
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "TritonToGraph/BlockBatching/ShapeModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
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
  llvm::DenseSet<Operation *> loads, stores;
  // A scalar constant has both a source for variation analysis and a literal
  // for materialization. Empty fields denote a load or an elementwise result.
  struct UniformInput {
    Value scalar;
    Attribute literal;
  };
  bool needsActiveMask = false;
  llvm::DenseMap<Value, UniformInput> checked;
  unsigned budget = 4096;

  static UniformInput uniformInput(Value value) {
    for (unsigned depth = 0; depth < 64; ++depth) {
      bool scalar = !isa<RankedTensorType>(value.getType());
      if (auto c = value.getDefiningOp<arith::ConstantOp>()) {
        Attribute attr = c.getValue();
        if (auto dense = dyn_cast<DenseElementsAttr>(attr))
          attr =
              dense.isSplat() ? dense.getSplatValue<Attribute>() : Attribute{};
        return {scalar ? value : Value{}, attr};
      }
      if (scalar)
        return {value, {}};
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
    if (!value)
      return false;
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type || checked.contains(value))
      return true;
    if (!budget || type.getShape() != ArrayRef<int64_t>(semanticShape))
      return false;
    --budget;
    Operation *op = value.getDefiningOp();
    if (!op || op->getBlock() != block)
      return false;
    UniformInput uniform = uniformInput(value);
    if (!loads.contains(op) && !uniform.scalar && !uniform.literal) {
      const auto *descriptor = lookupBatchOp(op->getName().getStringRef());
      if (!descriptor || descriptor->model != BatchModel::Elementwise ||
          op->getNumRegions() || op->getNumResults() != 1)
        return false;
      if (!needsActiveMask)
        needsActiveMask = needsBatchActiveMask(op, *descriptor);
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
      if (plan.action != BatchLayoutPlan::PointwiseRegion)
        continue;
      Operation *op = accesses[slot.accessID];
      if (!op || op->getBlock() != block || !plan.canMaterialize())
        return false;
      if (semanticShape.empty())
        semanticShape = plan.shape;
      else if (plan.shape != semanticShape)
        return false;
      if (isa<triton::LoadOp>(op))
        loads.insert(op);
      else if (isa<triton::StoreOp>(op))
        stores.insert(op);
      else
        return false;
    }
    if (semanticShape.empty())
      return false;
    if (laneWidth)
      semanticShape.insert(semanticShape.begin(), *laneWidth);
    else if (loads.empty() || stores.empty())
      return false;

    // All loads belong to the same immutable block. Follow each SSA edge,
    // sharing visited results across diamonds and across multiple roots.
    llvm::SetVector<Value> pending;
    for (Operation *op : loads) {
      auto load = cast<triton::LoadOp>(op);
      if (!supports(load.getOther()))
        return false;
      pending.insert(load.getResult());
    }
    for (size_t i = 0; i < pending.size(); ++i) {
      for (OpOperand &use : pending[i].getUses()) {
        Operation *user = use.getOwner();
        if (stores.contains(user)) {
          // A shared SSA value can also occupy a non-data slot.
          if (&cast<triton::StoreOp>(user).getValueMutable() != &use)
            return false;
          continue;
        }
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
  BatchProjection &ir = batch.facts().projection();
  graph::BlockValueBuilder r{function.getContext()};
  Location loc = function.getLoc();
  ColumnRegion column{&function.getBody().front()};
  ArrayRef<int64_t> targetShape{};
  DenseMap<int64_t, Value> inductionVars{};
  IRMapping bindings{};
  struct View {
    Value scalar, tensor, mask;
    BatchLayoutResult::Projection proof;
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
    auto materialize = [&]() -> Value {
      if (auto n = literal(v))
        return r.make<arith::ConstantIntOp>(loc, *n,
                                            scalarBits(v) == 1 ? 1 : 64);
      auto *op = v.getDefiningOp();
      if (!op) {
        using K = BatchInput;
        auto [kind, id, extent] = ir.binding(v);
        if (kind == K::Coordinate) {
          if (flat)
            return flatRange(extent);
          if (id < 0 || size_t(id) >= targetShape.size() ||
              targetShape[id] != extent)
            return {};
          return expandAxis(flatRange(extent), id);
        }
        if (id < 0 || (kind == K::Argument ? id >= originalArgs : id >= 3))
          return {};
        if (kind == K::Argument || kind == K::Grid) {
          unsigned index = kind == K::Grid ? originalArgs + id : id;
          return index < function.getNumArguments()
                     ? wide(function.getArgument(index))
                     : Value{};
        }
        if (kind != K::Program && kind != K::Quotient && kind != K::Remainder)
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
        a = splat(a, b.getType());
        b = splat(b, a.getType());
      }
      Type type = a.getType();
      if (isa<arith::CmpIOp>(op))
        type = getI1SameShape(type);
      auto *copy = cloneBatchLeaf(r, op, {a, b}, type);
      copy->setLoc(loc);
      copy->removeAttr("batch.range");
      return r.reuse(copy);
    };
    Value result = materialize();
    if (result)
      mapping.map(v, result);
    return result;
  }
  Value splat(Value v, Type peer = {}) {
    if (!v || isa<RankedTensorType>(v.getType()))
      return v;
    auto tensor = dyn_cast_or_null<RankedTensorType>(peer);
    auto type = tensor ? tensor.clone(v.getType())
                       : RankedTensorType::get(targetShape, v.getType());
    return r.make<triton::SplatOp>(loc, type, v);
  }
  Value expandAxis(Value value, unsigned axis) {
    Type element = cast<RankedTensorType>(value.getType()).getElementType();
    for (unsigned dim = 0; dim < targetShape.size(); ++dim)
      if (dim != axis)
        value = r.make<triton::ExpandDimsOp>(loc, value, dim);
    auto target = RankedTensorType::get(targetShape, element);
    if (value.getType() != target)
      value = r.make<triton::BroadcastOp>(loc, target, value);
    return value;
  }
  Value flatRange(int64_t extent) {
    auto type = RankedTensorType::get({extent}, r.getI32Type());
    Value indices = r.make<triton::MakeRangeOp>(loc, type, 0, extent);
    return r.make<arith::ExtSIOp>(loc, type.clone(r.getI64Type()), indices);
  }

  Value materializeRegion(Value value) {
    if (!value || !isa<RankedTensorType>(value.getType()))
      return value;
    if (Value bound = bindings.lookupOrNull(value))
      return bound;
    Operation *op = value.getDefiningOp();
    // Every tensor from a load must have been bound at its rewrite. Recreating
    // it as an elementwise op would lose its effect identity.
    auto found = column.checked.find(value);
    if (!op || found == column.checked.end() || column.loads.contains(op))
      return {};
    OpBuilder::InsertionGuard guard(r);
    r.setInsertionPoint(op);
    // The closure proves a common tile with only the last dimension widened.
    auto type = cast<RankedTensorType>(value.getType()).clone(targetShape);
    Value result;
    if (Attribute attr = found->second.literal) {
      result = r.create<arith::ConstantOp>(
          op->getLoc(), type,
          DenseElementsAttr::get(type, cast<TypedAttr>(attr)));
    } else if (Value scalar = found->second.scalar) {
      result = r.create<triton::SplatOp>(op->getLoc(), type, scalar);
    } else {
      // All tensor operands must be bound before MLIR clones this regionless
      // operation. Scalar inputs deliberately retain their dominating values.
      for (Value input : op->getOperands())
        if (!materializeRegion(input))
          return {};
      result = r.clone(*op, bindings)->getResult(0);
      result.setType(type);
      return result; // clone already populated the mapping for this result.
    }
    bindings.map(value, result);
    return result;
  }

  LogicalResult rewriteMemoryView(Operation *op, const BatchAccessLayout &slot,
                                  BatchLayoutResult &result) {
    const auto &fact = batch.facts().access(slot.accessID);
    const auto &plan = *slot.geometry;
    if (originalArgs + batch.axis() >= function.getNumArguments() ||
        fact.root < 0 || static_cast<unsigned>(fact.root) >= originalArgs)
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
          continue; // One defining subtraction dominates every use in this
                    // loop.
        OpBuilder::InsertionGuard guard(r);
        r.setInsertionPointToStart(loop.getBody());
        Value iv = wide(loop.getInductionVar());
        Value lower = wide(loop.getLowerBound());
        inductionVars[id] = r.create<arith::SubIOp>(loop.getLoc(), iv, lower);
      }
      if (failed(emitView(slot, fact, view)))
        return failure();
    }
    auto pointer = buildPointer(op, function.getArgument(fact.root),
                                view.scalar, view.tensor, fact.bytes);
    if (failed(pointer) || failed(replaceAccess(op, *pointer, view.mask, plan)))
      return failure();
    lowered.lastPointer = pointer->getDefiningOp();
    result.projection = view.proof;
    return success();
  }

  LogicalResult emitView(const BatchAccessLayout &slot,
                         const BatchFacts::Access &fact, View &view) {
    const auto &plan = *slot.geometry;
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
      // The cyclic domain already absorbs pid*R. The actual difference was
      // widened and materialized in the loop body before this access.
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
      Value mask = lower(cmp, true);
      return mask ? expandAxis(mask, fusedTarget) : Value{};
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
        Value test = lower(residual, true);
        intersect(dim && test ? expandAxis(test, *dim) : Value{});
      } else if (!coords || targetShape.size() == plan.shape.size())
        intersect(splat(lower(residual)));
      else
        return function.emitError("invalid collapsed residual axes");
    }
    if (iterationLanes &&
        llvm::is_contained(fact.loopIDs, batch.logicalAxis()->loopID)) {
      Value extent = r.make<arith::MulIOp>(loc, wide(iterationLanes),
                                           constant(plan.tileExtent));
      Value lanes = lower(local, true);
      intersect(expandAxis(
          r.make<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, lanes,
                                splat(extent, lanes.getType())),
          fusedTarget));
    }

    // Keep the scalar and tensor addptr steps separate. Lower the same values
    // used by the two byte endpoints and all intermediate no-wrap checks.
    Value offset = local;
    if (!plan.stride->is(1)) {
      Value stride = slot.elementStride;
      base = mul(base, stride);
      offset = mul(offset, stride);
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
    auto &proof = view.proof;
    Value bytes = ir.constant(fact.bytes);
    proof.byteBase = mul(base, bytes);
    proof.byteOffset = mul(add(base, offset), bytes);
    proof.checks = {logical, index, endpoint, limit, base, offset};
    if (moves)
      proof.checks.push_back(shiftedIndex);
    return success();
  }

  FailureOr<Value> buildPointer(Operation *op, Value root, Value base,
                                Value offset, unsigned bytes) {
    auto load = dyn_cast<triton::LoadOp>(op);
    Value oldPointer =
        load ? load.getPtr() : cast<triton::StoreOp>(op).getPtr();
    auto tensorPointer = dyn_cast<RankedTensorType>(oldPointer.getType());
    if (!tensorPointer)
      return function.emitError("invalid semantic pointer type"), failure();
    auto targetPointer = tensorPointer.getElementType();
    bool normalizedBool = op->hasAttr("was_bool_to_int8");
    // The byte load's marker belongs to the final cast. Its source defines
    // the units of both addptr steps, even when the argument is ptr<f32>.
    Type stepPointer = targetPointer;
    if (normalizedBool) {
      if (!isBatchNormalizedBoolLoad(op))
        return function.emitError("invalid normalized bool load"), failure();
      auto cast = oldPointer.getDefiningOp<triton::BitcastOp>();
      stepPointer = getElementTypeOrSelf(cast.getSrc());
    }
    if (root.getType() != stepPointer)
      root = r.create<triton::BitcastOp>(loc, stepPointer, root);
    // Keep the uniform address base scalar as well. This exposes a normal
    // strided tensor offset to the existing structured pointer analysis.
    root = r.create<triton::AddPtrOp>(loc, root.getType(), root, base);
    auto pointerType = RankedTensorType::get(targetShape, root.getType());
    Value pointer =
        r.create<triton::AddPtrOp>(loc, pointerType, splat(root), offset);
    if (!bytes || batchElementBytes(root, normalizedBool) != bytes ||
        batchElementBytes(pointer, normalizedBool) != bytes)
      return function.emitError("inconsistent memory view stride"), failure();
    if (normalizedBool)
      pointer = r.create<triton::BitcastOp>(
          loc, pointerType.clone(targetPointer), pointer);
    return pointer;
  }

  LogicalResult replaceAccess(Operation *op, Value pointer, Value mask,
                              const BatchLayoutPlan &plan) {
    bool inColumnRegion = plan.action == BatchLayoutPlan::PointwiseRegion;
    auto load = dyn_cast<triton::LoadOp>(op);
    auto store = dyn_cast<triton::StoreOp>(op);
    Value data = load ? load.getResult() : store.getValue();
    auto type = dyn_cast<RankedTensorType>(data.getType());
    if (!type || !type.getRank() || type.getDimSize(0) != batch.factor() ||
        type.getShape().drop_front() != ArrayRef<int64_t>(plan.shape))
      return function.emitError(
          load ? "invalid semantic load shape for memory view"
               : "invalid semantic store shape for memory view");
    Value input = load ? load.getOther() : data;
    if (load && (!input ||
                 (!inColumnRegion && !isa<RankedTensorType>(input.getType()))))
      return function.emitError("invalid semantic load fallback type");
    Value value =
        inColumnRegion
            ? materializeRegion(input)
            : r.create<triton::ReshapeOp>(loc, type.clone(targetShape), input)
                  .getResult();
    if (!value)
      return function.emitError(load ? "missing pointwise load fallback mapping"
                                     : "missing pointwise store value mapping");
    // The semantic load already has mask and other. Keep its operand segments,
    // policy, bool marker and effect identity intact when changing the shape.
    if (load) {
      if (!load.getMask())
        return function.emitError("missing semantic load mask");
      Value result =
          cloneBatchLeaf(r, op, {pointer, mask, value}, type.clone(targetShape))
              ->getResult(0);
      if (inColumnRegion)
        bindings.map(data, result);
      else
        r.replaceOpWithNewOp<triton::ReshapeOp>(op, type, result);
    } else {
      r.modifyOpInPlace(store,
                        [&] { store->setOperands({pointer, value, mask}); });
    }
    return success();
  }

  LogicalResult eraseColumnSources() {
    for (Operation &op :
         llvm::make_early_inc_range(llvm::reverse(*column.block))) {
      bool load = column.loads.contains(&op);
      if (op.use_empty()) {
        if (load || (op.getNumResults() == 1 &&
                     column.checked.contains(op.getResult(0))))
          r.eraseOp(&op);
      } else if (load)
        return function.emitError(
            "pointwise layout left an unbridged semantic load");
    }
    return success();
  }
};
} // namespace

bool BatchRewrite::probeColumnRegion(
    ArrayRef<BatchAccessLayout> plans,
    llvm::function_ref<bool()> analyzeVariation) {
  if (plans.empty() || llvm::any_of(plans, [](const BatchAccessLayout &slot) {
        const auto &plan = *slot.geometry;
        return plan.action != BatchLayoutPlan::PointwiseRegion ||
               !plan.stride || !plan.stride->is(1);
      }))
    return false;
  ColumnRegion region(&function.getBody().front());
  if (!region.proveClosedRegion(plans, workspace.sourceAccesses()) ||
      region.needsActiveMask || !analyzeVariation())
    return false;
  return llvm::none_of(region.checked, [&](const auto &entry) {
    Value source = entry.second.scalar;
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
  ViewEmitter edit{function, batch, originalArgCount, group,
                   workspace.iterationLanes};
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
