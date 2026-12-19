// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include "TritonToGraph/BlockBatching/BatchLayoutPlan.h"
#include "TritonToGraph/BlockBatching/BatchMemoryRewriter.h"
#include "TritonToGraph/BlockBatching/BatchOpRegistry.h"
#include "TritonToGraph/BlockBatching/ElementwiseModels.h"
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "TritonToGraph/BlockBatching/ShapeModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"
namespace mlir::triton::cfg {
namespace {
// The same closed map covers [N] and [M, N]. Only the final contiguous
// dimension is widened; other dimensions and scalar row origins are kept.
bool pointwiseTile(const BatchLayoutPlan &plan) {
  return (plan.shape.size() == 1 || plan.shape.size() == 2) &&
         plan.localAxes.size() == 1 &&
         plan.localAxes.front() == static_cast<int64_t>(plan.shape.size() - 1);
}
} // namespace
Value BatchMemoryRewriter::constant(int64_t n) {
  return r.create<arith::ConstantIntOp>(loc, n, 64);
}
Value BatchMemoryRewriter::wide(Value value) {
  return castBatchAddressI64(r, loc, value);
}
// Lower a scalar proof in one insertion scope. Coordinate, selected program
// and logical IV bindings are provided by that scope, never by a prior access.
Value BatchMemoryRewriter::lower(Value v, IRMapping &values) {
  v = sourceOperand(v);
  if (Value known = values.lookupOrNull(v))
    return known;
  auto materialize = [&]() -> Value {
    if (auto n = literal(v))
      return r.create<arith::ConstantIntOp>(loc, *n,
                                            scalarBits(v) == 1 ? 1 : 64);
    auto *op = v.getDefiningOp();
    if (!op) {
      using K = BatchInput;
      auto [kind, id, divisor] = projection->binding(v);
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
      Value pid = wide(r.create<triton::GetProgramIdOp>(
          loc, static_cast<triton::ProgramIDDim>(id)));
      if (kind == K::Program)
        return pid;
      if (divisor <= 0)
        return {};
      if (kind == K::Quotient)
        return r.create<arith::DivSIOp>(loc, pid, constant(divisor));
      return r.create<arith::RemSIOp>(loc, pid, constant(divisor));
    }
    Value a = lower(op->getOperand(0), values);
    if (isa<arith::ExtSIOp>(op))
      return a;
    if (!a || op->getNumOperands() != 2)
      return {};
    Value b = lower(op->getOperand(1), values);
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
    return copy->getResult(0);
  };
  Value result = materialize();
  if (result)
    values.map(v, result);
  return result;
}
Value BatchMemoryRewriter::splat(Value v, Type peer) {
  if (!v || isa<RankedTensorType>(v.getType()))
    return v;
  auto tensor = dyn_cast_or_null<RankedTensorType>(peer);
  auto type = tensor ? tensor.clone(v.getType())
                     : RankedTensorType::get(targetShape, v.getType());
  return r.create<triton::SplatOp>(loc, type, v);
}
Value BatchMemoryRewriter::expandAxis(Value value, unsigned axis) {
  Type element = cast<RankedTensorType>(value.getType()).getElementType();
  for (unsigned dim = 0; dim < targetShape.size(); ++dim)
    if (dim != axis)
      value = r.create<triton::ExpandDimsOp>(loc, value, dim);
  auto target = RankedTensorType::get(targetShape, element);
  if (value.getType() != target)
    value = r.create<triton::BroadcastOp>(loc, target, value);
  return value;
}
Value BatchMemoryRewriter::flatRange(int64_t extent) {
  // All uses insert before an access. Never reuse across sibling regions
  // or above a definition if access materialization order changes.
  Value &value = ranges[{r.getInsertionBlock(), extent}];
  if (!value ||
      !value.getDefiningOp()->isBeforeInBlock(&*r.getInsertionPoint())) {
    auto type = RankedTensorType::get({extent}, r.getI32Type());
    Value indices = r.create<triton::MakeRangeOp>(loc, type, 0, extent);
    value = r.create<arith::ExtSIOp>(loc, type.clone(r.getI64Type()), indices);
  }
  return value;
}
std::optional<unsigned> BatchMemoryRewriter::mappedAxis(int64_t id) const {
  if (id < 0 || static_cast<uint64_t>(id) >= coordinateMap.size())
    return {};
  int64_t dim = coordinateMap[id];
  if (dim < 0 || static_cast<uint64_t>(dim) >= targetShape.size())
    return {};
  return static_cast<unsigned>(dim);
}

Value BatchMemoryRewriter::predicate(Value expr, const BatchLayoutPlan &plan) {
  IRMapping operands;
  unsigned coords = projection->uses(expr).coordinates;
  bool flat = llvm::isPowerOf2_32(coords);
  unsigned dim = 0;
  for (unsigned bits = coords; bits; bits &= bits - 1) {
    unsigned id = llvm::countr_zero(bits);
    auto axis = mappedAxis(id);
    if (!axis)
      return {};
    dim = *axis;
    auto input =
        projection->input(BatchInput::Coordinate, id, 32, plan.shape[id]);
    operands.map(input, flat ? flatRange(targetShape[dim]) : range(dim));
  }
  Value comparison = lower(expr, operands);
  return flat && comparison ? expandAxis(comparison, dim) : splat(comparison);
}

BatchMemoryRewriter::UniformInput
BatchMemoryRewriter::uniformInput(Value value) {
  for (unsigned depth = 0; depth < 64; ++depth) {
    bool scalar = !isa<RankedTensorType>(value.getType());
    if (auto c = value.getDefiningOp<arith::ConstantOp>()) {
      Attribute attr = c.getValue();
      if (auto dense = dyn_cast<DenseElementsAttr>(attr))
        attr = dense.isSplat() ? dense.getSplatValue<Attribute>() : Attribute{};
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
bool BatchMemoryRewriter::supports(Value value) {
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
    if (!llvm::all_of(op->getOperands(), [&](Value v) { return supports(v); }))
      return false;
  }
  checked.try_emplace(value, uniform);
  return true;
}

bool BatchMemoryRewriter::proveClosedRegion(ArrayRef<BatchLayoutPlan> plans,
                                            ArrayRef<Operation *> accesses,
                                            int axis,
                                            std::optional<int64_t> laneWidth) {
  // The source probe sees [M,N]. The lane IR sees [F,M,N] and
  // materializes [M,F*N]. The same rule applies to a rank-one tile.
  for (const auto &plan : plans) {
    if (plan.action != BatchLayoutPlan::PointwiseRegion)
      continue;
    Operation *op = accesses[plan.accessID];
    if (!op || op->getBlock() != block || !plan.canMaterialize ||
        !pointwiseTile(plan))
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
Value BatchMemoryRewriter::materializeRegion(Value value) {
  if (!value || !isa<RankedTensorType>(value.getType()))
    return value;
  if (Value bound = bindings.lookupOrNull(value))
    return bound;
  Operation *op = value.getDefiningOp();
  // Every tensor from a load must have been bound at its rewrite. Recreating
  // it as an elementwise op would lose its effect identity.
  auto found = checked.find(value);
  if (!op || found == checked.end() || loads.contains(op))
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

bool BatchMemoryRewriter::probeColumnRegion(
    triton::FuncOp function, const BatchRewriteWorkspace &scope,
    ArrayRef<BatchLayoutPlan> plans,
    llvm::function_ref<bool()> analyzeVariation) {
  if (plans.empty() || llvm::any_of(plans, [](const BatchLayoutPlan &plan) {
        return plan.action != BatchLayoutPlan::PointwiseRegion ||
               cfg::literal(plan.elementStride) != 1;
      }))
    return false;
  int axis = plans.front().gridAxis;
  BatchMemoryRewriter edit(function);
  if (!edit.proveClosedRegion(plans, scope.sourceAccesses(), axis) ||
      edit.needsActiveMask || !analyzeVariation())
    return false;
  return llvm::none_of(edit.checked, [&](const auto &entry) {
    Value source = entry.second.scalar;
    return source && scope.isVarying(source);
  });
}

LogicalResult BatchMemoryRewriter::rewriteViews(
    triton::FuncOp function, const BatchRewriteWorkspace &scope,
    const BatchPlan &batch, MutableArrayRef<BatchLayoutResult> results,
    Value group, unsigned originalArgCount) {
  auto plans = batch.layouts();
  auto accesses = ArrayRef<Operation *>(scope.semanticAccesses);
  if (plans.size() != accesses.size() || results.size() != plans.size() ||
      !group)
    return function.emitError("incomplete memory view access mapping");
  bool columnRegion = false;
  for (auto [id, op] : llvm::enumerate(accesses)) {
    if (!isa_and_nonnull<triton::LoadOp, triton::StoreOp>(op) ||
        plans[id].accessID != id || results[id].accessID != id)
      return function.emitError("invalid memory view access mapping");
    columnRegion |= plans[id].linearMemoryView &&
                    plans[id].action == BatchLayoutPlan::PointwiseRegion;
  }

  BatchMemoryRewriter edit(function, originalArgCount);
  edit.iterationLanes = scope.iterationLanes;
  edit.projection = &batch.facts().projection();
  if (columnRegion &&
      !edit.proveClosedRegion(plans, accesses, batch.axis(), batch.factor())) {
    for (auto &result : results)
      if (result.action == BatchLayoutPlan::PointwiseRegion) {
        result.action = BatchLayoutPlan::Keep;
        result.reason = "EXPENSIVE_LAYOUT_BRIDGE";
      }
    columnRegion = false;
  }
  // Each access may decline only before its first insertion. A hard failure
  // aborts the enclosing candidate, including mutations to earlier accesses.
  for (auto [plan, result, op] : llvm::zip_equal(plans, results, accesses)) {
    bool materialize = result.action == BatchLayoutPlan::PointwiseRegion
                           ? columnRegion
                           : result.action == BatchLayoutPlan::MemoryView &&
                                 plan.canMaterialize;
    if (!materialize)
      continue;
    if (failed(edit.rewriteMemoryView(op, batch, plan, result, group)))
      return failure();
  }
  return columnRegion ? edit.eraseColumnSources() : success();
}

LogicalResult
BatchMemoryRewriter::rewriteMemoryView(Operation *op, const BatchPlan &batch,
                                       const BatchLayoutPlan &plan,
                                       BatchLayoutResult &result, Value group) {
  const auto &fact = batch.facts().access(plan.accessID);
  int axis = batch.axis();
  int64_t factor = batch.factor();
  r.setInsertionPoint(op);
  int64_t count;
  if (plan.localAxes.empty() || plan.shape != fact.shape || factor <= 1 ||
      plan.tileExtent <= 0 ||
      llvm::MulOverflow(factor, plan.tileExtent, count) || count > INT32_MAX ||
      axis < 0 || axis >= 3 ||
      originalArgs + axis >= function.getNumArguments() || fact.root < 0 ||
      static_cast<unsigned>(fact.root) >= originalArgs ||
      llvm::any_of(
          plan.localAxes,
          [&](int64_t dim) {
            return dim < 0 || static_cast<uint64_t>(dim) >= plan.shape.size();
          }))
    return function.emitError("invalid planned memory shape or ABI");
  targetShape.clear();
  coordinateMap.assign(plan.shape.size(), -1);
  loc = op->getLoc();
  unsigned fusedTarget = 0;
  for (auto [local, extent] : llvm::enumerate(plan.shape)) {
    if (static_cast<int64_t>(local) == plan.localAxes.front()) {
      fusedTarget = targetShape.size();
      targetShape.push_back(count);
    } else if (!llvm::is_contained(plan.localAxes, local)) {
      coordinateMap[local] = targetShape.size();
      targetShape.push_back(extent);
    }
  }
  SmallVector<scf::ForOp, 4> enclosing;
  for (auto loop = op->getParentOfType<scf::ForOp>(); loop;
       loop = loop->getParentOfType<scf::ForOp>())
    enclosing.push_back(loop);
  if (enclosing.size() != fact.loopIDs.size()) {
    result.action = BatchLayoutPlan::Keep;
    result.reason = "LOOP_NESTING_MISMATCH";
    return success();
  }
  for (const auto &term : plan.restTerms)
    if (term.kind == BatchInput::Induction &&
        ((cfg::literal(plan.elementStride) != 1 &&
          term.coefficient != plan.elementStride) ||
         cfg::literal(plan.elementOrigin) != 0)) {
      result.action = BatchLayoutPlan::Keep;
      result.reason = "LOOP_MASK_UNIT_MISMATCH";
      return success();
    }
  // Both endpoints can fit i32 even when their difference does not.
  for (auto [id, loop] : llvm::zip_equal(fact.loopIDs, enclosing)) {
    if (inductionVars.contains(id))
      continue; // One defining subtraction dominates every use in this loop.
    OpBuilder::InsertionGuard guard(r);
    r.setInsertionPointToStart(loop.getBody());
    Value iv = wide(loop.getInductionVar());
    Value lower = wide(loop.getLowerBound());
    inductionVars[id] = r.create<arith::SubIOp>(loop.getLoc(), iv, lower);
  }
  return emitView(op, batch, plan, result, group, fusedTarget);
}

LogicalResult BatchMemoryRewriter::emitView(Operation *op,
                                            const BatchPlan &batch,
                                            const BatchLayoutPlan &plan,
                                            BatchLayoutResult &result,
                                            Value group, unsigned fusedTarget) {
  const auto &fact = batch.facts().access(plan.accessID);
  int axis = batch.axis();
  int64_t count = targetShape[fusedTarget];
  auto &ir = *projection;
  using K = BatchInput;
  IRMapping values;
  auto add = [&](Value a, Value b) { return ir.combine<arith::AddIOp>(a, b); };
  auto mul = [&](Value a, Value b) { return ir.combine<arith::MulIOp>(a, b); };
  auto origin = [&](Value v) {
    return plan.origin ? add(v, ir.constant(plan.origin)) : v;
  };
  auto iv = [&](unsigned id) {
    const auto &loop = *batch.facts().findLoop(id);
    Value v = ir.input(K::Induction, id, loop.bits);
    // The cyclic domain already absorbs pid*R. The actual difference was
    // widened and materialized in the loop body before this access.
    const auto &logical = batch.logicalAxis();
    if (literal(loop.lower) != 0 &&
        !(logical && logical->loopID == id &&
          logical->distribution == BatchLogicalAxis::Cyclic))
      v = ir.combine<arith::SubIOp>(v, loop.lower);
    values.map(v, inductionVars.lookup(id));
    return v;
  };
  auto coordinate = [&](unsigned d) {
    return ir.input(K::Coordinate, d, 32, targetShape[d]);
  };
  Value pid = ir.input(K::Program, axis);
  values.map(pid, wide(group));
  Value base = mul(pid, ir.constant(count)), local = coordinate(fusedTarget);
  Value logical = origin(base), shifted = logical;
  for (auto [id, weight] : plan.maskInductions)
    shifted =
        add(shifted, weight == 1 ? iv(id) : mul(iv(id), ir.constant(weight)));
  Value endpoint =
      origin(mul(ir.input(K::Grid, axis), ir.constant(plan.tileExtent)));
  Value limit = ir.combine<arith::MinSIOp>(plan.upper, endpoint);
  Value index = add(logical, local);
  bool moves = !plan.maskInductions.empty();
  Value shiftedIndex = moves ? add(shifted, local) : index;

  // Compare on the flat axis before broadcast. Rebinding that coordinate
  // for the tensor pointer must not reuse a flat arithmetic result.
  if (!lower(base, values))
    return function.emitError("invalid projected program origin");
  IRMapping flat = values;
  flat.map(local, flatRange(count));
  auto bound = [&](Value position, Value end) -> Value {
    auto cmp = ir.make<arith::CmpIOp>(arith::CmpIPredicate::slt, position,
                                      ir.castWidth(end, 64, true, true));
    Value mask = lower(cmp, flat);
    return mask ? expandAxis(mask, fusedTarget) : Value{};
  };
  Value mask = bound(shiftedIndex, moves ? plan.upper : limit);
  auto intersect = [&](Value other) {
    mask = mask && other ? r.create<arith::AndIOp>(loc, mask, other).getResult()
                         : Value{};
  };
  if (moves)
    intersect(bound(index, endpoint));
  for (Value residual : plan.residualMasks)
    intersect(predicate(residual, plan));
  if (iterationLanes &&
      llvm::is_contained(fact.loopIDs, batch.logicalAxis()->loopID)) {
    Value extent = r.create<arith::MulIOp>(loc, wide(iterationLanes),
                                           constant(plan.tileExtent));
    Value lanes = flatRange(count);
    intersect(expandAxis(
        r.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, lanes,
                                splat(extent, lanes.getType())),
        fusedTarget));
  }

  // Keep the scalar and tensor addptr steps separate. Lower the same values
  // used by the two byte endpoints and all intermediate no-wrap checks.
  values.map(local, range(fusedTarget));
  Value offset = local;
  if (literal(plan.elementStride) != 1) {
    base = mul(base, plan.elementStride);
    offset = mul(offset, plan.elementStride);
  }
  if (literal(plan.elementOrigin) != 0)
    base = add(base, plan.elementOrigin);
  for (const auto &t : plan.restTerms) {
    bool tensor = t.kind == K::Coordinate;
    Value v;
    if (tensor) {
      auto axis = mappedAxis(t.id);
      if (!axis)
        return function.emitError("invalid projected axis");
      v = coordinate(*axis);
      values.map(v, range(*axis));
    } else
      v = t.kind == K::Induction ? iv(t.id)
                                 : ir.input(t.kind, t.id, 32, t.divisor);
    Value &part = tensor ? offset : base;
    part = add(part, literal(t.coefficient) == 1 ? v : mul(v, t.coefficient));
  }
  Value scalar = lower(base, values), tensor = lower(offset, values);
  if (!scalar || !tensor || !mask)
    return function.emitError("invalid projected memory access");
  auto pointer = buildPointer(op, function.getArgument(fact.root), scalar,
                              tensor, fact.bytes);
  if (failed(pointer) ||
      failed(replaceAccess(op, *pointer, mask, plan, batch.factor())))
    return failure();
  auto &proof = result.projection.emplace();
  proof.shape = std::move(targetShape);
  Value bytes = ir.constant(fact.bytes);
  proof.byteBase = mul(base, bytes);
  proof.byteOffset = mul(add(base, offset), bytes);
  proof.checks = {logical, index, endpoint, limit, base, offset};
  if (moves)
    proof.checks.push_back(shiftedIndex);
  result.rewritten = true;
  return success();
}

FailureOr<Value> BatchMemoryRewriter::buildPointer(Operation *op, Value root,
                                                   Value base, Value offset,
                                                   unsigned bytes) {
  auto load = dyn_cast<triton::LoadOp>(op);
  Value oldPointer = load ? load.getPtr() : cast<triton::StoreOp>(op).getPtr();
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
    pointer = r.create<triton::BitcastOp>(loc, pointerType.clone(targetPointer),
                                          pointer);
  return pointer;
}

LogicalResult BatchMemoryRewriter::replaceAccess(Operation *op, Value pointer,
                                                 Value mask,
                                                 const BatchLayoutPlan &plan,
                                                 int64_t factor) {
  bool inColumnRegion = plan.action == BatchLayoutPlan::PointwiseRegion;
  auto load = dyn_cast<triton::LoadOp>(op);
  auto store = dyn_cast<triton::StoreOp>(op);
  Value data = load ? load.getResult() : store.getValue();
  auto type = dyn_cast<RankedTensorType>(data.getType());
  if (!type || !type.getRank() || type.getDimSize(0) != factor ||
      type.getShape().drop_front() != ArrayRef<int64_t>(plan.shape))
    return function.emitError(
        load ? "invalid semantic load shape for memory view"
             : "invalid semantic store shape for memory view");
  Value input = load ? load.getOther() : data;
  if (load &&
      (!input || (!inColumnRegion && !isa<RankedTensorType>(input.getType()))))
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

LogicalResult BatchMemoryRewriter::eraseColumnSources() {
  for (Operation &op : llvm::make_early_inc_range(llvm::reverse(*block))) {
    bool load = loads.contains(&op);
    if (op.use_empty()) {
      if (load ||
          (op.getNumResults() == 1 && checked.contains(op.getResult(0))))
        r.eraseOp(&op);
    } else if (load)
      return function.emitError(
          "pointwise layout left an unbridged semantic load");
  }
  return success();
}
} // namespace mlir::triton::cfg
