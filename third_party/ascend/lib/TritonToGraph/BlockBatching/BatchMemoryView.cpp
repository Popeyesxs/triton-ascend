// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include "TritonToGraph/BlockBatching/BatchLayoutPlan.h"
#include "TritonToGraph/BlockBatching/BatchMemoryRewriter.h"
#include "TritonToGraph/BlockBatching/BatchOpRegistry.h"
#include "TritonToGraph/BlockBatching/BatchRewriteFinalizer.h"
#include "TritonToGraph/BlockBatching/ElementwiseModels.h"
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/SaveAndRestore.h"
#include <functional>
namespace mlir::triton::cfg {
namespace {
using K = BatchExpr;
// Upper bounds must remain scalar. Rebuild only exact signed arithmetic
// already covered by the original guard, never an unmodeled predicate.
bool supportedUpper(BatchExprRef e) {
  if (!e)
    return false;
  if (e->kind == K::Constant || e->kind == K::Argument || e->kind == K::Grid)
    return true;
  if (e->kind == K::ExtSI)
    return supportedUpper(e->lhs);
  if (e->kind == K::Add || e->kind == K::Sub || e->kind == K::Mul ||
      e->kind == K::MinSI || e->kind == K::MaxSI)
    return supportedUpper(e->lhs) && supportedUpper(e->rhs);
  return false;
}
bool supportedPredicate(BatchExprRef e, int axis, ArrayRef<int64_t> fused) {
  if (!e)
    return false;
  if (e->kind == K::Unknown || e->kind == K::Induction || e->kind == K::ExtUI ||
      e->kind == K::Trunc || e->kind == K::ULT)
    return false;
  // Batched get_program_id returns a group ID; each original lane ID is
  // group*F + lane. Quotient/remainder leaves derived from that axis would
  // give one predicate for the whole group, which is wrong for lane >= 1.
  // Residual masks must reject them just as BatchAffineForm does for addresses.
  if ((e->kind == K::Program || e->kind == K::ProgramQuotient ||
       e->kind == K::ProgramRemainder) &&
      e->value == axis)
    return false;
  if (e->kind == K::Coordinate && llvm::is_contained(fused, e->value))
    return false;
  return (!e->lhs || supportedPredicate(e->lhs, axis, fused)) &&
         (!e->rhs || supportedPredicate(e->rhs, axis, fused));
}
bool canMaterialize(const BatchLayoutPlan &plan, int axis) {
  return plan.linearMemoryView && supportedUpper(plan.upper) &&
         llvm::all_of(plan.residualMasks, [&](const BatchExprRef &mask) {
           return supportedPredicate(mask, axis, plan.localAxes);
         });
}
// The same closed map covers [N] and [M, N]. Only the final contiguous
// dimension is widened; other dimensions and scalar row origins are kept.
bool pointwiseTile(const BatchLayoutPlan &plan) {
  return (plan.shape.size() == 1 &&
          plan.localAxes == SmallVector<int64_t>{0}) ||
         (plan.shape.size() == 2 && plan.localAxes == SmallVector<int64_t>{1});
}
} // namespace
Value BatchMemoryRewriter::constant(int64_t n) {
  return r.create<arith::ConstantIntOp>(loc, n, 64);
}
Value BatchMemoryRewriter::wide(Value value) {
  return castBatchAddressI64(r, loc, value);
}
Value BatchMemoryRewriter::expression(BatchExprRef e) {
  if (!e)
    return {};
  switch (e->kind) {
  case K::Constant:
    return constant(e->value);
  case K::Argument:
    return e->value >= 0 && static_cast<uint64_t>(e->value) < originalArgs
               ? wide(function.getArgument(e->value))
               : Value{};
  case K::Grid:
    return e->value >= 0 && e->value < 3 &&
                   originalArgs + e->value < function.getNumArguments()
               ? wide(function.getArgument(originalArgs + e->value))
               : Value{};
  case K::Program:
  case K::ProgramQuotient:
  case K::ProgramRemainder: {
    if (e->value < 0 || e->value >= 3 ||
        (e->kind != K::Program && e->extent <= 0))
      return {};
    Value pid = wide(r.create<triton::GetProgramIdOp>(
        loc, static_cast<triton::ProgramIDDim>(e->value)));
    if (e->kind == K::Program)
      return pid;
    Value divisor = constant(e->extent);
    if (e->kind == K::ProgramQuotient)
      return r.create<arith::DivSIOp>(loc, pid, divisor);
    return r.create<arith::RemSIOp>(loc, pid, divisor);
  }
  case K::Induction:
    return inductionVars.lookup(e->value);
  case K::Coordinate: {
    auto axis = mappedAxis(e->value);
    return axis ? range(*axis) : Value{};
  }
  case K::True:
  case K::False:
    return r.create<arith::ConstantIntOp>(loc, e->kind == K::True, 1);
  case K::ExtSI:
    return expression(e->lhs);
  default:
    break;
  }
  Value a = expression(e->lhs), b = expression(e->rhs);
  return binary(e->kind, a, b);
}
Value BatchMemoryRewriter::binary(K::Kind kind, Value a, Value b) {
  if (!a || !b)
    return {};
  if (a.getType() != b.getType()) {
    a = splat(a);
    b = splat(b);
  }
  switch (kind) {
  case K::Add:
    return r.create<arith::AddIOp>(loc, a, b);
  case K::Sub:
    return r.create<arith::SubIOp>(loc, a, b);
  case K::Mul:
    return r.create<arith::MulIOp>(loc, a, b);
  case K::MinSI:
    return r.create<arith::MinSIOp>(loc, a, b);
  case K::MaxSI:
    return r.create<arith::MaxSIOp>(loc, a, b);
  case K::And:
    return r.create<arith::AndIOp>(loc, a, b);
  case K::SLT:
    return r.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, a, b);
  case K::EQ:
    return r.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, a, b);
  default:
    return {};
  }
}
Value BatchMemoryRewriter::splat(Value v) {
  if (!v || isa<RankedTensorType>(v.getType()))
    return v;
  return r.create<triton::SplatOp>(
      loc, RankedTensorType::get(targetShape, v.getType()), v);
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
Value BatchMemoryRewriter::range(unsigned axis) {
  auto type = RankedTensorType::get({targetShape[axis]}, r.getI32Type());
  Value value = r.create<triton::MakeRangeOp>(loc, type, 0, targetShape[axis]);
  value = r.create<arith::ExtSIOp>(
      loc, RankedTensorType::get({targetShape[axis]}, r.getI64Type()), value);
  return expandAxis(value, axis);
}
Value BatchMemoryRewriter::axisMask(Value base, Value limit, unsigned axis) {
  Value mask;
  {
    llvm::SaveAndRestore<SmallVector<int64_t>> shape(targetShape,
                                                     {targetShape[axis]});
    Value index = r.create<arith::AddIOp>(loc, splat(base), range(0));
    mask = r.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, index,
                                   splat(limit));
  }
  // Complete the one-dimensional comparison before introducing broadcast
  // axes. Adding a scalar after expand/broadcast would assign its offset to
  // those synthetic axes in the existing MaskState representation.
  return expandAxis(mask, axis);
}
std::optional<unsigned> BatchMemoryRewriter::mappedAxis(int64_t id) const {
  if (id < 0 || static_cast<uint64_t>(id) >= coordinateMap.size())
    return {};
  int64_t dim = coordinateMap[id];
  if (dim < 0 || static_cast<uint64_t>(dim) >= targetShape.size())
    return {};
  return static_cast<unsigned>(dim);
}

Value BatchMemoryRewriter::predicate(BatchExprRef expr) {
  llvm::DenseSet<int64_t> axes;
  std::function<bool(BatchExprRef)> collect = [&](BatchExprRef node) {
    if (!node)
      return true;
    if (node->kind == K::Coordinate) {
      auto axis = mappedAxis(node->value);
      if (!axis)
        return false;
      axes.insert(*axis);
    }
    return collect(node->lhs) && collect(node->rhs);
  };
  if (!collect(expr))
    return {};
  if (axes.size() != 1)
    return splat(expression(expr));
  unsigned axis = *axes.begin();
  Value comparison;
  {
    llvm::SaveAndRestore<SmallVector<int64_t>> shape(targetShape,
                                                     {targetShape[axis]});
    llvm::SaveAndRestore<SmallVector<int64_t>> projection(
        coordinateMap, SmallVector<int64_t>(coordinateMap.size(), 0));
    comparison = expression(expr);
  }
  return comparison ? expandAxis(comparison, axis) : Value{};
}

Value BatchMemoryRewriter::reshape(Value v, ArrayRef<int64_t> shape) {
  auto type = cast<RankedTensorType>(v.getType());
  return r.create<triton::ReshapeOp>(
      loc, RankedTensorType::get(shape, type.getElementType()), v);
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
    for (Value input : op->getOperands())
      if (!supports(input))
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
    if (!op || op->getBlock() != block || !canMaterialize(plan, axis) ||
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
  if (laneWidth) {
    regionShape = semanticShape;
    regionShape.back() *= *laneWidth;
    semanticShape.insert(semanticShape.begin(), *laneWidth);
  } else if (loads.empty() || stores.empty())
    return false;

  // All loads belong to the same immutable block. Follow each SSA edge,
  // sharing visited results across diamonds and across multiple roots.
  SmallVector<Value> pending;
  llvm::DenseSet<Value> visited;
  for (Operation *op : loads) {
    auto load = cast<triton::LoadOp>(op);
    if (!supports(load.getOther()))
      return false;
    pending.push_back(load.getResult());
  }
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (stores.contains(user)) {
        // A shared SSA value can also occupy a non-data slot.
        if (&cast<triton::StoreOp>(user).getValueMutable() != &use)
          return false;
        continue;
      }
      if (user->getNumResults() != 1 || !supports(user->getResult(0)))
        return false;
      pending.push_back(user->getResult(0));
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
  auto type = RankedTensorType::get(
      regionShape, cast<RankedTensorType>(value.getType()).getElementType());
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

bool BatchMemoryRewriter::probeColumnRegion(triton::FuncOp function,
                                            BatchRewriteWorkspace &scope,
                                            ArrayRef<BatchLayoutPlan> plans,
                                            unsigned indexBits) {
  if (plans.empty() || llvm::any_of(plans, [](const BatchLayoutPlan &plan) {
        return plan.action != BatchLayoutPlan::PointwiseRegion ||
               !K::isLiteral(plan.elementStride, 1);
      }))
    return false;
  int axis = plans.front().gridAxis;
  BatchMemoryRewriter edit(function);
  // Failed probes discard their diagnostic. Each analyzeVariation starts a
  // new scope without invalidating aggregation facts or source identities.
  if (!edit.proveClosedRegion(plans, scope.sourceAccesses(), axis) ||
      failed(BatchAnalyzer(function, indexBits, scope).analyzeVariation(axis)))
    return false;
  // The source contains neither the new varying scalar lanes nor their
  // inactive-input masks. Keep both on the existing axis-selection path.
  for (const auto &entry : edit.checked) {
    if (entry.second.scalar && scope.isVarying(entry.second.scalar))
      return false;
    Operation *op = entry.first.getDefiningOp();
    if (const auto *descriptor = lookupBatchOp(op->getName().getStringRef()))
      if (descriptor->model == BatchModel::Elementwise &&
          needsBatchActiveMask(op, *descriptor))
        return false;
  }
  return true;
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
  for (auto [id, op] : llvm::enumerate(accesses))
    if (!isa_and_nonnull<triton::LoadOp, triton::StoreOp>(op) ||
        plans[id].accessID != id || results[id].accessID != id)
      return function.emitError("invalid memory view access mapping");

  BatchMemoryRewriter edit(function, originalArgCount);
  edit.iterationLanes = scope.iterationLanes;
  bool columnRegion = llvm::any_of(plans, [](const BatchLayoutPlan &plan) {
    return plan.linearMemoryView &&
           plan.action == BatchLayoutPlan::PointwiseRegion;
  });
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
                                 canMaterialize(plan, batch.axis());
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
  SmallVector<int64_t> expectedShape{factor};
  llvm::append_range(expectedShape, plan.shape);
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
    if (term.kind == K::Induction &&
        ((!K::isLiteral(plan.elementStride, 1) &&
          !batchExprEquivalent(term.coefficient, plan.elementStride)) ||
         !K::isLiteral(plan.elementOrigin, 0))) {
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
  return emitView(op, batch, plan, result, group, fusedTarget, expectedShape);
}

LogicalResult BatchMemoryRewriter::emitView(Operation *op,
                                            const BatchPlan &batch,
                                            const BatchLayoutPlan &plan,
                                            BatchLayoutResult &result,
                                            Value group, unsigned fusedTarget,
                                            ArrayRef<int64_t> expectedShape) {
  const auto &fact = batch.facts().access(plan.accessID);
  int axis = batch.axis();
  bool inColumnRegion = plan.action == BatchLayoutPlan::PointwiseRegion;
  int64_t count = targetShape[fusedTarget];
  // Compute the projected addresses and their proof together. Only the
  // runtime guard uses bytes. Keep the scalar pointer base separate from
  // the tensor offset so structured lowering can recover the strides.
  using E = BatchExprRef;
  struct Term {
    Value value;
    E proof;
  };
  bool guarded = plan.needsLayoutGuard();
  auto literal = [&](int64_t n) {
    return Term{constant(n), guarded ? K::leaf(K::Constant, n, 64) : nullptr};
  };
  auto term = [&](E e) { return Term{expression(e), e}; };
  auto combine = [&](K::Kind kind, Term a, Term b) {
    return Term{binary(kind, a.value, b.value),
                guarded ? K::node(kind, 64, a.proof, b.proof) : nullptr};
  };
  auto add = [&](Term a, Term b) { return combine(K::Add, a, b); };
  auto mul = [&](Term a, Term b) { return combine(K::Mul, a, b); };
  auto iv = [&](unsigned id) {
    const auto &loop = *batch.facts().findLoop(id);
    E e = K::leaf(K::Induction, id, loop.bits);
    // The cyclic runtime domain already absorbs pid*R into the IV.
    const auto &logical = batch.logicalAxis();
    if (!K::isLiteral(loop.lower, 0) &&
        !(logical && logical->loopID == id &&
          logical->distribution == BatchLogicalAxis::Cyclic))
      e = K::node(K::Sub, 64, e, loop.lower);
    return Term{inductionVars.lookup(id), e};
  };
  auto coordinate = [&](unsigned d) {
    return Term{range(d), guarded
                              ? K::leaf(K::Coordinate, d, 32, targetShape[d])
                              : nullptr};
  };
  auto origin = [&](Term v) {
    return plan.origin ? add(v, literal(plan.origin)) : v;
  };
  Term pid{wide(group), K::leaf(K::Program, axis, 32)};
  Term base = mul(pid, literal(count));
  Term local = coordinate(fusedTarget);
  Term logical = origin(base), shifted = logical;
  for (auto [id, coefficient] : plan.maskInductions)
    shifted = add(
        shifted, coefficient == 1 ? iv(id) : mul(iv(id), literal(coefficient)));
  Term grid = term(K::leaf(K::Grid, axis, 32));
  Term endpoint = origin(mul(grid, literal(plan.tileExtent)));
  Term upper = term(plan.upper);
  if (!shifted.value || !endpoint.value || !upper.value)
    return function.emitError("invalid planned mask coordinate");
  // The source predicate moves independently of the grid and the address.
  bool moves = !plan.maskInductions.empty();
  Term limit = moves ? upper : combine(K::MinSI, upper, endpoint);
  Value mask = axisMask(shifted.value, limit.value, fusedTarget);
  if (moves)
    mask = binary(K::And, mask,
                  axisMask(logical.value, endpoint.value, fusedTarget));
  for (auto residual : plan.residualMasks)
    mask = binary(K::And, mask, predicate(residual));
  if (iterationLanes &&
      llvm::is_contained(fact.loopIDs, batch.logicalAxis()->loopID)) {
    Value extent =
        binary(K::Mul, wide(iterationLanes), constant(plan.tileExtent));
    mask = binary(K::And, mask, axisMask(constant(0), extent, fusedTarget));
  }

  Term offset = local;
  if (!K::isLiteral(plan.elementStride, 1)) {
    Term stride = term(plan.elementStride);
    base = mul(base, stride);
    offset = mul(offset, stride);
  }
  if (!K::isLiteral(plan.elementOrigin, 0))
    base = add(base, term(plan.elementOrigin));
  for (const auto &t : plan.restTerms) {
    bool tensor = t.kind == K::Coordinate;
    Term value;
    if (tensor) {
      auto axis = mappedAxis(t.id);
      if (!axis)
        return function.emitError("invalid projected axis");
      value = coordinate(*axis);
    } else
      value = t.kind == K::Induction
                  ? iv(t.id)
                  : term(K::leaf(t.kind, t.id, 32, t.divisor));
    if (!K::isLiteral(t.coefficient, 1))
      value = mul(value, term(t.coefficient));
    Term &part = tensor ? offset : base;
    part = add(part, value);
  }
  if (!base.value || !offset.value || !mask)
    return function.emitError("invalid projected memory access");
  auto pointer = buildPointer(op, function.getArgument(fact.root), base.value,
                              offset.value);
  if (failed(pointer) ||
      failed(replaceAccess(op, *pointer, mask, expectedShape, inColumnRegion)))
    return failure();
  if (guarded) {
    auto &proof = result.projection.emplace();
    proof.shape = std::move(targetShape);
    auto sum = [](Term x, Term y) {
      return K::node(K::Add, 64, x.proof, y.proof);
    };
    auto bytes = [&](E x) {
      return K::node(K::Mul, 64, x, K::leaf(K::Constant, fact.bytes, 64));
    };
    proof.byteBase = bytes(base.proof);
    proof.byteOffset = bytes(sum(base, offset));
    proof.checks = {
        logical.proof,  sum(logical, local),
        endpoint.proof, K::node(K::MinSI, 64, upper.proof, endpoint.proof),
        base.proof,     offset.proof,
        proof.byteBase, proof.byteOffset};
    if (moves)
      proof.checks.push_back(sum(shifted, local));
  }
  result.rewritten = true;
  return success();
}

FailureOr<Value> BatchMemoryRewriter::buildPointer(Operation *op, Value root,
                                                   Value base, Value offset) {
  auto load = dyn_cast<triton::LoadOp>(op);
  Value oldPointer = load ? load.getPtr() : cast<triton::StoreOp>(op).getPtr();
  auto tensorPointer = dyn_cast<RankedTensorType>(oldPointer.getType());
  if (!tensorPointer)
    return function.emitError("invalid semantic pointer type"), failure();
  auto targetPointer = tensorPointer.getElementType();
  bool normalizedBool = op->hasAttr("was_bool_to_int8");
  // Preserve the frontend bool->byte contract and its direct load marker.
  if (!normalizedBool && root.getType() != targetPointer)
    root = r.create<triton::BitcastOp>(loc, targetPointer, root);
  // Keep the uniform address base scalar as well. This exposes a normal
  // strided tensor offset to the existing structured pointer analysis.
  root = r.create<triton::AddPtrOp>(loc, root.getType(), root, base);
  auto pointerType = RankedTensorType::get(targetShape, root.getType());
  Value pointer =
      r.create<triton::AddPtrOp>(loc, pointerType, splat(root), offset);
  if (normalizedBool)
    pointer = r.create<triton::BitcastOp>(loc, pointerType.clone(targetPointer),
                                          pointer);
  return pointer;
}

LogicalResult
BatchMemoryRewriter::replaceAccess(Operation *op, Value pointer, Value mask,
                                   ArrayRef<int64_t> expectedShape,
                                   bool inColumnRegion) {
  auto load = dyn_cast<triton::LoadOp>(op);
  auto store = dyn_cast<triton::StoreOp>(op);
  Value data = load ? load.getResult() : store.getValue();
  auto type = dyn_cast<RankedTensorType>(data.getType());
  if (!type || type.getShape() != expectedShape)
    return function.emitError(
        load ? "invalid semantic load shape for memory view"
             : "invalid semantic store shape for memory view");
  Value input = load ? load.getOther() : data;
  if (load &&
      (!input || (!inColumnRegion && !isa<RankedTensorType>(input.getType()))))
    return function.emitError("invalid semantic load fallback type");
  Value value =
      inColumnRegion ? materializeRegion(input) : reshape(input, targetShape);
  if (!value)
    return function.emitError(load ? "missing pointwise load fallback mapping"
                                   : "missing pointwise store value mapping");
  if (load) {
    auto replacement = r.create<triton::LoadOp>(
        loc, pointer, mask, value, load.getBoundaryCheck(), load.getPadding(),
        load.getCache(), load.getEvict(), load.getIsVolatile());
    copyBatchEffectIdentity(op, replacement);
    if (auto marker = load->getAttr("was_bool_to_int8"))
      replacement->setAttr("was_bool_to_int8", marker);
    if (inColumnRegion)
      bindings.map(data, replacement.getResult());
    else
      r.replaceOp(op, reshape(replacement, expectedShape));
  } else {
    auto replacement = r.create<triton::StoreOp>(
        loc, pointer, value, mask, store.getBoundaryCheck(), store.getCache(),
        store.getEvict());
    copyBatchEffectIdentity(op, replacement);
    r.eraseOp(op);
  }
  return success();
}

LogicalResult BatchMemoryRewriter::eraseColumnSources() {
  SmallVector<Operation *> dead;
  for (Operation &op : *block)
    if (loads.contains(&op) ||
        (op.getNumResults() == 1 && checked.contains(op.getResult(0))))
      dead.push_back(&op);
  for (Operation *op : llvm::reverse(dead))
    if (op->use_empty())
      r.eraseOp(op);
  for (Operation &op : *block)
    if (loads.contains(&op))
      return function.emitError(
          "pointwise layout left an unbridged semantic load");
  return success();
}
} // namespace mlir::triton::cfg
