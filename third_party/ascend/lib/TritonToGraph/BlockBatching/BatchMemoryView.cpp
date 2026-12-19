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
#include "llvm/Support/SaveAndRestore.h"
namespace mlir::triton::cfg {
namespace {
// Upper bounds must remain scalar. Rebuild only exact signed arithmetic
// already covered by the original guard, never an unmodeled predicate.
bool supportedUpper(ArrayAttr e) {
  return e && guard::all(e, [](ArrayAttr a) {
           StringRef n = guard::op(a);
           return n == "const" || n == "arg" || n == "grid" || n == "extsi" ||
                  n == "addi" || n == "subi" || n == "muli" || n == "minsi" ||
                  n == "maxsi";
         });
}
bool supportedPredicate(ArrayAttr e, int axis, ArrayRef<int64_t> fused) {
  return e && guard::all(e, [&](ArrayAttr a) {
           StringRef n = guard::op(a);
           if (n == "coord")
             return !llvm::is_contained(fused, guard::number(a));
           if (n == "pid" || n == "pid_div" || n == "pid_rem")
             return guard::number(a) != axis;
           return n != "unknown" && n != "iv" && n != "extui" &&
                  n != "trunci" && n != "ult";
         });
}
bool canMaterialize(const BatchLayoutPlan &plan, int axis) {
  return plan.linearMemoryView && supportedUpper(plan.upper) &&
         llvm::all_of(plan.residualMasks, [&](ArrayAttr mask) {
           return supportedPredicate(mask, axis, plan.localAxes);
         });
}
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
Value BatchMemoryRewriter::expression(ArrayAttr e) {
  if (!e)
    return {};
  StringRef name = guard::op(e);
  if (name == "true" || name == "false")
    return r.create<arith::ConstantIntOp>(loc, name == "true", 1);
  if (name == "extsi")
    return expression(guard::input(e));
  if (name == "const")
    return constant(guard::number(e));
  if (name == "arg" || name == "grid") {
    uint64_t id = guard::number(e);
    if (name == "grid")
      return id < 3 && originalArgs + id < function.getNumArguments()
                 ? wide(function.getArgument(originalArgs + id))
                 : Value{};
    return id < originalArgs ? wide(function.getArgument(id)) : Value{};
  }
  if (name == "pid" || name == "pid_div" || name == "pid_rem") {
    uint64_t axis = guard::number(e);
    if (axis >= 3)
      return {};
    Value pid = wide(r.create<triton::GetProgramIdOp>(
        loc, static_cast<triton::ProgramIDDim>(axis)));
    if (name == "pid")
      return pid;
    if (guard::number(e, 2) <= 0)
      return {};
    Value divisor = constant(guard::number(e, 2));
    if (name == "pid_div")
      return r.create<arith::DivSIOp>(loc, pid, divisor);
    return r.create<arith::RemSIOp>(loc, pid, divisor);
  }
  if (name == "iv")
    return inductionVars.lookup(guard::number(e));
  if (name == "coord") {
    auto axis = mappedAxis(guard::number(e));
    return axis ? range(*axis) : Value{};
  }
  if (e.size() != 4 && name != "and")
    return {};
  Value a = expression(guard::input(e)), b = expression(guard::input(e, 1));
  return binary(name, a, b);
}
Value BatchMemoryRewriter::binary(StringRef kind, Value a, Value b) {
  if (!a || !b)
    return {};
  if (a.getType() != b.getType()) {
    a = splat(a, b.getType());
    b = splat(b, a.getType());
  }

  if (kind == "addi")
    return r.create<arith::AddIOp>(loc, a, b);
  if (kind == "subi")
    return r.create<arith::SubIOp>(loc, a, b);
  if (kind == "muli")
    return r.create<arith::MulIOp>(loc, a, b);
  if (kind == "minsi")
    return r.create<arith::MinSIOp>(loc, a, b);
  if (kind == "maxsi")
    return r.create<arith::MaxSIOp>(loc, a, b);
  if (kind == "and")
    return r.create<arith::AndIOp>(loc, a, b);
  if (kind == "slt")
    return r.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, a, b);
  if (kind == "eq")
    return r.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, a, b);
  return {};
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
Value BatchMemoryRewriter::axisMask(Value base, Value limit, unsigned axis) {
  Value index = binary("addi", base, flatRange(targetShape[axis]));
  Value mask = binary("slt", index, limit);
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

Value BatchMemoryRewriter::predicate(ArrayAttr expr) {
  llvm::DenseSet<int64_t> axes;
  auto collect = [&](int64_t id) {
    auto axis = mappedAxis(id);
    if (axis)
      axes.insert(*axis);
    return axis.has_value();
  };
  if (!expr || !guard::all(expr, [&](ArrayAttr a) {
        return guard::tag(a) != "coord" || collect(guard::number(a));
      }))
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
               !plan.elementStride->is(1);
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
    if (term.kind == "iv" && ((!plan.elementStride->is(1) &&
                               !(term.coefficient == *plan.elementStride)) ||
                              !plan.elementOrigin.is(0))) {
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
  // Compute the projected addresses and their proof together. Only the
  // runtime guard uses bytes. Keep the scalar pointer base separate from
  // the tensor offset so structured lowering can recover the strides.
  using E = ArrayAttr;
  struct Term {
    Value value;
    E proof;
  };
  auto literal = [&](int64_t n) {
    return Term{constant(n),
                guard::leaf(function.getContext(), "const", n, 64)};
  };
  auto term = [&](E e) { return Term{expression(e), e}; };
  auto combine = [&](StringRef kind, Term a, Term b) {
    return Term{binary(kind, a.value, b.value),
                guard::arithmetic(kind, 64, a.proof, b.proof)};
  };
  auto coefficient = [&](const BatchCoefficient &c) {
    return c.emit(
        literal,
        [&](int64_t id, unsigned bits) {
          return Term{wide(function.getArgument(id)),
                      guard::wideArgument(function.getContext(), id, bits)};
        },
        combine);
  };
  auto add = [&](Term a, Term b) { return combine("addi", a, b); };
  auto mul = [&](Term a, Term b) { return combine("muli", a, b); };
  auto iv = [&](unsigned id) {
    const auto &loop = *batch.facts().findLoop(id);
    E e = guard::leaf(function.getContext(), "iv", id, loop.bits);
    // The cyclic runtime domain already absorbs pid*R into the IV.
    const auto &logical = batch.logicalAxis();
    if (!guard::isLiteral(loop.lower, 0) &&
        !(logical && logical->loopID == id &&
          logical->distribution == BatchLogicalAxis::Cyclic))
      e = guard::arithmetic("subi", 64, e, loop.lower);
    return Term{inductionVars.lookup(id), e};
  };
  auto coordinate = [&](unsigned d) {
    return Term{range(d), guard::leaf(function.getContext(), "coord", d, 32,
                                      targetShape[d])};
  };
  auto origin = [&](Term v) {
    return plan.origin ? add(v, literal(plan.origin)) : v;
  };
  Term pid{wide(group), guard::leaf(function.getContext(), "pid", axis, 32)};
  Term base = mul(pid, literal(count));
  Term local = coordinate(fusedTarget);
  Term logical = origin(base), shifted = logical;
  for (auto [id, coefficient] : plan.maskInductions)
    shifted = add(
        shifted, coefficient == 1 ? iv(id) : mul(iv(id), literal(coefficient)));
  Term grid = term(guard::leaf(function.getContext(), "grid", axis, 32));
  Term endpoint = origin(mul(grid, literal(plan.tileExtent)));
  Term upper = term(plan.upper);
  if (!shifted.value || !endpoint.value || !upper.value)
    return function.emitError("invalid planned mask coordinate");
  // The source predicate moves independently of the grid and the address.
  bool moves = !plan.maskInductions.empty();
  Term limit = moves ? upper : combine("minsi", upper, endpoint);
  Value mask = axisMask(shifted.value, limit.value, fusedTarget);
  if (moves)
    mask = binary("and", mask,
                  axisMask(logical.value, endpoint.value, fusedTarget));
  for (auto residual : plan.residualMasks)
    mask = binary("and", mask, predicate(residual));
  if (iterationLanes &&
      llvm::is_contained(fact.loopIDs, batch.logicalAxis()->loopID)) {
    Value extent =
        binary("muli", wide(iterationLanes), constant(plan.tileExtent));
    mask = binary("and", mask, axisMask(constant(0), extent, fusedTarget));
  }

  E strideProof = guard::leaf(function.getContext(), "const", 1, 64);
  Term offset = local;
  if (!plan.elementStride->is(1)) {
    Term stride = coefficient(*plan.elementStride);
    strideProof = stride.proof;
    base = mul(base, stride);
    offset = mul(offset, stride);
  }
  if (!plan.elementOrigin.is(0))
    base = add(base, coefficient(plan.elementOrigin));
  for (const auto &t : plan.restTerms) {
    bool tensor = t.kind == "coord";
    Term value;
    if (tensor) {
      auto axis = mappedAxis(t.id);
      if (!axis)
        return function.emitError("invalid projected axis");
      value = coordinate(*axis);
    } else
      value = t.kind == "iv" ? iv(t.id)
                             : term(guard::leaf(function.getContext(), t.kind,
                                                t.id, 32, t.divisor));
    if (!t.coefficient.is(1))
      value = mul(value, coefficient(t.coefficient));
    Term &part = tensor ? offset : base;
    part = add(part, value);
  }
  if (!base.value || !offset.value || !mask)
    return function.emitError("invalid projected memory access");
  auto pointer = buildPointer(op, function.getArgument(fact.root), base.value,
                              offset.value, fact.bytes);
  if (failed(pointer) ||
      failed(replaceAccess(op, *pointer, mask, plan, batch.factor())))
    return failure();
  // Even a constant stride can carry a padded lane past the runtime base's
  // address space. Check both addptr steps over the full physical tile.
  auto &proof = result.projection.emplace();
  proof.stride = strideProof;
  proof.shape = std::move(targetShape);
  auto sum = [](Term x, Term y) {
    return guard::arithmetic("addi", 64, x.proof, y.proof);
  };
  auto bytes = [&](E x) {
    return guard::arithmetic(
        "muli", 64, x,
        guard::leaf(function.getContext(), "const", fact.bytes, 64));
  };
  proof.byteBase = bytes(base.proof);
  proof.byteOffset = bytes(sum(base, offset));
  proof.checks = {logical.proof,
                  sum(logical, local),
                  endpoint.proof,
                  guard::arithmetic("minsi", 64, upper.proof, endpoint.proof),
                  base.proof,
                  offset.proof};
  if (moves)
    proof.checks.push_back(sum(shifted, local));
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
