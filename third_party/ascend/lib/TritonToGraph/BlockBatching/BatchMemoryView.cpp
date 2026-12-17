// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include "TritonToGraph/BlockBatching/BatchFactsJSON.h"
#include "TritonToGraph/BlockBatching/BatchLayoutPlan.h"
#include "TritonToGraph/BlockBatching/BatchMemoryRewriter.h"
#include "TritonToGraph/BlockBatching/BatchOpRegistry.h"
#include "TritonToGraph/BlockBatching/BatchRewriteFinalizer.h"
#include "TritonToGraph/BlockBatching/ElementwiseModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/SaveAndRestore.h"
#include <functional>
namespace mlir::triton::cfg {
namespace {
using K = BatchExpr;
bool isConstant(BatchExprRef expression, int64_t value) {
  return expression && expression->kind == K::Constant &&
         expression->value == value;
}

// Describe the newly emitted wide arithmetic over the FULL physical tile,
// including inactive lanes. The source guard cannot authorize these new
// intermediates. Only actually rewritten plans publish this extra guard.
std::string layoutRuntimeGuard(const BatchLayoutPlan &plan,
                               const BatchFacts::Access &fact,
                               const BatchFacts &facts,
                               ArrayRef<int64_t> targetShape,
                               ArrayRef<int64_t> coordinateMap,
                               unsigned fusedTarget, int axis, int64_t factor) {
  using E = BatchExprRef;
  auto constant = [](int64_t n) { return K::leaf(K::Constant, n, 64); };
  auto add = [](E a, E b) { return K::node(K::Add, 64, a, b); };
  auto mul = [](E a, E b) { return K::node(K::Mul, 64, a, b); };
  E base =
      mul(K::leaf(K::Program, axis, 32), constant(factor * plan.tileExtent));
  E range = K::leaf(K::Coordinate, fusedTarget, 32, targetShape[fusedTarget]);
  E logicalBase = plan.origin ? add(base, constant(plan.origin)) : base;
  E endpoint = mul(K::leaf(K::Grid, axis, 32), constant(plan.tileExtent));
  if (plan.origin)
    endpoint = add(endpoint, constant(plan.origin));
  E offsetBase = base, offset = range;
  if (!isConstant(plan.elementStride, 1)) {
    offsetBase = mul(offsetBase, plan.elementStride);
    offset = mul(offset, plan.elementStride);
  }
  if (!isConstant(plan.elementOrigin, 0))
    offsetBase = add(offsetBase, plan.elementOrigin);
  for (const auto &term : plan.restTerms) {
    E value;
    bool tensor = term.kind == K::Coordinate;
    if (tensor) {
      int64_t id = coordinateMap[term.id];
      value = K::leaf(K::Coordinate, id, 32, targetShape[id]);
    } else {
      // Use the loop induction variable's actual bit width, not a fixed 32.
      // Casting tl.program_id(0) to tl.int64 can make the whole loop i64.
      // Runtime guards compare this width with the registered loop domain
      // and reject a mismatch as INVALID_LOOP_DOMAIN.
      unsigned bits = 32;
      if (term.kind == K::Induction)
        for (unsigned id : fact.loopIDs)
          if (id == term.id)
            bits = facts.findLoop(id)->bits;
      value = K::leaf(term.kind, term.id, bits, term.divisor);
    }
    if (!isConstant(term.coefficient, 1))
      value = mul(value, term.coefficient);
    if (tensor)
      offset = add(offset, value);
    else
      offsetBase = add(offsetBase, value);
  }
  E byteBase = mul(offsetBase, constant(fact.bytes));
  E byteOffset = mul(add(offsetBase, offset), constant(fact.bytes));
  llvm::json::Array shape, checks, loops;
  for (int64_t n : targetShape)
    shape.push_back(n);
  // Bridge addresses contain iteration offsets, so runtime evaluation needs
  // the loop domains. Reuse the original access guards' serialization and
  // ByteDomain interpretation. Loop-free accesses keep an empty domain list
  // and their existing behavior.
  for (unsigned id : fact.loopIDs)
    loops.push_back(batchLoopJSON(*facts.findLoop(id)));
  for (E expression : {logicalBase, add(logicalBase, range), endpoint,
                       K::node(K::MinSI, 64, plan.upper, endpoint), offsetBase,
                       offset, byteBase, byteOffset})
    checks.push_back(batchExprJSON(expression));
  return llvm::formatv(
             "{0}", llvm::json::Value(llvm::json::Object{
                        {"version", 1},
                        {"axis", axis},
                        {"factor", factor},
                        {"access_id", plan.accessID},
                        {"root", fact.root},
                        {"bytes", fact.bytes},
                        {"shape", std::move(shape)},
                        {"loops", std::move(loops)},
                        {"positive",
                         llvm::json::Array{batchExprJSON(plan.elementStride)}},
                        {"checks", std::move(checks)},
                        {"pointer_checks",
                         llvm::json::Array{batchExprJSON(byteBase),
                                           batchExprJSON(byteOffset)}}}))
      .str();
}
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
  if (!value || !isa<IntegerType>(value.getType()) ||
      cast<IntegerType>(value.getType()).getWidth() > 64)
    return {};
  if (value.getType().isInteger(64))
    return value;
  return r.create<arith::ExtSIOp>(loc, r.getI64Type(), value);
}
Value BatchMemoryRewriter::upper(BatchExprRef e) {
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
    return wide(inductionVars.lookup(e->value));
  case K::ExtSI:
    return upper(e->lhs);
  case K::Add:
  case K::Sub:
  case K::Mul:
  case K::MinSI:
  case K::MaxSI:
    break;
  default:
    return {};
  }
  // Preserve the native builder's operand evaluation order. binary() checks
  // both emitted values before constructing the operation.
  return binary(e->kind, upper(e->lhs), upper(e->rhs));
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
Value BatchMemoryRewriter::expression(BatchExprRef e) {
  if (!e)
    return {};
  if (e->kind == K::Coordinate) {
    auto axis = mappedAxis(e->value);
    return axis ? range(*axis) : Value{};
  }
  // Handle Induction through upper(), like other scalar leaves. Otherwise
  // an iteration-offset residual term would reach the binary-expression
  // path and dereference a null e->lhs.
  if (e->kind == K::Constant || e->kind == K::Argument || e->kind == K::Grid ||
      e->kind == K::Program || e->kind == K::Induction ||
      e->kind == K::ProgramQuotient || e->kind == K::ProgramRemainder)
    return upper(e);
  if (e->kind == K::ExtSI)
    return expression(e->lhs);
  if (e->kind == K::True || e->kind == K::False)
    return r.create<arith::ConstantIntOp>(loc, e->kind == K::True, 1);
  Value a = expression(e->lhs), b = expression(e->rhs);
  if (!a || !b)
    return {};
  if (a.getType() != b.getType()) {
    a = splat(a);
    b = splat(b);
  }
  return binary(e->kind, a, b);
}
Value BatchMemoryRewriter::binary(K::Kind kind, Value a, Value b) {
  if (!a || !b)
    return {};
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
// both the source-axis check and the clone's rematerialization.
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
  // The source probe sees [M,N]. The private clone sees [F,M,N] and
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
        // Preserve the store-value test even if the same SSA value is reused.
        if (cast<triton::StoreOp>(user).getValue() != use.get())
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
                                            const BatchRewriteWorkspace &scope,
                                            int axis, int64_t factor) {
  auto plans = planBatchLayouts(scope, axis, factor);
  if (plans.empty())
    return false;
  for (const auto &plan : plans) {
    const auto &access = scope.facts->access(plan.accessID);
    if (plan.action != BatchLayoutPlan::PointwiseRegion ||
        !isConstant(plan.elementStride, 1) || access.deviceAddress ||
        !access.loopIDs.empty())
      return false;
  }
  BatchMemoryRewriter edit(function);
  if (!edit.proveClosedRegion(plans, scope.sourceAccesses(), axis))
    return false;
  BatchRewriteWorkspace probe;
  BatchAnalyzer analyzer(function, 0, probe);
  if (failed(analyzer.analyzeVariation(axis)))
    return false;
  // The source contains neither the new varying scalar lanes nor their
  // inactive-input masks. Keep both on the existing axis-selection path.
  for (const auto &entry : edit.checked) {
    if (entry.second.scalar && probe.isVarying(entry.second.scalar))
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
    ModuleOp module, const BatchRewriteWorkspace &scope,
    ArrayRef<BatchLayoutPlan> plans,
    SmallVectorImpl<BatchLayoutResult> &results,
    ArrayRef<Operation *> semanticAccesses, Value group,
    unsigned originalArgCount, int axis, int64_t factor) {
  if (!scope.facts || plans.size() != scope.facts->accesses().size() ||
      plans.size() != semanticAccesses.size())
    return module.emitError("incomplete memory view access mapping"), failure();
  for (auto [id, plan] : llvm::enumerate(plans))
    if (plan.accessID != id || !semanticAccesses[id])
      return module.emitError("invalid memory view access mapping"), failure();
  auto attempts = initialBatchLayoutResults(plans);
  IRMapping mapping;
  OwningOpRef<ModuleOp> sandbox(cast<ModuleOp>(module->clone(mapping)));
  auto entries = sandbox->getOps<triton::FuncOp>();
  if (entries.empty() || (*entries.begin()).getBody().empty())
    return module.emitError("missing memory rewrite entry"), failure();
  auto function = *entries.begin();
  BatchMemoryRewriter edit(function, originalArgCount);
  bool columnRegion = llvm::any_of(plans, [](const BatchLayoutPlan &plan) {
    return plan.linearMemoryView &&
           plan.action == BatchLayoutPlan::PointwiseRegion;
  });
  SmallVector<Operation *> accesses;
  for (Operation *op : semanticAccesses)
    accesses.push_back(mapping.lookupOrNull(op));
  if (columnRegion && !edit.proveClosedRegion(plans, accesses, axis, factor)) {
    for (auto &result : attempts)
      if (result.action == BatchLayoutPlan::PointwiseRegion) {
        result.action = BatchLayoutPlan::Keep;
        result.reason = "EXPENSIVE_LAYOUT_BRIDGE";
      }
    columnRegion = false;
  }
  bool changed = false;
  Value mappedGroup = mapping.lookupOrNull(group);
  if (!mappedGroup)
    return module.emitError("missing cloned batch group"), failure();
  for (auto &result : attempts) {
    const auto &plan = plans[result.accessID];
    if (result.action != plan.action || !canMaterialize(plan, axis))
      continue;
    Operation *op = accesses[plan.accessID];
    if (!op || !isa<triton::LoadOp, triton::StoreOp>(op))
      return module.emitError("invalid cloned memory mapping"), failure();
    if (failed(edit.rewriteMemoryView(
            op, *scope.facts, plan, result, mappedGroup,
            columnRegion && plan.action == BatchLayoutPlan::PointwiseRegion,
            axis, factor)))
      return failure();
    changed |= result.rewritten;
  }
  if (changed) {
    if (failed(edit.finish(*sandbox, columnRegion)))
      return failure();
    module->setAttrs((*sandbox)->getAttrs());
    module.getBodyRegion().takeBody(sandbox->getBodyRegion());
  }
  results = std::move(attempts);
  return success();
}

LogicalResult BatchMemoryRewriter::rewriteMemoryView(
    Operation *op, const BatchFacts &facts, const BatchLayoutPlan &plan,
    BatchLayoutResult &result, Value mappedGroup, bool inColumnRegion, int axis,
    int64_t factor) {
  const auto &fact = facts.access(plan.accessID);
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
  // Match loop IDs innermost first. Normalization already added the lower
  // bound to the address, so only the offset (iv - lower) remains here.
  SmallVector<Value> enclosing;
  for (auto loop = op->getParentOfType<scf::ForOp>(); loop;
       loop = loop->getParentOfType<scf::ForOp>()) {
    OpBuilder::InsertionGuard guard(r);
    r.setInsertionPointToStart(loop.getBody());
    enclosing.push_back(r.create<arith::SubIOp>(
        loop.getLoc(), loop.getInductionVar(), loop.getLowerBound()));
  }
  if (enclosing.size() != fact.loopIDs.size()) {
    result.action = BatchLayoutPlan::Keep;
    result.reason = "LOOP_NESTING_MISMATCH";
    return success();
  }
  inductionVars.clear();
  for (auto [loop, inductionVar] : llvm::zip_equal(fact.loopIDs, enclosing))
    inductionVars[loop] = inductionVar;
  Value q = wide(mappedGroup);
  if (!q)
    return function.emitError("invalid cloned batch group type");
  Value base = r.create<arith::MulIOp>(loc, q, constant(count));
  Value offset = range(fusedTarget), mask;
  if (failed(buildMask(plan, base, fusedTarget, axis, result, mask)))
    return failure();
  if (result.action != plan.action)
    return success();
  auto pointer =
      buildPointer(op, plan, function.getArgument(fact.root), base, offset);
  if (failed(pointer) ||
      failed(replaceAccess(op, *pointer, mask, expectedShape, inColumnRegion)))
    return failure();
  if (plan.symbolic)
    result.runtimeGuardJSON =
        layoutRuntimeGuard(plan, fact, facts, targetShape, coordinateMap,
                           fusedTarget, axis, factor);
  result.rewritten = true;
  return success();
}

LogicalResult BatchMemoryRewriter::buildMask(const BatchLayoutPlan &plan,
                                             Value base, unsigned fusedTarget,
                                             int axis,
                                             BatchLayoutResult &result,
                                             Value &mask) {
  Value logicalBase = base;
  if (plan.origin)
    logicalBase = r.create<arith::AddIOp>(loc, base, constant(plan.origin));
  // The mask must track the same iteration offsets as the address.
  // Require zero element origin. Unit stride keeps the coefficient,
  // while a stride match gives one row per step. Both coefficients
  // come from toBatchExpr and carry no range provenance.
  Value shifted;
  bool unit = isConstant(plan.elementStride, 1);
  for (const auto &term : plan.restTerms) {
    if (term.kind != K::Induction)
      continue;
    if ((!unit && !batchExprEquivalent(term.coefficient, plan.elementStride)) ||
        !isConstant(plan.elementOrigin, 0)) {
      result.action = BatchLayoutPlan::Keep;
      result.reason = "LOOP_MASK_UNIT_MISMATCH";
      return success();
    }
    Value shift = wide(inductionVars.lookup(term.id));
    if (!shift)
      return function.emitError("unmapped planned loop induction");
    if (unit && !isConstant(term.coefficient, 1)) {
      Value scale = upper(term.coefficient);
      if (!scale)
        return function.emitError("invalid planned loop coefficient");
      shift = r.create<arith::MulIOp>(loc, shift, scale);
    }
    shifted =
        r.create<arith::AddIOp>(loc, shifted ? shifted : logicalBase, shift);
  }
  Value grid = wide(function.getArgument(originalArgs + axis));
  if (!grid)
    return function.emitError("invalid planned grid extent");
  Value endpoint =
      r.create<arith::MulIOp>(loc, grid, constant(plan.tileExtent));
  if (plan.origin)
    endpoint = r.create<arith::AddIOp>(loc, endpoint, constant(plan.origin));
  // Only the accessed row moves with the loop. The grid still bounds
  // unshifted lanes, so taking a single minimum would drop valid reads.
  Value limitValue = upper(plan.upper);
  if (!limitValue)
    return function.emitError("invalid planned layout upper bound");
  if (shifted) {
    mask =
        r.create<arith::AndIOp>(loc, axisMask(shifted, limitValue, fusedTarget),
                                axisMask(logicalBase, endpoint, fusedTarget));
  } else {
    Value limit = r.create<arith::MinSIOp>(loc, limitValue, endpoint);
    mask = axisMask(logicalBase, limit, fusedTarget);
  }
  for (auto residual : plan.residualMasks) {
    Value test = predicate(residual);
    if (!test)
      return function.emitError("invalid planned residual predicate");
    mask = r.create<arith::AndIOp>(loc, mask, test);
  }
  return success();
}

FailureOr<Value> BatchMemoryRewriter::buildPointer(Operation *op,
                                                   const BatchLayoutPlan &plan,
                                                   Value root, Value base,
                                                   Value offset) {
  if (!isConstant(plan.elementStride, 1)) {
    Value stride = upper(plan.elementStride);
    if (!stride)
      return function.emitError("invalid planned element stride"), failure();
    base = r.create<arith::MulIOp>(loc, base, stride);
    offset = r.create<arith::MulIOp>(loc, offset, splat(stride));
  }
  if (!isConstant(plan.elementOrigin, 0)) {
    Value origin = upper(plan.elementOrigin);
    if (!origin)
      return function.emitError("invalid planned element origin"), failure();
    base = r.create<arith::AddIOp>(loc, base, origin);
  }
  for (const auto &term : plan.restTerms) {
    Value value = expression(K::leaf(term.kind, term.id, 32, term.divisor));
    Value scale = upper(term.coefficient);
    if (!value || !scale)
      return function.emitError("invalid planned layout address term"),
             failure();
    bool tensor = isa<RankedTensorType>(value.getType());
    if (tensor)
      scale = splat(scale);
    if (!isConstant(term.coefficient, 1))
      value = r.create<arith::MulIOp>(loc, value, scale);
    Value &part = tensor ? offset : base;
    part = r.create<arith::AddIOp>(loc, part, value);
  }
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

LogicalResult BatchMemoryRewriter::finish(ModuleOp sandbox, bool columnRegion) {
  if (columnRegion) {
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
        return sandbox.emitError(
                   "pointwise layout left an unbridged semantic load"),
               failure();
  }
  if (failed(verify(sandbox)))
    return sandbox.emitError("block batching memory view failed verification"),
           failure();
  return success();
}
} // namespace mlir::triton::cfg
