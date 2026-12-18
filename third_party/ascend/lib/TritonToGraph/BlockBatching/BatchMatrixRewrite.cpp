// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "BatchRewrite.h"
#include "TritonToGraph/BlockBatching/BatchRewriteFinalizer.h"
#include "TritonToGraph/BlockBatching/BatchRewriteWorkspace.h"
#include "TritonToGraph/BlockBatching/CVSpatial.h"
#include "TritonToGraph/ProgramGridTransform.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"
#include <optional>

namespace mlir::triton::cfg {
namespace {
bool isSelectedProgramDivision(Operation *op, int axis) {
  if (!isa<arith::DivSIOp, arith::RemSIOp>(op))
    return false;
  auto pid = op->getOperand(0).getDefiningOp<triton::GetProgramIdOp>();
  return pid && static_cast<int>(pid.getAxis()) == axis;
}

// A constant derivative in the original byte-address expression. The launch
// guard still proves no-wrap and all accessed addresses; this only chooses a
// representation for the same load. Dynamic/unproved strides are not guessed.
std::optional<int64_t> coordinateStride(BatchExprRef expr, int axis,
                                        unsigned &budget) {
  using K = BatchExpr;
  if (!expr || !budget)
    return std::nullopt;
  --budget;
  switch (expr->kind) {
  case K::Constant:
  case K::Argument:
  case K::Program:
  case K::ProgramQuotient:
  case K::ProgramRemainder:
  case K::Grid:
  case K::Induction:
    return 0;
  case K::Coordinate:
    return expr->value == axis ? 1 : 0;
  case K::ExtSI:
    return coordinateStride(expr->lhs, axis, budget);
  case K::Add:
  case K::Sub:
  case K::Mul: {
    auto a = coordinateStride(expr->lhs, axis, budget);
    auto b = coordinateStride(expr->rhs, axis, budget);
    if (!a || !b)
      return std::nullopt;
    int64_t result;
    if (expr->kind == K::Mul) {
      if (!*a && !*b)
        return 0;
      if (!*b && expr->rhs->kind == K::Constant &&
          !llvm::MulOverflow(*a, expr->rhs->value, result))
        return result;
      if (!*a && expr->lhs->kind == K::Constant &&
          !llvm::MulOverflow(*b, expr->lhs->value, result))
        return result;
      return std::nullopt;
    }
    bool overflow = expr->kind == K::Add ? llvm::AddOverflow(*a, *b, result)
                                         : llvm::SubOverflow(*a, *b, result);
    return overflow ? std::nullopt : std::optional<int64_t>(result);
  }
  default:
    return std::nullopt;
  }
}

// Reindex a pure address/predicate DAG, not a tensor-of-pointers transpose sent
// to the memory converter. Expand-dimension axes are permuted with their
// coordinates. A failed construction is discarded by the transactional outer
// rewrite.
Value permuteAddress(Value value, ArrayRef<int32_t> order, IRRewriter &rewriter,
                     unsigned &budget) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type)
    return value;
  if (type.getRank() != static_cast<int>(order.size()) || !budget)
    return {};
  --budget;
  if (llvm::equal(order, llvm::seq<int32_t>(0, order.size())))
    return value;
  Operation *op = value.getDefiningOp();
  if (!op || op->getNumResults() != 1)
    return {};
  auto shape =
      llvm::map_to_vector(order, [&](int i) { return type.getDimSize(i); });
  auto target = type.clone(shape);
  if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
    auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
    if (!dense || !dense.isSplat())
      return {};
    return rewriter.create<arith::ConstantOp>(op->getLoc(), target,
                                              dense.reshape(target));
  }
  if (auto trans = dyn_cast<triton::TransOp>(op)) {
    auto composed =
        llvm::map_to_vector(order, [&](int i) { return trans.getOrder()[i]; });
    return permuteAddress(trans.getSrc(), composed, rewriter, budget);
  }
  SmallVector<Value> operands;
  std::optional<unsigned> newAxis;
  if (auto expand = dyn_cast<triton::ExpandDimsOp>(op)) {
    int oldAxis = expand.getAxis();
    SmallVector<int32_t> sourceOrder;
    for (auto [index, axis] : llvm::enumerate(order)) {
      if (axis == oldAxis)
        newAxis = index;
      else
        sourceOrder.push_back(axis - (axis > oldAxis));
    }
    operands.push_back(
        permuteAddress(expand.getSrc(), sourceOrder, rewriter, budget));
  } else {
    if (!isa<triton::SplatOp, triton::BroadcastOp, triton::AddPtrOp,
             arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
             arith::RemSIOp, arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
             arith::CmpIOp, arith::AndIOp>(op))
      return {};
    for (Value operand : op->getOperands())
      operands.push_back(permuteAddress(operand, order, rewriter, budget));
  }
  if (llvm::is_contained(operands, Value{}))
    return {};
  // Reindex operand slots independently. The whitelist excludes regions.
  Operation *copy = rewriter.cloneWithoutRegions(*op);
  copy->setOperands(operands);
  copy->getResult(0).setType(target);
  if (newAxis)
    cast<triton::ExpandDimsOp>(copy).setAxis(*newAxis);
  return copy->getResult(0);
}

using A = llvm::json::Array;

// This is an eligibility proof, distinct from the conservative byte-domain
// proof (which may ignore unknown masks). Never admit a data-loaded predicate
// merely because ignoring it gives an in-bounds rectangular memory footprint.
bool structuredMaskExpr(const BatchExprRef &expr,
                        bool allowUniformInduction = false) {
  if (!expr)
    return true;
  using K = BatchExpr;
  switch (expr->kind) {
  case K::Constant:
  case K::Argument:
  case K::Program:
  case K::ProgramQuotient:
  case K::ProgramRemainder:
  case K::Grid:
  case K::Coordinate:
  case K::True:
  case K::False:
    return true;
  case K::Add:
  case K::Sub:
  case K::Mul:
  case K::ExtSI:
  case K::ExtUI:
  case K::Trunc:
  case K::And:
  case K::SLT:
  case K::ULT:
  case K::EQ:
  case K::MinSI:
  case K::MaxSI:
    return structuredMaskExpr(expr->lhs, allowUniformInduction) &&
           structuredMaskExpr(expr->rhs, allowUniformInduction);
  case K::Induction:
    return allowUniformInduction;
  case K::Unknown:
    return false;
  }
  return false;
}

// The byte-domain summary deliberately ignores predicates it cannot use to
// tighten a footprint (for example a block pointer's signed lower bound).
// That does not make an integer-coordinate predicate data-dependent. For the
// exact rank-two clone path, prove its SSA origin separately while retaining
// the stronger, conservative memory-domain guard. No predicate is rewritten
// or erased, and a device-loaded value cannot enter this grammar.
bool structuredControlMask(Value value, triton::FuncOp function,
                           const BatchRewriteWorkspace &control,
                           unsigned &budget) {
  if (!budget)
    return false;
  --budget;
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (arg.getOwner() == &function.getBody().front())
      return isa<IntegerType>(arg.getType());
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    return loop && arg == loop.getInductionVar() && !control.isVarying(arg);
  }
  Operation *op = value.getDefiningOp();
  if (!op || !isa<IntegerType>(getElementTypeOrSelf(value.getType())))
    return false;
  if (isa<arith::ConstantOp, triton::GetProgramIdOp, triton::GetNumProgramsOp,
          triton::MakeRangeOp>(op))
    return true;
  if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::ExtSIOp,
           arith::ExtUIOp, arith::TruncIOp, arith::CmpIOp, arith::AndIOp,
           arith::OrIOp, arith::XOrIOp, arith::MinSIOp, arith::MaxSIOp,
           arith::DivSIOp, arith::RemSIOp, arith::DivUIOp, arith::RemUIOp,
           triton::SplatOp, triton::ExpandDimsOp, triton::BroadcastOp,
           triton::TransOp, triton::ReshapeOp>(op))
    return false;
  return llvm::all_of(op->getOperands(), [&](Value operand) {
    return structuredControlMask(operand, function, control, budget);
  });
}

// First masked batch-MMA contract: a conjunction of rectangular upper bounds,
// identical for all lanes of the merged program axis. Ragged per-batch bounds
// need a different memory lowering and are deliberately not inferred here.
bool batchUniformExpr(const BatchExprRef &expr, int axis) {
  if (!expr)
    return true;
  using K = BatchExpr;
  if ((expr->kind == K::Program || expr->kind == K::ProgramQuotient ||
       expr->kind == K::ProgramRemainder) &&
      expr->value == axis)
    return false;
  return batchUniformExpr(expr->lhs, axis) && batchUniformExpr(expr->rhs, axis);
}

bool rectangularBatchMask(const BatchExprRef &expr, unsigned rank) {
  using K = BatchExpr;
  if (!expr || expr->kind == K::True || expr->kind == K::False)
    return true;
  if (expr->kind == K::And)
    return rectangularBatchMask(expr->lhs, rank) &&
           rectangularBatchMask(expr->rhs, rank);
  if (expr->kind != K::SLT && expr->kind != K::ULT)
    return false;
  // The canonical -1 < coordinate lower bound must be true on the full
  // original box, as checked by the existing byte-domain contract. It is
  // never used to shorten a prefix or to remove the source load mask.
  bool nonnegative = expr->kind == K::SLT && K::isLiteral(expr->lhs, -1);
  unsigned coordinates = 0;
  for (unsigned dim = 0; dim < rank; ++dim) {
    unsigned budget = 4096;
    auto left = coordinateStride(expr->lhs, dim, budget);
    auto right = coordinateStride(expr->rhs, dim, budget);
    if (!left || !right)
      return false;
    if (nonnegative) {
      if (*left || (*right != 0 && *right != 1))
        return false;
      coordinates += *right != 0;
      continue;
    }
    if (*right || (*left != 0 && *left != 1))
      return false;
    coordinates += *left != 0;
  }
  return nonnegative ? coordinates <= 1 : coordinates == 1;
}

bool constantTrueMask(Value mask) {
  auto c = mask.getDefiningOp<arith::ConstantOp>();
  return c && isa<DenseIntElementsAttr>(c.getValue()) &&
         matchPattern(c.getValue(), m_One());
}

bool constantZero(Value value) {
  // Stock block-pointer normalization materializes scalar zero + tt.splat,
  // whereas the frontend usually emits a dense zero. Recognize both exact
  // representations without accepting NaN, nonzero, or device-loaded other.
  if (!value)
    return false;
  if (auto splat = value.getDefiningOp<triton::SplatOp>())
    value = splat.getSrc();
  auto c = value.getDefiningOp<arith::ConstantOp>();
  return c && (matchPattern(c.getValue(), m_Zero()) ||
               matchPattern(c.getValue(), m_AnyZeroFloat()));
}

// Describe which original load coordinates feed dot M/K and K/N. The launch
// proof permits output tails only: no observed result may consume an undefined
// reduction lane from the packaged masked batch-DMA implementation.
std::optional<llvm::json::Object>
cvMaskContract(ArrayRef<triton::DotOp> dots,
               const BatchRewriteWorkspace &access) {
  if (dots.size() != 1)
    return std::nullopt;
  auto dot = dots.front();
  const auto &ids = access.sourceIDsByOp();
  A inputs, outputs;
  for (unsigned operand = 0; operand < 2; ++operand) {
    Value value = dot->getOperand(operand);
    SmallVector<int32_t> axes{0, 1};
    unsigned budget = 4096;
    while (true) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      Operation *op = value.getDefiningOp();
      if (!budget-- || !type || type.getRank() != 2 || !op)
        return std::nullopt;
      if (isa<triton::LoadOp>(op)) {
        auto it = ids.find(op);
        if (it == ids.end())
          return std::nullopt;
        inputs.push_back(llvm::json::Object{{"access", it->second},
                                            {"operand", operand},
                                            {"axes", A{axes[0], axes[1]}}});
        break;
      }
      if (auto trans = dyn_cast<triton::TransOp>(op)) {
        for (auto &axis : axes)
          axis = trans.getOrder()[axis];
        value = trans.getSrc();
      } else if (isa<arith::ExtFOp, arith::TruncFOp>(op)) {
        value = op->getOperand(0);
      } else {
        return std::nullopt;
      }
    }
  }
  for (auto [id, fact] : llvm::enumerate(access.facts->accesses())) {
    if (!fact.write)
      continue;
    auto store = dyn_cast<triton::StoreOp>(access.sourceAccesses()[id]);
    if (!store)
      return std::nullopt;
    outputs.push_back(static_cast<int64_t>(id));
  }
  if (outputs.empty())
    return std::nullopt;
  return llvm::json::Object{{"version", 1},
                            {"inputs", std::move(inputs)},
                            {"outputs", std::move(outputs)}};
}

// Retain rank-two masked lowering. There is no new tensor lane axis and no
// speculative memory access: clone the complete original body, including
// uniform regions and their loop-carried values, independently for each lane
// with p = group * F + lane. The dispatcher proves full groups, and the
// original access guard proves bounds, no overflow and disjoint effects.
LogicalResult rewriteStructuredCV(ModuleOp module, triton::FuncOp function,
                                  ArrayRef<Operation *> originals, int axis,
                                  int64_t factor, Operation *pidSource) {
  const unsigned originalArgCount = function.getNumArguments();
  if (failed(addProgramGridHiddenExtentArguments(function, 3)))
    return failure();
  IRRewriter rewriter(module.getContext());
  rewriter.setInsertionPointToStart(&function.getBody().front());
  auto loc = function.getLoc();
  if (!pidSource)
    return module.emitError("missing validated CV program axis"), failure();
  Value group = rewriter.clone(*pidSource)->getResult(0);
  Value group64 =
      rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(), group);
  Value f = rewriter.create<arith::ConstantIntOp>(loc, factor, 64);
  Value base = rewriter.create<arith::MulIOp>(loc, group64, f);
  for (int64_t lane = 0; lane < factor; ++lane) {
    Value l = rewriter.create<arith::ConstantIntOp>(loc, lane, 64);
    Value p64 = rewriter.create<arith::AddIOp>(loc, base, l);
    Value p = rewriter.create<arith::TruncIOp>(loc, rewriter.getI32Type(), p64);
    IRMapping mapping;
    // Resolve both top-level and nested queries to the original program
    // coordinate. IDs on other axes are unchanged.
    auto remapQuery = [&](Operation *op) -> Value {
      if (auto pid = dyn_cast<triton::GetProgramIdOp>(op);
          pid && static_cast<int>(pid.getAxis()) == axis)
        return p;
      if (auto count = dyn_cast<triton::GetNumProgramsOp>(op))
        return function.getArgument(originalArgCount +
                                    static_cast<int>(count.getAxis()));
      return {};
    };
    for (Operation *op : originals) {
      if (isa<triton::ReturnOp>(op))
        continue;
      if (Value replacement = remapQuery(op)) {
        mapping.map(op->getResult(0), replacement);
        continue;
      }
      Operation *copy = rewriter.clone(*op, mapping);
      if (!copy->getNumRegions())
        continue;
      // The default post-order walk permits replacing each leaf in place.
      copy->walk([&](Operation *nested) {
        if (Value replacement = remapQuery(nested))
          rewriter.replaceOp(nested, replacement);
      });
    }
  }
  rewriter.clone(*originals.back()); // single original void return
  for (Operation *op : llvm::reverse(originals))
    rewriter.eraseOp(op);
  ProgramGridTransformContract contract;
  contract.version = 3;
  contract.transforms.push_back({0, axis, factor, false, false});
  if (failed(setProgramGridTransformContract(module, contract)))
    return failure();
  module->setAttr("hacc.block_mapping_owner",
                  rewriter.getStringAttr("block_batching"));
  function->setAttr("hacc.block_mapping_owner",
                    rewriter.getStringAttr("block_batching"));
  return success();
}

} // namespace

// Recover a pointer recurrence's affine address without carrying a complete
// tensor of offsets into the consumer. Only an exact, constant-splat addptr
// backedge qualifies. Unknown or conditional updates retain their old form.
Value MatrixLanes::pointerRecurrence(Value argument, Value initial,
                                     Value yielded, scf::ForOp loop,
                                     IRRewriter &rewriter) const {
  if (!isa<triton::PointerType>(getElementTypeOrSelf(argument.getType())))
    return {};
  auto update = yielded.getDefiningOp<triton::AddPtrOp>();
  if (!update || update.getPtr() != argument)
    return {};
  Value offset = update.getOffset();
  while (Operation *op = offset.getDefiningOp()) {
    if (!isa<triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp>(op))
      break;
    offset = op->getOperand(0);
  }
  auto constant = offset.getDefiningOp<arith::ConstantOp>();
  APInt delta;
  if (!constant || !matchPattern(constant.getValue(), m_ConstantInt(&delta)) ||
      delta.getBitWidth() > 64)
    return {};
  Type ivType = loop.getInductionVar().getType();
  auto integer = dyn_cast<IntegerType>(ivType);
  if (!ivType.isIndex() && (!integer || integer.getWidth() > 64))
    return {};
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(loop.getBody());
  Location loc = update.getLoc();
  auto asI64 = [&](Value value) -> Value {
    if (ivType.isIndex())
      return rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(),
                                                 value);
    if (integer.getWidth() < 64)
      return rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(), value);
    return value;
  };
  Value distance = rewriter.create<arith::SubIOp>(
      loc, asI64(loop.getInductionVar()), asI64(loop.getLowerBound()));
  // The accepted loop has a positive step. Unsigned distance also represents
  // a signed range spanning zero without introducing signed-overflow flags.
  Value iteration =
      rewriter.create<arith::DivUIOp>(loc, distance, asI64(loop.getStep()));
  Value advance =
      rewriter.create<arith::ConstantIntOp>(loc, delta.getSExtValue(), 64);
  Value displacement = rewriter.create<arith::MulIOp>(loc, iteration, advance);
  // Repeated i32 addptr deltas are sign-extended for each pointer addition.
  // Accumulate in i64, not i32: truncating the total could change an address
  // after crossing 2 Gi elements even though each individual delta fits i32.
  if (auto tensor = dyn_cast<RankedTensorType>(initial.getType()))
    displacement = rewriter.create<triton::SplatOp>(
        loc, tensor.clone(rewriter.getI64Type()), displacement);
  return rewriter.create<triton::AddPtrOp>(loc, initial.getType(), initial,
                                           displacement);
}

Operation *MatrixLanes::division(Operation *op, int64_t divisor, Value folded,
                                 Value lane, IRRewriter &rewriter) const {
  Location loc = op->getLoc();
  // p = g*F + u, 0 <= u < F, H > 0 and F divides H. Therefore
  // floor(p/H) = floor(g*F/H), p%H = (g*F)%H + u. The full-group
  // grid contract bounds p by INT32_MAX, so signed arithmetic cannot
  // wrap. Keep the quotient scalar and the remainder unit-strided;
  // tensor div/rem would hide that stride and force per-lane DMA loops.
  // Original byte-domain/mask proofs remain in original coordinates.
  Value period = rewriter.create<arith::ConstantIntOp>(loc, divisor, 32);
  if (isa<arith::DivSIOp>(op)) {
    Value quotient = rewriter.create<arith::DivSIOp>(loc, folded, period);
    return rewriter.create<triton::SplatOp>(loc, lane.getType(), quotient);
  }
  Value remainder = rewriter.create<arith::RemSIOp>(loc, folded, period);
  Value start =
      rewriter.create<triton::SplatOp>(loc, lane.getType(), remainder);
  return rewriter.create<arith::AddIOp>(loc, start, lane);
}

// Avoid per-lane insert_slice before batch MMA. Load the whole contiguous
// batch, then transpose its final axes, preserving the original addresses.
StringRef MatrixLanes::transposeLoad(triton::LoadOp load, Value ptr,
                                     RankedTensorType type,
                                     IRRewriter &rewriter,
                                     function_ref<Value(Value, Type)> lift,
                                     Operation *&replacement) const {
  if (type.getRank() != 3)
    return {};
  const auto &ids = workspace.sourceIDsByOp();
  auto id = ids.find(load);
  if (id == ids.end())
    return "CV_BATCH_LOAD_ACCESS_MISSING";
  const auto &fact = workspace.facts->access(id->second);
  unsigned budget = 4096;
  auto stride = coordinateStride(fact.byteOffset, 0, budget);
  if (!stride || *stride != static_cast<int64_t>(fact.bytes))
    return {};
  Location loc = load.getLoc();
  if (load.getIsVolatile())
    return "CV_BATCH_VOLATILE_TRANSPOSE_NOT_VALIDATED";
  SmallVector<int32_t> order{0, 2, 1};
  budget = 4096;
  Value reordered = permuteAddress(ptr, order, rewriter, budget);
  if (!reordered)
    return "CV_BATCH_LOAD_LAYOUT_NOT_PROVEN";
  Value mask, other;
  if (load.getMask()) {
    auto maskType = type.clone(rewriter.getI1Type());
    mask =
        permuteAddress(lift(load.getMask(), maskType), order, rewriter, budget);
    if (load.getOther())
      other =
          permuteAddress(lift(load.getOther(), type), order, rewriter, budget);
    if (!mask || (load.getOther() && !other))
      return "CV_BATCH_MASK_LAYOUT_NOT_PROVEN";
  }
  auto loaded = rewriter.create<triton::LoadOp>(
      loc, reordered, mask, other, load.getBoundaryCheck(), load.getPadding(),
      load.getCache(), load.getEvict(), false);
  replacement = rewriter.create<triton::TransOp>(
      loc, type, loaded, rewriter.getDenseI32ArrayAttr(order));

  workspace.semanticAccesses[id->second] = loaded;
  return {};
}

BatchRewrite::Result BatchRewrite::rewriteCV(bool fuseControlFlow) {
  // CV lowering changes matrix dimensions and may share an operand. The
  // terminal-read relaxation for VV does not prove those transformations.
  // Keep CV on the original byte-domain contract until an opaque-address
  // matrix proof is available.
  for (auto [id, fact] : llvm::enumerate(workspace.facts->accesses()))
    if (fact.deviceAddress) {
      diagnosticOp = workspace.sourceAccesses()[id];
      return reject("CV_DEVICE_ADDRESS_NOT_PROVEN");
    }
  SmallVector<triton::DotOp, 1> dots;
  bool sharedCV = false;
  bool integerCV = false;
  report.cvMode = "independent_batch_v1";
  for (Operation *op : validated) {
    auto dot = dyn_cast<triton::DotOp>(op);
    if (!dot)
      continue;
    dots.push_back(dot);
    integerCV |=
        getElementTypeOrSelf(dot.getA().getType()).isSignlessInteger(8);
    bool variesA = workspace.isVarying(dot.getA());
    bool variesB = workspace.isVarying(dot.getB());
    sharedCV |= !variesA || !variesB;
    // Exactly one varying operand requires a separate rank-two spatial
    // proof. Rank-three broadcasting of a shared nonzero C is unsafe.
    if (!cvControlFlow && variesA == variesB &&
        !workspace.isVarying(dot.getC()) && !constantZero(dot.getC())) {
      diagnosticOp = op;
      return reject("CV_SHARED_ACCUMULATOR_NOT_VALIDATED");
    }
  }
  if (failed(planEffects()))
    return reject("UNPROVEN_MEMORY_NONINTERFERENCE");
  report.cvLowering = "batched_matmul";
  for (auto [id, fact] : llvm::enumerate(workspace.facts->accesses())) {
    Operation *op = workspace.sourceAccesses()[id];
    auto load = dyn_cast<triton::LoadOp>(op);
    Value mask;
    if (load)
      mask = load.getMask();
    else if (auto store = dyn_cast<triton::StoreOp>(op))
      mask = store.getMask();
    if (!mask || constantTrueMask(mask))
      continue;
    diagnosticOp = op;
    if (!fact.mask || !structuredMaskExpr(fact.mask, cvControlFlow)) {
      unsigned budget = 1024;
      if (!cvControlFlow ||
          !structuredControlMask(mask, function, workspace, budget))
        return reject("CV_UNSTRUCTURED_MEMORY_MASK");
    }
    if (load && !constantZero(load.getOther()))
      return reject("CV_MASKED_LOAD_REQUIRES_ZERO_OTHER");
    ++report.structuredMasks;
  }

  auto extendGuard = [&](StringRef semantics, int dotRank, StringRef key = {},
                         llvm::json::Value value = nullptr) {
    if (!key.empty())
      matrixExtensions[key] = std::move(value);
    if (cvControlFlow)
      matrixExtensions["cv_control_flow_contract"] = llvm::json::Object{
          {"version", 1},
          {"lane_semantics", semantics},
          {"uniform_bounds", true},
          {"dot_rank", dotRank},
          {"for_count", static_cast<int64_t>(report.operations["scf.for"])},
          {"if_count", static_cast<int64_t>(report.operations["scf.if"])}};
  };
  auto finishRankTwo = [&]() -> Result {
    report.selectedAxis = axis;
    report.laneWidth = request.factor;
    return publish(BatchRewriteFinalizer::matrixLanes(
        module, plan, originalArgCount, std::move(matrixExtensions)));
  };
  auto staticLanes = [&](StringRef lowering, StringRef key = {},
                         llvm::json::Value value = nullptr) -> Result {
    if (validated.size() > 8192 / request.factor)
      return reject("CV_STATIC_LANE_CODE_SIZE_EXCEEDED");
    if (!key.empty())
      extendGuard("original_program_clone", 2, key, std::move(value));
    report.cvLowering = lowering.str();
    if (!acceptPlan(BatchStrategy::MatrixStaticLanes, logicalAxis) ||
        failed(rewriteStructuredCV(module, function, originals, axis,
                                   request.factor, pidSources[axis])))
      return failure();
    return finishRankTwo();
  };

  if (cvControlFlow && !fuseControlFlow) {
    std::string fusionReason = "CV_LOOP_BATCH_MATMUL_DISABLED";
    if (sharedCV || request.cvBatchMatmul.value_or(false)) {
      // A failed eligibility proof must not leave partly widened regions
      // in the lane-clone fallback. Try the complete region rewrite in a
      // nested sandbox; internal verification errors still propagate.
      OwningOpRef<ModuleOp> fused(module.clone());
      auto attempt = BatchRewrite(fused.get(), request).run(true);
      if (failed(attempt))
        return failure();
      if (attempt->status == "REWRITTEN") {
        ModuleOp candidate = fused.get();
        module->setAttrs(candidate->getAttrs());
        module.getBodyRegion().takeBody(candidate.getBodyRegion());
        return attempt;
      }
      if (attempt->status != "REJECTED") {
        module.emitError("unexpected CV fusion rewrite status: ")
            << attempt->status;
        return failure();
      }
      fusionReason = attempt->reason;
    }
    return staticLanes("static_uniform_control_lanes_v1",
                       "cv_loop_fusion_rejection", fusionReason);
  }
  if (sharedCV) {
    std::string reason;
    if (!acceptPlan(BatchStrategy::MatrixSpatial, logicalAxis))
      return failure();
    if (failed(rewriteSpatialCV(module, function, axis, request.factor,
                                report.cvLowering, reason))) {
      if (reason.empty())
        return failure();
      if (reason == "CV_SPATIAL_GRID_CONTRACT_FAILED")
        return function.emitError(reason), failure();
      diagnosticOp = function;
      return reject(reason);
    }
    report.cvMode = "spatial_concat_v1";
    if (cvControlFlow) {
      report.cvLowering = report.cvLowering == "m_concat_matmul"
                              ? "m_concat_matmul_uniform_control"
                              : "n_concat_matmul_uniform_control";
      extendGuard("spatial_concatenation", 2);
    }
    return finishRankTwo();
  }
  // The stock consumer has no linked int8->int32 batch-MMA implementation.
  // Retain rank-two integer dots instead of generating a known unlowerable
  // rank-three call. Spatial M/N above still performs a single wider dot.
  if (integerCV) {
    if (cvControlFlow)
      return reject("CV_INTEGER_BATCH_MATMUL_UNAVAILABLE");
    return staticLanes(
        "static_integer_lanes_v1", "cv_integer_contract",
        llvm::json::Object{{"version", 1},
                           {"input_bits", 8},
                           {"accumulator_bits", 32},
                           {"lane_semantics", "original_program_clone"},
                           {"dot_rank", 2}});
  }
  MatrixLanes matrix{workspace};
  std::optional<llvm::json::Object> batchContract;
  bool batchMatmul = request.cvBatchMatmul.value_or(false);
  if (!request.cvBatchMatmul.has_value() && !cvControlFlow &&
      !report.structuredMasks && llvm::none_of(validated, [&](Operation *op) {
        return isSelectedProgramDivision(op, axis);
      })) {
    // Reuse the existing coordinate/footprint proof. Other shapes retain
    // their previous lowering without a second analysis or rewrite.
    batchContract = cvMaskContract(dots, workspace);
    batchMatmul = batchContract.has_value();
  }
  if (batchMatmul) {
    // The packaged rank-three consumer miscomputes loop-carried dot
    // accumulators, even with a full reduction tile. Let the enclosing
    // transactional attempt retain independent rank-two lane recurrences.
    if (cvControlFlow)
      for (auto dot : dots)
        if (!constantZero(dot.getC())) {
          diagnosticOp = dot;
          return reject("CV_BATCH_CONTROL_ACCUMULATOR_NOT_VALIDATED");
        }
    // A group that crosses a quotient period needs a discontinuous lane
    // address. The consumer's per-lane assembly before batch MMA is not
    // validated for this path; retain the transactional lane fallback.
    for (Operation *op : validated) {
      if (!isSelectedProgramDivision(op, axis))
        continue;
      auto constant = op->getOperand(1).getDefiningOp<arith::ConstantOp>();
      auto period =
          constant ? dyn_cast<IntegerAttr>(constant.getValue()) : IntegerAttr{};
      if (!period || !period.getType().isInteger(32) || period.getInt() <= 0 ||
          period.getInt() % request.factor) {
        diagnosticOp = op;
        return reject("CV_BATCH_QUOTIENT_GROUP_CROSSES_PERIOD");
      }
      matrix.periods[op] = period.getInt();
    }
    for (auto [id, fact] : llvm::enumerate(workspace.facts->accesses())) {
      if (!batchUniformExpr(fact.mask, axis) ||
          !rectangularBatchMask(fact.mask, fact.shape.size())) {
        diagnosticOp = workspace.sourceAccesses()[id];
        return reject("CV_BATCH_MASK_RECTANGLE_NOT_PROVEN");
      }
    }
    if (!batchContract)
      batchContract = cvMaskContract(dots, workspace);
    if (!batchContract)
      return reject("CV_MASKED_DOT_COORDINATES_NOT_PROVEN");
    extendGuard("independent_batch", 3, "cv_mask_contract",
                std::move(*batchContract));
    // Keep the original masked-load values and masked-store effects. There
    // is no all-true launch proof and no mask erasure in this path.
    report.cvLowering = cvControlFlow ? "rank3_uniform_control_batch_v1"
                                      : "rank3_masked_batch_v1";
  } else if (report.structuredMasks) {
    return staticLanes("static_masked_lanes_v1");
  }
  if (!acceptPlan(BatchStrategy::MatrixBatch, logicalAxis))
    return failure();
  return lowerLanes(batchMatmul ? &matrix : nullptr);
}
} // namespace mlir::triton::cfg
