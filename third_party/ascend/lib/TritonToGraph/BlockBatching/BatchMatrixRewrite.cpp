// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "BatchRewrite.h"
#include "TritonToGraph/BlockBatching/BatchFactsJSON.h"
#include "TritonToGraph/BlockBatching/BatchLayoutPlan.h"
#include "TritonToGraph/BlockBatching/BatchRewriteFinalizer.h"
#include "TritonToGraph/BlockBatching/BatchRewriteWorkspace.h"
#include "TritonToGraph/BlockBatching/CVSpatial.h"
#include "TritonToGraph/ProgramGridTransform.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Verifier.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"
#include <optional>

namespace mlir::triton::cfg {
bool isSelectedProgramDivision(Operation *op, int axis) {
  if (!isa<arith::DivSIOp, arith::RemSIOp>(op))
    return false;
  auto pid = op->getOperand(0).getDefiningOp<triton::GetProgramIdOp>();
  return pid && static_cast<int>(pid.getAxis()) == axis;
}

std::optional<int64_t> programDivisor(Operation *op) {
  auto constant = op->getOperand(1).getDefiningOp<arith::ConstantOp>();
  auto value =
      constant ? dyn_cast<IntegerAttr>(constant.getValue()) : IntegerAttr{};
  if (!value || !value.getType().isInteger(32))
    return std::nullopt;
  return value.getInt();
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

namespace {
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

bool rectangularBatchMask(const BatchExprRef &expr, int axis, unsigned rank) {
  using K = BatchExpr;
  if (!expr || expr->kind == K::True || expr->kind == K::False)
    return true;
  if (!batchUniformExpr(expr, axis))
    return false;
  if (expr->kind == K::And)
    return rectangularBatchMask(expr->lhs, axis, rank) &&
           rectangularBatchMask(expr->rhs, axis, rank);
  if (expr->kind != K::SLT && expr->kind != K::ULT)
    return false;
  // The canonical -1 < coordinate lower bound must be true on the full
  // original box, as checked by the existing byte-domain contract. It is
  // never used to shorten a prefix or to remove the source load mask.
  bool nonnegative = expr->kind == K::SLT && expr->lhs &&
                     expr->lhs->kind == K::Constant && expr->lhs->value == -1;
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
  auto dense =
      c ? dyn_cast<DenseIntElementsAttr>(c.getValue()) : DenseIntElementsAttr{};
  return dense && dense.isSplat() && dense.getSplatValue<APInt>().isOne();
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
  if (!c)
    return false;
  if (auto scalar = dyn_cast<FloatAttr>(c.getValue()))
    return scalar.getValue().isZero();
  if (auto scalar = dyn_cast<IntegerAttr>(c.getValue()))
    return scalar.getValue().isZero();
  if (auto integer = dyn_cast<DenseIntElementsAttr>(c.getValue()))
    return integer.isSplat() && integer.getSplatValue<APInt>().isZero();
  auto dense = dyn_cast<DenseFPElementsAttr>(c.getValue());
  return dense && dense.isSplat() && dense.getSplatValue<APFloat>().isZero();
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
    for (Value arg : function.getArguments())
      mapping.map(arg, arg);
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
      SmallVector<Operation *> queries;
      copy->walk([&](Operation *nested) {
        if (Value replacement = remapQuery(nested)) {
          nested->getResult(0).replaceAllUsesWith(replacement);
          queries.push_back(nested);
        }
      });
      for (Operation *query : queries)
        rewriter.eraseOp(query);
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
  return verify(module);
}

} // namespace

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
  auto pending =
      encodeBatchPendingGuard(*workspace.facts, pendingEffects,
                              pendingTerminalReads, axis, request.factor);
  if (!pending)
    return failure();
  report.guardJSON = std::move(*pending);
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
                         llvm::json::Value value = nullptr) -> LogicalResult {
    auto guard = llvm::json::parse(report.guardJSON);
    if (!guard) {
      llvm::consumeError(guard.takeError());
      return failure();
    }
    auto *object = guard->getAsObject();
    if (!object)
      return failure();
    if (!key.empty())
      (*object)[key] = std::move(value);
    if (cvControlFlow)
      (*object)["cv_control_flow_contract"] = llvm::json::Object{
          {"version", 1},
          {"lane_semantics", semantics},
          {"uniform_bounds", true},
          {"dot_rank", dotRank},
          {"for_count", static_cast<int64_t>(report.operations["scf.for"])},
          {"if_count", static_cast<int64_t>(report.operations["scf.if"])}};
    report.guardJSON = llvm::formatv("{0}", *guard).str();
    return success();
  };
  auto finishRankTwo = [&]() -> Result {
    report.selectedAxis = axis;
    report.laneWidth = request.factor;
    report.layoutJSON = serializeBatchLayouts({});
    return publish(BatchRewriteFinalizer::matrixLanes(
        module, plan, originalArgCount, report.guardJSON));
  };
  auto staticLanes = [&](StringRef lowering, StringRef key = {},
                         llvm::json::Value value = nullptr) -> Result {
    if (validated.size() > 8192 / request.factor)
      return reject("CV_STATIC_LANE_CODE_SIZE_EXCEEDED");
    if (!key.empty() &&
        failed(extendGuard("original_program_clone", 2, key, std::move(value))))
      return failure();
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
      if (failed(extendGuard("spatial_concatenation", 2)))
        return failure();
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
      auto divisor = programDivisor(op);
      if (!divisor || *divisor <= 0 || *divisor % request.factor != 0) {
        diagnosticOp = op;
        return reject("CV_BATCH_QUOTIENT_GROUP_CROSSES_PERIOD");
      }
    }
    for (auto [id, fact] : llvm::enumerate(workspace.facts->accesses())) {
      if (!rectangularBatchMask(fact.mask, axis, fact.shape.size())) {
        diagnosticOp = workspace.sourceAccesses()[id];
        return reject("CV_BATCH_MASK_RECTANGLE_NOT_PROVEN");
      }
    }
    if (!batchContract)
      batchContract = cvMaskContract(dots, workspace);
    if (!batchContract)
      return reject("CV_MASKED_DOT_COORDINATES_NOT_PROVEN");
    if (failed(extendGuard("independent_batch", 3, "cv_mask_contract",
                           std::move(*batchContract))))
      return failure();
    // Keep the original masked-load values and masked-store effects. There
    // is no all-true launch proof and no mask erasure in this path.
    report.cvLowering = cvControlFlow ? "rank3_uniform_control_batch_v1"
                                      : "rank3_masked_batch_v1";
  } else if (report.structuredMasks) {
    return staticLanes("static_masked_lanes_v1");
  }
  if (!acceptPlan(BatchStrategy::MatrixBatch, logicalAxis,
                  planBatchLayouts(workspace, axis, request.factor)))
    return failure();
  return lowerLanes(batchMatmul);
}
} // namespace mlir::triton::cfg
