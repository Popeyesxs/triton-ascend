// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "BatchRewrite.h"
#include "TritonToGraph/BlockBatching/BatchAnalyzer.h"
#include "TritonToGraph/BlockBatching/BatchFactsJSON.h"
#include "TritonToGraph/BlockBatching/BatchLayoutPlan.h"
#include "TritonToGraph/BlockBatching/BatchLoopForm.h"
#include "TritonToGraph/BlockBatching/BatchLoopLegality.h"
#include "TritonToGraph/BlockBatching/BatchLoopTransform.h"
#include "TritonToGraph/BlockBatching/BatchMemoryRewriter.h"
#include "TritonToGraph/BlockBatching/BatchOpRegistry.h"
#include "TritonToGraph/BlockBatching/BatchRangeAnalysis.h"
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "TritonToGraph/BlockBatching/ReductionModels.h"
#include "TritonToGraph/BlockBatching/ShapeModels.h"
#include "TritonToGraph/ProgramGridTransform.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::triton::cfg {
namespace {
// Launch extents of the three device grid dimensions, recorded by the backend
// when the launch site used a static grid tuple. Empty when the grid is only
// known at launch time, which leaves axis selection exactly as it was.
SmallVector<int64_t, 3> staticGridExtents(ModuleOp module) {
  SmallVector<int64_t, 3> extents;
  auto hint = module->getAttrOfType<ArrayAttr>("hacc.block_batching_grid");
  if (!hint || hint.size() != 3)
    return extents;
  for (Attribute entry : hint) {
    auto value = dyn_cast<IntegerAttr>(entry);
    if (!value || value.getInt() < 1)
      return {};
    extents.push_back(value.getInt());
  }
  return extents;
}
bool supportedScalar(Type type) {
  if (auto ptr = dyn_cast<triton::PointerType>(type)) {
    if (ptr.getAddressSpace() != 1)
      return false;
    type = ptr.getPointeeType();
  }
  if (auto integer = dyn_cast<IntegerType>(type))
    return integer.getWidth() == 1 || integer.getWidth() == 8 ||
           integer.getWidth() == 32 || integer.getWidth() == 64;
  return type.isF16() || type.isBF16() || type.isF32();
}

bool hasByteType(Type type) {
  type = getElementTypeOrSelf(type);
  if (auto ptr = dyn_cast<triton::PointerType>(type))
    type = ptr.getPointeeType();
  return type.isInteger(8);
}
bool byteOperationSupported(Operation *op, bool cv) {
  bool usesByte = llvm::any_of(op->getOperandTypes(), hasByteType) ||
                  llvm::any_of(op->getResultTypes(), hasByteType);
  if (!usesByte)
    return true;
  // Byte arithmetic is permitted only for the existing integer CV contract.
  if (cv &&
      isa<scf::ForOp, scf::IfOp, scf::YieldOp, triton::DotOp, arith::ExtSIOp,
          arith::ExtUIOp, arith::TruncIOp, arith::AddIOp, arith::SubIOp,
          arith::MulIOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp>(op))
    return true;
  if (isa<triton::BitcastOp>(op)) {
    if (isBatchBoolToByteCast(op)) {
      // Only the frontend's explicit, byte-stored bool load contract is
      // admitted. Arbitrary ptr<i1> arithmetic is not assigned a byte size.
      return llvm::all_of(op->getUsers(), [](Operation *user) {
        return isBatchNormalizedBoolLoad(user);
      });
    }
    auto source = dyn_cast<triton::PointerType>(
        getElementTypeOrSelf(op->getOperand(0).getType()));
    auto result = dyn_cast<triton::PointerType>(
        getElementTypeOrSelf(op->getResult(0).getType()));
    return source && result && source.getPointeeType().isInteger(8) &&
           result.getPointeeType().isInteger(8);
  }
  return isa<arith::ConstantOp, arith::CmpIOp, arith::SelectOp, triton::SplatOp,
             triton::UnsplatOp, triton::ExpandDimsOp, triton::BroadcastOp,
             triton::ReshapeOp, triton::TransOp, triton::JoinOp,
             triton::SplitOp, triton::AddPtrOp, triton::LoadOp,
             triton::StoreOp>(op);
}
bool attrsSupported(Operation *op) {
  const auto *descriptor = lookupBatchOp(op->getName().getStringRef());
  return descriptor && succeeded(verifyBatchAttributes(op, *descriptor));
}

// axis=None reductions flatten even rank-one inputs with allow_reorder.
// Choosing identity is legal; carrying that permission into the lifted type
// would instead permit permutations across independent program lanes.
void normalizeIdentityReductionReshapes(triton::FuncOp function) {
  function.walk([&](triton::ReshapeOp reshape) {
    auto type = dyn_cast<RankedTensorType>(reshape.getType());
    if (!type || type.getRank() != 1 || type.getEncoding() ||
        !type.hasStaticShape() || type != reshape.getSrc().getType() ||
        !reshape.getAllowReorder() || reshape->hasAttr("efficient_layout") ||
        !attrsSupported(reshape) || !reshape->hasOneUse())
      return;
    auto reduce = dyn_cast<triton::ReduceOp>(*reshape->getUsers().begin());
    if (reduce && reduce.getAxis() == 0) {
      reshape.getResult().replaceAllUsesWith(reshape.getSrc());
      reshape.erase();
    }
  });
}

// Every read must belong to the same bounded DFS prefix of the terminal
// value. Resume at the previous frontier so diamonds and earlier reads are
// visited once. Region results and effectful producers remain barriers.
LogicalResult proveTerminalReads(triton::StoreOp store,
                                 ArrayRef<unsigned> reads,
                                 ArrayRef<Operation *> sources, Block *entry,
                                 Operation *&diagnosticOp) {
  SmallVector<Value> pending{store.getValue()};
  llvm::DenseSet<Value> visited;
  unsigned budget = 8192;
  for (unsigned id : reads) {
    diagnosticOp = sources[id];
    auto read = cast<triton::LoadOp>(diagnosticOp);
    if (store->getBlock() != entry || read->getBlock() != entry ||
        !read->isBeforeInBlock(store))
      return failure();
    if (visited.contains(read.getResult()))
      continue;
    while (!pending.empty() && budget) {
      --budget;
      Value current = pending.pop_back_val();
      if (!visited.insert(current).second)
        continue;
      if (current == read.getResult())
        break;
      Operation *op = current.getDefiningOp();
      if (op && !op->getNumRegions() && isMemoryEffectFree(op))
        llvm::append_range(pending, op->getOperands());
    }
    if (!visited.contains(read.getResult()))
      return failure();
  }
  return success();
}

// For dynamic grids prefer the first used axis. If all static axes are
// singletons keep the first too, so the dispatcher can explain fallback.
int selectAxis(ArrayRef<Operation *> sources, ArrayRef<int64_t> extents,
               BatchRequest request) {
  int first = -1;
  for (auto [i, source] : llvm::enumerate(sources)) {
    if (!source)
      continue;
    if (first < 0)
      first = i;
    if (extents.empty() ||
        (request.cv ? extents[i] % request.factor == 0 : extents[i] > 1))
      return i;
  }
  return first;
}
} // namespace

BatchRewrite::Result BatchRewrite::reject(StringRef reason) {
  setBatchDiagnostic(report, diagnosticOp, reason);
  return std::move(report);
}

BatchRewrite::Result BatchRewrite::run(bool fuseControlFlow) {
  if (!request.isValid())
    return failure();
  if (request.factor == 1) {
    report.status = "DISABLED";
    report.reason = "DISABLED";
    return std::move(report);
  }
  if (request.factor > 64)
    return reject("FACTOR_EXCEEDS_LANE_CAPACITY");
  if (!request.cv)
    report.vvLowering = "vector_lanes_v1";
  if (request.cv && !llvm::isPowerOf2_64(request.factor))
    return reject("CV_FACTOR_REQUIRES_POWER_OF_TWO");

  // Matrix operand dimensions have a separate layout contract.
  request.semanticOnly |= request.cv;
  unsigned indexBits = getBatchIndexBitWidth(module);
  auto reason = validateSource(indexBits);
  auto result =
      reason.empty() ? analyze(indexBits, fuseControlFlow) : reject(reason);
  // Keep the original description on declines. Successful VV plans add the
  // actual generated domains before this single serialization.
  if (succeeded(result) && aggregations && result->computationJSON.empty())
    result->computationJSON = llvm::formatv("{0}", computationJSON()).str();
  if (succeeded(result) && result->status == "REJECTED") {
    if (result->guardJSON.empty() && workspace.facts)
      result->guardJSON =
          llvm::formatv("{0}", batchEffectsJSON(*workspace.facts)).str();
    if (plan && (plan->strategy() == BatchStrategy::VectorLanes ||
                 plan->strategy() == BatchStrategy::MatrixBatch))
      result->layoutJSON = serializeBatchLayouts(plan->layouts());
  }
  return result;
}

std::string BatchRewrite::validateSource(unsigned indexBits) {
  if (module->hasAttr("hacc.block_mapping_owner") ||
      module->hasAttr(kProgramGridTransformsAttr) ||
      module->hasAttr("hacc.coalesce_factor"))
    return "ALREADY_MAPPED";
  if (!llvm::all_of(*module.getBody(),
                    [](Operation &op) { return isa<triton::FuncOp>(op); }))
    return "UNSUPPORTED_MODULE_OPERATION";
  for (auto f : module.getOps<triton::FuncOp>()) {
    diagnosticOp = f.getOperation();
    if (function || !f.isPublic())
      return "EXPECTED_SINGLE_PUBLIC_ENTRY";
    // Early returns lower to multiple blocks even with one public entry.
    if (f.getBody().getBlocks().size() != 1)
      return "MULTI_BLOCK_ENTRY_BODY";
    function = f;
  }
  if (!function || function.getFunctionType().getNumResults())
    return "UNSUPPORTED_ENTRY_SIGNATURE";
  for (Value arg : function.getArguments())
    if (arg.getType().isInteger(8) || !supportedScalar(arg.getType()))
      return "UNSUPPORTED_ENTRY_SIGNATURE";
  if (function->hasAttr("hacc.block_mapping_owner"))
    return "ALREADY_MAPPED";
  if (auto attr = function->getAttr("auto_blockify_size")) {
    auto size = dyn_cast<IntegerAttr>(attr);
    if (!size || size.getInt() != 1)
      return "G0_MAPPING_CONFLICT";
  }
  std::string normalizationReason;
  if (failed(normalizeBatchMemory(module, diagnosticOp, normalizationReason)))
    return normalizationReason;
  normalizeIdentityReductionReshapes(function);
  originalArgCount = function.getNumArguments();
  bool valid = collect();
  describeComputation();
  if (!valid)
    return "REGION_DEPTH_EXCEEDED";
  for (Operation *op : validated)
    if (auto reason = validateOp(*op, indexBits); !reason.empty())
      return reason;
  return {};
}

// Validation and loop-form checks use preorder. Public loop and aggregation
// IDs use postorder, even when a later source check declines the candidate.
bool BatchRewrite::collect() {
  unsigned depth = 0;
  bool valid = true;
  Operation *opaque = nullptr;
  workspace.indexSource(function, [&](Operation *op, const WalkStage &stage) {
    // Combiners have their own checks. Keep the full aggregation report
    // even for a rejected nested operation.
    if (!valid)
      return;
    if (opaque) {
      if (op == opaque && stage.isAfterAllRegions())
        opaque = nullptr;
      return;
    }
    if (stage.isBeforeAllRegions()) {
      if (&op->getBlock()->front() == op &&
          (depth > 8 || validated.size() > 8192)) {
        valid = false;
        return;
      }
      if (!depth)
        originals.push_back(op);
      validated.push_back(op);
      if (auto loop = dyn_cast<scf::ForOp>(op))
        loops.push_back(loop);
      if (isa<scf::IfOp, scf::ForOp>(op)) {
        cvControlFlow = request.cv;
        ++depth;
      } else if (op->getNumRegions())
        opaque = op;
    } else if (stage.isAfterAllRegions())
      --depth;
  });
  return valid;
}

std::string BatchRewrite::validateOp(Operation &op, unsigned indexBits) {
  diagnosticOp = &op;
  auto name = op.getName().getStringRef();
  ++report.operations[name.str()];
  if (name.starts_with("tt.atomic") || name == "tt.print" ||
      name == "tt.assert")
    return "UNSUPPORTED_EFFECT";
  if (name == "tt.call")
    return "UNSUPPORTED_CALL";
  const auto *descriptor = lookupBatchOp(name);
  if (!descriptor)
    return "UNSUPPORTED_BATCH_OP";
  if (!descriptor->implemented)
    return descriptor->specLevel == 'B' ? "BASIC_OP_NOT_IMPLEMENTED"
                                        : "UNSUPPORTED_BATCH_OP";
  if (auto dot = dyn_cast<triton::DotOp>(op)) {
    if (!request.cv)
      return "CV_OPT_IN_REQUIRED";
    auto a = cast<RankedTensorType>(dot.getA().getType());
    auto b = cast<RankedTensorType>(dot.getB().getType());
    auto c = cast<RankedTensorType>(dot.getC().getType());
    if (a.getRank() != 2 || b.getRank() != 2 || c.getRank() != 2)
      return "CV_REQUIRES_RANK_TWO_DOT";
    auto element = a.getElementType();
    bool floatingDot =
        (element.isF16() || element.isBF16() || element.isF32()) &&
        c.getElementType().isF32();
    bool integerDot = element.isSignlessInteger(8) &&
                      c.getElementType().isSignlessInteger(32);
    if (!(floatingDot || integerDot) || b.getElementType() != element ||
        dot.getType() != c)
      return "CV_UNSUPPORTED_DOT_TYPE";
  }
  if (failed(verifyBatchAttributes(&op, *descriptor)))
    return name == "tt.extern_elementwise" ? "UNSUPPORTED_EXTERNAL_FUNCTION"
                                           : "UNSUPPORTED_OPERATION_ATTRIBUTE";
  if (!byteOperationSupported(&op, request.cv))
    return "UNSUPPORTED_BYTE_OPERATION";
  if (isa<triton::ReshapeOp>(op) && op.hasAttr("allow_reorder"))
    return "CROSS_LANE_REORDER";
  if (isa<triton::ReshapeOp>(op) && op.hasAttr("efficient_layout"))
    return "UNSUPPORTED_LAYOUT_HINT";
  auto checkType = [&](Type type, int64_t factor) -> const char * {
    if (type.isIndex())
      return indexBits == 64 ? nullptr : "INDEX_LAYOUT_NOT_PROVEN";
    auto tile = dyn_cast<RankedTensorType>(type);
    int64_t count = tile ? batchTileElements(tile) : 1;
    if (!count || !supportedScalar(tile ? tile.getElementType() : type))
      return "UNSUPPORTED_TYPE_OR_RANK";
    if (tile && count > kMaxBatchTileElements / factor)
      return "TENSOR_SHAPE_BUDGET_EXCEEDED";
    return nullptr;
  };
  for (Type t : op.getOperandTypes())
    if (auto *reason = checkType(t, 1))
      return reason;
  for (Type t : op.getResultTypes())
    if (auto *reason = checkType(t, request.factor))
      return reason;
  if (isa<triton::BitcastOp>(op))
    if (isa<triton::PointerType>(
            getElementTypeOrSelf(op.getOperand(0).getType())) !=
        isa<triton::PointerType>(
            getElementTypeOrSelf(op.getResult(0).getType())))
      return "UNSUPPORTED_POINTER_BITCAST";
  if (isa<triton::GetProgramIdOp, triton::GetNumProgramsOp>(op)) {
    auto pid = dyn_cast<triton::GetProgramIdOp>(op);
    unsigned dim = static_cast<unsigned>(
        pid ? pid.getAxis() : cast<triton::GetNumProgramsOp>(op).getAxis());
    if (dim >= std::size(pidSources))
      return "INVALID_PROGRAM_AXIS";
    if (pid && !pidSources[dim])
      pidSources[dim] = &op;
  }
  if (isa<triton::ReduceOp, triton::ScanOp>(op)) {
    std::string reason;
    Operation *failedOp = nullptr;
    if (failed(verifyBatchReduction(&op, reason, failedOp))) {
      diagnosticOp = failedOp;
      return reason;
    }
    // Scans must stay inside one original program's row domain.
    if (!request.cv && isa<triton::ScanOp>(op) &&
        !hasBatchIndependentScanDomain(
            cast<RankedTensorType>(op.getOperand(0).getType()),
            op.getAttrOfType<IntegerAttr>("axis").getInt()))
      return "VV_SCAN_DOMAIN_NOT_SUPPORTED";
    for (Operation &nested : op.getRegion(0).front())
      ++report.operations[nested.getName().getStringRef().str()];
  } else if (op.getNumRegions() && !isa<scf::IfOp, scf::ForOp>(op))
    return "BASIC_CONTROL_FLOW_NOT_IMPLEMENTED";

  return {};
}

BatchRewrite::Result BatchRewrite::analyze(unsigned indexBits,
                                           bool fuseControlFlow) {
  BatchAnalyzer analyzer(function, indexBits, workspace);
  if (!request.cv) {
    auto aggregation = analyzer.analyzeAggregation();
    if (!aggregation.hasValue()) {
      if (aggregation.status() == decltype(aggregation)::Status::InternalError)
        return module.emitError(aggregation.diagnostic().reason), failure();
      diagnosticOp = analyzer.operation;
      return reject(analyzer.reason);
    }
  }
  if (request.cv && !report.operations.count("tt.dot"))
    return reject("CV_DOT_REQUIRED");

  SmallVector<int64_t, 3> extents;
  if (axis < 0) {
    extents = staticGridExtents(module);
    axis = selectAxis(pidSources, extents, request);
  }
  if (axis < 0)
    return reject("NO_PROGRAM_AXIS");
  if (!pidSources[axis])
    return reject("UNUSED_BATCH_AXIS");
  auto collected = analyzer.collect(cvControlFlow, diagnosticOp);
  if (!collected.hasValue()) {
    const auto &first = collected.diagnostic();
    if (collected.status() == decltype(collected)::Status::InternalError) {
      module.emitError(first.reason);
      return failure();
    }
    applyBatchDiagnostic(report, first);
    return std::move(report);
  }
  workspace.facts = std::move(collected).takeValue();
  bool probe = request.axis < 0 && !request.cv && !request.semanticOnly;
  for (auto [id, fact] : llvm::enumerate(workspace.facts->accesses())) {
    if (fact.deviceAddress)
      pendingTerminalReads.push_back(id);
    probe &= !fact.deviceAddress && fact.loopIDs.empty();
  }
  int analyzedAxis = -1;
  if (probe) {
    BatchLayoutPlanner planner(*workspace.facts);
    // Do not trade a full group for a shorter contiguous column.
    for (int candidate = 0; candidate < 3; ++candidate) {
      if (!pidSources[candidate] ||
          (!extents.empty() &&
           (extents[candidate] <= 1 || (extents[candidate] < request.factor &&
                                        extents[axis] >= request.factor))))
        continue;
      auto layouts = planner.plan(candidate, request.factor);
      // Only the last complete variation belongs to the current workspace.
      auto analyze = [&] {
        BatchAnalyzer trial(function, indexBits, workspace);
        bool valid = succeeded(trial.analyzeVariation(candidate));
        analyzedAxis = valid ? candidate : -1;
        return valid;
      };
      if (BatchMemoryRewriter::probeColumnRegion(function, workspace, layouts,
                                                 analyze)) {
        axis = candidate;
        sourceLayouts = std::move(layouts);
        return checkLoops(fuseControlFlow);
      }
      if (candidate == axis)
        sourceLayouts = std::move(layouts);
    }
  }
  if (analyzedAxis != axis && failed(analyzer.analyzeVariation(axis))) {
    diagnosticOp = analyzer.operation;
    return reject(analyzer.reason);
  }

  return checkLoops(fuseControlFlow);
}

BatchRewrite::Result BatchRewrite::checkLoops(bool fuseControlFlow) {
  // Matrix lanes retain scalar, uniform loop bounds.
  auto varies = [&](Value value) { return workspace.isVarying(value); };
  if (cvControlFlow) {
    for (auto loop : loops)
      if (llvm::any_of(
              loop.getOperands().take_front(loop.getNumControlOperands()),
              varies)) {
        diagnosticOp = loop;
        return reject("CV_VARYING_LOOP_BOUND");
      }
  } else {
    auto form = checkBatchLoopForm(function, loops, varies);
    if (!form.hasValue()) {
      applyBatchDiagnostic(report, form.diagnostic());
      return std::move(report);
    }
    programLoopOp = std::move(form).takeValue();
  }
  if (programLoopOp) {
    // Reuse the analysis traversal; IDs also index the serialized loop facts.
    auto id = workspace.loopID(programLoopOp.getOperation());
    if (!id)
      return module.emitError("missing validated batch source loop"), failure();

    programLoop = workspace.facts->findLoop(*id);
    if (!programLoop) {
      diagnosticOp = programLoopOp;
      return reject("LOOP_WITHOUT_MEMORY_ACCESS");
    }
  }
  auto legality = isSafeToBatchLoop(programLoop, axis);
  if (!legality.hasValue()) {
    diagnosticOp = programLoopOp;
    return reject(legality.diagnostic().reason);
  }

  logicalAxis = std::move(legality).takeValue();

  if (!request.cv && failed(planEffects()))
    return reject("UNPROVEN_MEMORY_NONINTERFERENCE");
  auto result = request.cv ? rewriteCV(fuseControlFlow) : rewriteVV();
  // Before acceptance the candidate owns the obligations. After acceptance
  // the immutable plan owns them. Declines retain diagnostic evidence only.
  if (succeeded(result) && result->status == "REJECTED" && effectsPlanned) {
    auto guard = encodeBatchPendingGuard(
        *workspace.facts,
        plan ? plan->effects()
             : ArrayRef<BatchEffectObligation>(pendingEffects),
        plan ? plan->terminalReads() : ArrayRef<unsigned>(pendingTerminalReads),
        axis, request.factor, matrixExtensions);
    if (!guard)
      return failure();
    result->guardJSON = std::move(*guard);
  }
  return result;
}

LogicalResult BatchRewrite::planEffects() {
  triton::StoreOp store;
  bool conflictingEffects = false;
  for (auto [id, fact] : llvm::enumerate(workspace.facts->accesses())) {
    Operation *op = workspace.sourceAccesses()[id];
    conflictingEffects |= fact.isVolatile || (fact.write && store);
    if (fact.write)
      store = cast<triton::StoreOp>(op);
    bool uniform = !fact.write && !fact.isVolatile &&
                   !workspace.isVarying(op->getResult(0));
    BatchEffectRule rule = fact.deviceAddress ? BatchEffectRule::ReplicateEffect
                           : fact.isVolatile ? BatchEffectRule::PreserveVolatile
                           : uniform    ? BatchEffectRule::ShareInvariantLoad
                           : fact.write ? BatchEffectRule::SupportedEffect
                                        : BatchEffectRule::ReplicateEffect;
    bool byteDomain =
        fact.write || fact.isVolatile || fact.normalizedPointer || uniform;
    pendingEffects.push_back({static_cast<unsigned>(id), rule,
                              byteDomain
                                  ? BatchEffectProof::ByteDomain
                                  : BatchEffectProof::LaneCorrespondence});
  }
  // An opaque read must feed the sole terminal write through pure SSA.
  if (!store)
    pendingTerminalReads.clear();
  else if (!pendingTerminalReads.empty()) {
    diagnosticOp = workspace.sourceAccesses()[pendingTerminalReads.front()];
    if (conflictingEffects ||
        failed(proveTerminalReads(store, pendingTerminalReads,
                                  workspace.sourceAccesses(),
                                  &function.getBody().front(), diagnosticOp)))
      return failure();
  }
  effectsPlanned = true;
  return success();
}

bool BatchRewrite::acceptPlan(BatchStrategy strategy,
                              std::optional<BatchLogicalAxis> loopAxis) {
  bool lanes = strategy == BatchStrategy::VectorLanes ||
               strategy == BatchStrategy::MatrixBatch;
  if (lanes && sourceLayouts.empty())
    sourceLayouts =
        BatchLayoutPlanner(*workspace.facts).plan(axis, request.factor);
  if (!lanes)
    sourceLayouts.clear();
  // The source location and control context only matter for the chosen axis.
  for (auto &layout : sourceLayouts) {
    auto *source = workspace.sourceAccesses()[layout.accessID];
    const auto &fact = workspace.facts->access(layout.accessID);
    layout.controlFlowIndependent =
        isa<triton::FuncOp>(source->getParentOp()) && !fact.deviceAddress &&
        fact.byteOffset &&
        !BatchExpr::contains(fact.byteOffset, BatchExpr::Unknown) &&
        !BatchExpr::contains(fact.mask, BatchExpr::Unknown);
    llvm::raw_string_ostream stream(layout.location);
    source->getLoc().print(stream);
  }
  auto accepted = BatchPlan::createChecked(
      workspace.facts, axis, request.factor, strategy, loopAxis,
      std::move(sourceLayouts), std::move(pendingEffects),
      std::move(pendingTerminalReads));
  if (!accepted.hasValue()) {
    module.emitError(accepted.diagnostic().reason);
    return false;
  }
  plan = std::move(accepted).takeValue();
  return true;
}

BatchRewrite::Result BatchRewrite::rewriteVV() {
  markAggregations();
  auto loopFacts = workspace.facts->loops();
  // A single uniform top-level loop can reuse the program-loop legality proof.
  // Absence of a program loop already proves that its bounds are uniform.
  scf::ForOp scheduledLoop = programLoopOp;
  const BatchLoopFact *scheduledFact = programLoop;
  auto scheduledAxis = logicalAxis;
  if (!scheduledLoop && loopFacts.size() == 1 && loops.size() == 1 &&
      loops.front()->getParentOp() == function.getOperation()) {
    scheduledLoop = loops.front();
    scheduledFact = &loopFacts.front();
    auto scheduled = isSafeToBatchLoop(scheduledFact, axis);
    scheduledAxis =
        scheduled.hasValue() ? std::move(scheduled).takeValue() : std::nullopt;
  }
  auto loopLowering = selectBatchLoopLowering(
      scheduledFact, scheduledAxis ? &*scheduledAxis : nullptr, request.factor);
  if (!request.semanticOnly &&
      loopLowering == BatchSchedule::SequentialIterations) {
    if (validated.size() > 8192 / request.factor)
      return reject("LOOP_GROUP_CODE_SIZE_EXCEEDED");
    if (!acceptPlan(BatchStrategy::SequentialLoop, scheduledAxis))
      return failure();
    return rewriteSequential(scheduledLoop);
  }
  if (!acceptPlan(BatchStrategy::VectorLanes, scheduledAxis))
    return failure();
  ArrayRef<BatchLayoutPlan> layouts = plan->layouts();

  // Uniform pointwise loops need a row view when all accesses stay inside
  // the loop, with independent masks and no recurrence or reduction.
  if (scheduledFact && !scheduledFact->carriesValues && plan->logicalAxis() &&
      plan->logicalAxis()->distribution == BatchLogicalAxis::Blocked &&
      batchLoopBoundsAreLaneUniform(*scheduledFact, axis) &&
      !report.operations.count("scf.if") &&
      !report.operations.count("tt.reduce") &&
      !report.operations.count("tt.scan") &&
      !report.operations.count("tt.dot") && !layouts.empty() &&
      llvm::all_of(layouts, [&](const BatchLayoutPlan &layout) {
        const auto &fact = workspace.facts->accesses()[layout.accessID];
        return layout.action == BatchLayoutPlan::Keep &&
               layout.reason == "ALREADY_STRUCTURED" &&
               layout.maskClass == "independent_axes" && !fact.deviceAddress &&
               !fact.isVolatile && !fact.shape.empty() &&
               llvm::count_if(fact.shape,
                              [](int64_t size) { return size != 1; }) <= 1 &&
               fact.loopIDs.size() == 1 &&
               fact.loopIDs.front() == scheduledFact->id;
      })) {
    diagnosticOp = scheduledLoop;
    return reject("LOOP_POINTWISE_MEMORY_VIEW_REQUIRED");
  }

  // Retiling makes the induction variable a shared scalar. A bridge must
  // reconstruct lane-dependent addresses before source handles are erased.
  if (programLoopOp && plan->logicalAxis())
    for (const auto &layout : layouts)
      if (!workspace.facts->accesses()[layout.accessID].loopIDs.empty() &&
          !layout.linearMemoryView) {
        diagnosticOp = workspace.sourceAccesses()[layout.accessID];
        return reject("LOOP_ACCESS_NOT_PROVEN");
      }

  return lowerLanes();
}

BatchRewrite::Result BatchRewrite::rewriteSequential(scf::ForOp scheduledLoop) {
  report.vvLowering = "sequential_iterations_v1";
  report.selectedAxis = plan->axis();
  report.laneWidth = plan->factor();
  if (failed(markBatchEffects(workspace.sourceAccesses())))
    return module.emitError("missing source VV effect"), failure();
  workspace.invalidateSource();
  if (failed(groupBatchLoopIterations(scheduledLoop, plan->factor())))
    return failure();
  if (failed(finalizeComputation(true)) || failed(setGridMapping()))
    return failure();
  return publish(BatchSchedule::SequentialIterations);
}

LogicalResult BatchRewrite::setGridMapping() {
  // Sequential iteration groups keep the original grid and entry ABI.
  if (!plan->preservesGrid()) {
    ProgramGridTransformContract contract;
    contract.version = 3;
    contract.transforms.push_back(
        {0, plan->axis(), plan->factor(), false, false});
    if (failed(setProgramGridTransformContract(module, contract)))
      return failure();
  }
  auto owner = StringAttr::get(module.getContext(), "block_batching");
  module->setAttr("hacc.block_mapping_owner", owner);
  function->setAttr("hacc.block_mapping_owner", owner);
  return success();
}

BatchRewrite::Result BatchRewrite::finalizeLanes(Value group,
                                                 bool maskedBatch) {
  Builder builder(module.getContext());
  if (!request.cv && failed(finalizeComputation(false)))
    return failure();
  if (failed(setGridMapping()))
    return module.emitError(
               "block batching generated an invalid grid contract"),
           failure();
  // Views inspect the lifted IR before editing it. For semantic-only lanes
  // the finalizer verifies this same generation after consuming its markers.
  if (!request.semanticOnly && failed(verify(module)))
    return module.emitError("block batching generated invalid TTIR"), failure();
  auto closure = module.walk([&](Operation *op) {
    auto name = op->getName().getStringRef();
    const auto *descriptor = lookupBatchOp(name);
    if (!descriptor || !descriptor->implemented ||
        (descriptor->model != BatchModel::Structural &&
         failed(verifyBatchAttributes(op, *descriptor)))) {
      op->emitError("GENERATED_OP_CLOSURE_INVALID");
      return WalkResult::interrupt();
    }
    // Install compiler-only markers after checking each dot's attributes.
    if (maskedBatch && isa<triton::DotOp>(op))
      op->setAttr("tt.cv_batch_full_mkn", builder.getUnitAttr());
    return WalkResult::advance();
  });
  if (closure.wasInterrupted())
    return failure();
  if (!request.cv && failed(markBatchEffects(workspace.semanticAccesses)))
    return module.emitError("missing generated VV effect"), failure();
  auto layoutResults = initialBatchLayoutResults(plan->layouts());
  if (!request.semanticOnly &&
      failed(BatchMemoryRewriter::rewriteViews(
          function, workspace, *plan, layoutResults, group, originalArgCount)))
    return failure();
  workspace.invalidateGenerated();

  return publish(BatchSchedule::ProgramLanes, std::move(layoutResults));
}

// Check the emitted schedule and requested domain against the accepted plan
// before publishing an executable runtime guard.
BatchRewrite::Result
BatchRewrite::publish(BatchSchedule emitted,
                      SmallVector<BatchLayoutResult, 0> layouts) {
  auto applied = BatchRewriteFinalizer::createChecked(
      module, plan, originalArgCount, std::move(layouts),
      request.cv ? BatchVerification::StructuredMatrix
                 : BatchVerification::EffectCorrespondence,
      emitted, std::move(matrixExtensions));
  if (!applied.hasValue())
    return module.emitError(applied.diagnostic().reason), failure();
  auto verified = std::move(applied).takeValue();
  report.layoutJSON = serializeBatchLayoutResults(verified.plan().layouts(),
                                                  verified.layouts());
  auto encoded = encodeBatchGuard(verified);
  if (!encoded.hasValue())
    return module.emitError(encoded.diagnostic().reason), failure();
  report.guardJSON = std::move(encoded).takeValue();
  report.status = "REWRITTEN";
  report.reason = "";
  return std::move(report);
}

namespace {
// Both entry points rewrite a private sandbox; they differ only in whether
// a successful result is committed.
FailureOr<BatchRewriteReport>
rewriteInSandbox(ModuleOp module, BatchRequest request, bool commit) {
  OwningOpRef<ModuleOp> sandbox(module.clone());
  auto result = BatchRewrite(sandbox.get(), request).run();
  if (commit && succeeded(result) && result->status == "REWRITTEN") {
    ModuleOp candidate = sandbox.get();
    module->setAttrs(candidate->getAttrs());
    module.getBodyRegion().takeBody(candidate.getBodyRegion());
  }
  return result;
}
} // namespace

FailureOr<BatchRewriteReport> rewriteBlockBatching(ModuleOp module,
                                                   BatchRequest request) {
  return rewriteInSandbox(module, request, /*commit=*/true);
}

FailureOr<BatchRewriteReport> probeBlockBatching(ModuleOp module,
                                                 BatchRequest request) {
  return rewriteInSandbox(module, request, /*commit=*/false);
}
} // namespace mlir::triton::cfg
