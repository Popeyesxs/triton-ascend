// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "BatchRewrite.h"
#include "TritonToGraph/BlockBatching/BatchOpRegistry.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/FormatVariadic.h"
#include <limits>

namespace mlir::triton::cfg {
namespace {
constexpr llvm::StringLiteral vvAggregationId = "__vv_aggregation_id";
}

void BatchRewrite::markAggregations() {
  Builder builder(function.getContext());
  for (auto [op, id] : workspace.aggregations)
    op->setAttr(vvAggregationId, builder.getI64IntegerAttr(*id));
}

static constexpr llvm::StringLiteral effectID = "__vv_effect_id";
static bool matchesBatchMemoryPolicy(Operation *op,
                                     const BatchFacts::Access &source) {
  if (!isa<triton::LoadOp, triton::StoreOp>(op))
    return false;
  const auto memory = batchMemoryAccess(op);
  return memory.write == source.write &&
         memory.isVolatile == source.isVolatile &&
         memory.cache == source.cache && memory.evict == source.evict;
}
LogicalResult BatchRewrite::verifyEffects(ArrayRef<Operation *> effects) {
  if (effects.size() != plan->facts().accesses().size())
    return failure();
  for (auto [id, op] : llvm::enumerate(effects)) {
    if (!op || !matchesBatchMemoryPolicy(op, plan->facts().access(id)))
      return failure();
    if (!plan->isMatrix())
      op->setAttr(effectID, Builder(op->getContext()).getI64IntegerAttr(id));
  }
  return success();
}

// Consume correspondence markers in the same postorder traversal that
// verifies lane op closure. Sequential groups instead use the SCF unroller.
LogicalResult BatchRewrite::verifyEmission(bool maskedBatch, Value group) {
  const bool sequential = plan->preservesGrid();
  const bool views = !sequential && !request.cv && !request.semanticOnly &&
                     llvm::any_of(plan->layouts(), [](const auto &slot) {
                       return slot.geometry->action != BatchLayoutPlan::Keep;
                     });
  // Views inspect the lifted generation before editing it. Semantic
  // lanes have only one generation, verified at final publication.
  if ((views || (request.cv && !request.semanticOnly)) &&
      failed(verify(module)))
    return module.emitError("block batching generated invalid TTIR"), failure();
  const auto &facts = plan->facts();
  SmallVector<unsigned> counts(request.cv ? 0 : facts.accesses().size());
  SmallVector<Operation *, 8> observed;
  auto checkEffect = [&](Operation *op, bool defer = false) -> WalkResult {
    if (!isa<triton::LoadOp, triton::StoreOp>(op))
      return WalkResult::advance();
    if (defer) {
      observed.push_back(op);
      return WalkResult::advance();
    }
    auto id = dyn_cast_or_null<IntegerAttr>(op->removeAttr(effectID));
    if (!id || id.getInt() < 0 || size_t(id.getInt()) >= counts.size() ||
        (views && workspace.semanticAccesses[id.getInt()] != op) ||
        !matchesBatchMemoryPolicy(op, facts.access(id.getInt())))
      return op->emitError("invalid finalized VV effect correspondence");
    ++counts[id.getInt()];
    return WalkResult::advance();
  };
  // Mark only the last IR generation. For views the semantic operations
  // must first pass attribute validation and their clones inherit the IDs.
  if (!sequential && !views &&
      failed(verifyEffects(workspace.semanticAccesses)))
    return function.emitError("missing or invalid planned memory effect");
  unsigned generated = 0;
  auto checked = module.walk([&](Operation *op) -> WalkResult {
    if (!request.cv && checkEffect(op, views).wasInterrupted())
      return WalkResult::interrupt();
    bool aggregation = !request.cv && isa<triton::ReduceOp, triton::ScanOp>(op);
    auto id =
        aggregation
            ? dyn_cast_or_null<IntegerAttr>(op->removeAttr(vvAggregationId))
            : IntegerAttr{};
    if (!sequential) {
      const auto *model = lookupBatchOp(op->getName().getStringRef());
      if (!model || !model->implemented ||
          (model->model != BatchModel::Structural &&
           failed(verifyBatchAttributes(op, *model))))
        return op->emitError("GENERATED_OP_CLOSURE_INVALID");
      // Install compiler-only markers after checking each dot's attributes.
      if (maskedBatch && isa<triton::DotOp>(op))
        op->setAttr("tt.cv_batch_full_mkn", UnitAttr::get(op->getContext()));
    }
    if (!aggregation)
      return WalkResult::advance();
    auto invalid = [&] {
      return op->emitError("invalid VV aggregation correspondence");
    };
    if (!id || id.getInt() < 0 ||
        static_cast<size_t>(id.getInt()) >= aggregations->size() ||
        !op->getNumOperands())
      return invalid();
    auto &a = (*aggregations)[id.getInt()];
    auto type = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    auto axis = op->getAttrOfType<IntegerAttr>("axis");
    if (!a.valid() || !type || !axis || a.scan != isa<triton::ScanOp>(op) ||
        a.inputs.size() != op->getNumOperands())
      return invalid();
    // A uniform operation can retain its domain in either schedule.
    bool prefix = !sequential && type.getRank() == a.type.getRank() + 1;
    if (type.getShape().drop_front(prefix) != a.type.getShape() ||
        (prefix && type.getDimSize(0) != request.factor) ||
        axis.getInt() != a.axis + prefix)
      return invalid();
    a.targets.push_back({generated++, type, prefix});
    return WalkResult::advance();
  });
  if (checked.wasInterrupted())
    return failure();
  if (views) {
    outcomes.resize(plan->layouts().size());
    if (workspace.semanticAccesses.size() != outcomes.size() ||
        failed(verifyEffects(workspace.semanticAccesses)))
      return function.emitError("missing or invalid planned memory effect");
    if (failed(rewriteViews(group)))
      return failure();
    if (llvm::any_of(outcomes,
                     [](const auto &result) { return result.projection; })) {
      if (function.walk([&](Operation *op) { return checkEffect(op); })
              .wasInterrupted())
        return failure();
    } else
      for (Operation *op : observed)
        if (checkEffect(op).wasInterrupted())
          return failure();
  }
  if (request.cv)
    return success();
  for (auto [id, count] : llvm::enumerate(counts)) {
    bool grouped = sequential && llvm::is_contained(facts.access(id).loopIDs,
                                                    plan->groupedLoop()->id);
    if (grouped ? (count != plan->factor() && count != plan->factor() + 1)
                : count != 1)
      return function.emitError("invalid finalized VV effect multiplicity");
  }
  for (const auto &a : *aggregations)
    if (a.targets.empty() || (!sequential && a.targets.size() != 1))
      return function.emitError("missing VV aggregation correspondence"),
             failure();
  return success();
}

BatchDiagnostic snapshotBatchDiagnostic(Operation *op, llvm::StringRef stage,
                                        llvm::StringRef reason) {
  BatchDiagnostic report{reason.str(),
                         stage.str(),
                         op->getName().getStringRef().str(),
                         llvm::formatv("{0}", op->getLoc()).str(),
                         "BlockBody",
                         {}};
  for (auto *region = op->getParentRegion(); region;
       region = region->getParentRegion()) {
    auto *parent = region->getParentOp();
    if (isa<triton::ReduceOp>(parent))
      report.context = "ReduceCombiner";
    else if (isa<triton::ScanOp>(parent))
      report.context = "ScanCombiner";
    else if (isa<scf::ForOp>(parent))
      report.context = "ForBody";
    else if (auto branch = dyn_cast<scf::IfOp>(parent))
      report.context = region == &branch.getThenRegion() ? "IfThen" : "IfElse";
    else
      continue;
    break;
  }
  return report;
}

void applyBatchDiagnostic(BatchAnalysisReport &report,
                          const BatchDiagnostic &detail) {
  report.reason = detail.reason;
  report.operation = detail.operation;
  report.context = detail.context;
  report.location = detail.location;
}

FailureOr<BatchAnalysisReport> analyzeBlockBatching(ModuleOp module,
                                                    BatchRequest request) {
  if (!request.isValid())
    return failure();
  BatchAnalysisReport report;
  if (request.factor > std::numeric_limits<int32_t>::max()) {
    report.reason = "FACTOR_OUT_OF_RANGE";
    return report;
  }
  if (request.factor != 1 &&
      llvm::count_if(module.getOps<triton::FuncOp>(),
                     [](triton::FuncOp f) { return f.isPublic(); }) != 1) {
    report.reason = "EXPECTED_SINGLE_PUBLIC_ENTRY";
    return report;
  }
  request.semanticOnly = true;
  auto rewrite = BatchRewrite(request).rewriteInSandbox(
      module, BatchRewrite::Mode::Analyze);
  if (failed(rewrite))
    return failure();
  // The source was never normalized. Count its operations, not the sandbox's.
  if (request.factor != 1) {
    rewrite->operations.clear();
    module.walk([&](Operation *op) {
      ++rewrite->operations[op->getName().getStringRef().str()];
    });
  }
  return BatchAnalysisReport(std::move(*rewrite));
}
} // namespace mlir::triton::cfg
