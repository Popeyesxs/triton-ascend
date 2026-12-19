// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchRewriteFinalizer.h"
#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "TritonToGraph/ProgramGridTransform.h"
#include "mlir/IR/Verifier.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
namespace mlir::triton::cfg {
static constexpr llvm::StringLiteral effectID = "__vv_effect_id";
static bool matchesBatchMemoryPolicy(Operation *op,
                                     const BatchFacts::Access &source) {
  if (auto load = dyn_cast<triton::LoadOp>(op))
    return !source.write && load.getIsVolatile() == source.isVolatile &&
           static_cast<int64_t>(load.getCache()) == source.cache &&
           static_cast<int64_t>(load.getEvict()) == source.evict;
  auto store = dyn_cast<triton::StoreOp>(op);
  return store && source.write && !source.isVolatile &&
         static_cast<int64_t>(store.getCache()) == source.cache &&
         static_cast<int64_t>(store.getEvict()) == source.evict;
}
LogicalResult verifyBatchEffects(const BatchPlan &plan,
                                 ArrayRef<Operation *> effects) {
  if (effects.size() != plan.facts().accesses().size())
    return failure();
  for (auto [id, op] : llvm::enumerate(effects)) {
    if (!op || !matchesBatchMemoryPolicy(op, plan.facts().access(id)))
      return failure();
    if (!plan.isMatrix())
      op->setAttr(effectID, Builder(op->getContext()).getI64IntegerAttr(id));
  }
  return success();
}

LogicalResult BatchRewriteFinalizer::publish(
    ModuleOp module, const BatchPlan *plan, unsigned originalArgCount,
    ArrayRef<BatchLayoutResult> layouts, bool matrix, BatchSchedule schedule,
    const llvm::json::Object &extensions, BatchRewriteReport &report) {
  auto fail = [&](StringRef reason) -> LogicalResult {
    return module.emitError(reason);
  };
  if (!plan || plan->schedule() != schedule || plan->isMatrix() != matrix ||
      (!matrix && !extensions.empty()))
    return fail("invalid finalized batch strategy");
  if (layouts.size() != plan->layouts().size())
    return fail("incomplete finalized batch layouts");
  for (auto [planned, result] : llvm::zip_equal(plan->layouts(), layouts))
    if (result.projection &&
        (!result.refusal.empty() ||
         planned.geometry->action == BatchLayoutPlan::Keep ||
         !planned.geometry->canMaterialize()))
      return fail("invalid finalized batch layout outcome");
  triton::FuncOp function;
  for (auto candidate : module.getOps<triton::FuncOp>())
    if (candidate.isPublic()) {
      if (function)
        return fail("multiple finalized batch entry points");
      function = candidate;
    }
  if (!function || function.getNumArguments() !=
                       originalArgCount + plan->hiddenExtentCount())
    return fail("invalid finalized batch entry ABI");
  auto grid = module->getAttr(kProgramGridTransformsAttr);
  if (plan->preservesGrid()) {
    if (grid || !plan->groupedLoop())
      return fail("invalid finalized sequential grid");
  } else {
    if (!hasProgramGridHiddenExtentArguments(function, 3) || !grid)
      return fail("missing finalized batch grid ABI");
    auto contract = parseProgramGridTransformContract(grid);
    if (failed(contract) || contract->version != 3 ||
        contract->transforms.size() != 1)
      return fail("invalid finalized batch grid contract");
    const auto &transform = contract->transforms.front();
    if (transform.axis != plan->axis() || transform.factor != plan->factor() ||
        transform.order != 0 || transform.persistentCoverage ||
        transform.gridStrideAbiVerified)
      return fail("invalid finalized batch grid transform");
  }
  if (matrix) {
    for (const auto &entry : extensions)
      if (!StringRef(entry.first).starts_with("cv_"))
        return fail("invalid matrix guard extension");
  } else {
    // Source memory policy is authoritative even after the original IR is gone.
    const auto &facts = plan->facts();
    SmallVector<size_t> counts(facts.accesses().size());
    auto matched = function.walk([&](Operation *op) -> WalkResult {
      if (!isa<triton::LoadOp, triton::StoreOp>(op))
        return WalkResult::advance();
      auto id = dyn_cast_or_null<IntegerAttr>(op->removeAttr(effectID));
      if (!id || id.getInt() < 0 ||
          static_cast<size_t>(id.getInt()) >= counts.size() ||
          !matchesBatchMemoryPolicy(op, facts.access(id.getInt())))
        return WalkResult::interrupt();
      ++counts[id.getInt()];
      return WalkResult::advance();
    });
    if (matched.wasInterrupted())
      return fail("invalid finalized VV effect correspondence");
    for (auto [id, count] : llvm::enumerate(counts)) {
      bool grouped =
          plan->preservesGrid() &&
          llvm::is_contained(facts.access(id).loopIDs, plan->groupedLoop()->id);
      if (grouped ? (count != static_cast<size_t>(plan->factor()) &&
                     count != static_cast<size_t>(plan->factor() + 1))
                  : count != 1)
        return fail("invalid finalized VV effect multiplicity");
    }
  }
  if (failed(verify(module)))
    return fail("invalid finalized batch IR");
  report.layoutJSON = serializeBatchLayouts(plan->layouts(), layouts);
  report.guardJSON = encodeGuard(*plan, layouts, extensions);
  report.status = "REWRITTEN";
  report.reason.clear();
  return success();
}
} // namespace mlir::triton::cfg
