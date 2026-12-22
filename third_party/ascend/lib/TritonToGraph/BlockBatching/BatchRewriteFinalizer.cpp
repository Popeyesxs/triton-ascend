// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "BatchRewrite.h"
#include "TritonToGraph/BlockBatching/ReductionModels.h"
#include "TritonToGraph/ProgramGridTransform.h"
#include "mlir/IR/Verifier.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/JSON.h"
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

std::string BatchRewrite::computationJSON(bool mapped) const {
  std::string result;
  llvm::raw_string_ostream out(result);
  llvm::json::OStream s(out);
  auto numbers = [&](StringRef key, const auto &values) {
    s.attributeArray(key, [&] {
      for (auto n : values)
        s.value(n);
    });
  };
  s.objectBegin();
  s.attributeArray("aggregations", [&] {
    for (auto [id, a] : llvm::enumerate(*aggregations)) {
      s.objectBegin();
      s.attribute("arity", a.inputs.size());
      if (a.valid())
        s.attribute("axis_extent", a.type.getDimSize(a.axis));
      s.attribute("conditional_depth", a.branches);
      numbers("direct_input_aggregations", a.inputs);
      if (a.valid()) {
        s.attribute("domain", !a.scan ? "original_program_reduction"
                              : hasBatchIndependentScanDomain(a.type, a.axis)
                                  ? "independent_row_scan"
                                  : "unsupported_multidimensional_scan");
        auto nonUnit = [](int64_t n) { return n != 1; };
        auto shape = a.type.getShape();
        std::optional<unsigned> axis;
        if (nonUnit(shape[a.axis]))
          axis = llvm::count_if(shape.take_front(a.axis), nonUnit);
        s.attribute("effective_axis", axis);
        numbers("effective_shape", llvm::make_filter_range(shape, nonUnit));
      } else
        s.attribute("domain", "unproven");
      s.attribute("id", id);
      s.attribute("kind", a.scan ? "scan" : "reduce");
      if (a.valid())
        s.attribute("lifted_axis",
                    a.axis + (a.targets.empty() || a.targets.front().prefix));
      s.attribute("loop_depth", a.loops);
      if (!a.targets.empty()) {
        s.attributeBegin("mapped_operations");
        s.arrayBegin();
        for (auto [target, type, prefix] : a.targets) {
          s.objectBegin();
          s.attribute("axis", a.axis + prefix);
          s.attribute("batch_prefix", prefix);
          s.attribute("id", target);
          numbers("shape", type.getShape());
          s.objectEnd();
        }
        s.arrayEnd();
        s.attributeEnd();
      }
      if (a.valid()) {
        s.attribute("original_axis", a.axis);
        numbers("original_shape", a.type.getShape());
      }
      s.objectEnd();
    }
  });
  s.attribute("lane_policy", "separate_original_domains");
  if (mapped)
    s.attribute("schedule", plan->preservesGrid() ? "sequential_iterations"
                                                  : "program_lanes");
  s.attribute("scope", "normalized_original_program");
  if (mapped)
    s.attribute("stage", "semantic_ttir_before_memory_views");
  s.attribute("version", mapped ? 2 : 1);
  s.objectEnd();
  return result;
}

// Finalization checks the candidate in its own sandbox. Do not accept a
// separately supplied module, schedule contract or effect table.
BatchRewrite::Result
BatchRewrite::publish(BatchSchedule emitted,
                      ArrayRef<BatchLayoutResult> layouts) {
  auto fail = [&](StringRef reason) -> Result {
    return module.emitError(reason), failure();
  };
  if (!plan || plan->schedule() != emitted || plan->isMatrix() != request.cv ||
      (!request.cv && !matrix.empty()))
    return fail("invalid finalized batch strategy");
  if (layouts.size() != plan->layouts().size())
    return fail("incomplete finalized batch layouts");
  for (auto [planned, result] : llvm::zip_equal(plan->layouts(), layouts))
    if (result.projection &&
        (!result.refusal.empty() ||
         planned.geometry->action == BatchLayoutPlan::Keep ||
         !planned.geometry->canMaterialize()))
      return fail("invalid finalized batch layout outcome");
  for (auto candidate : module.getOps<triton::FuncOp>())
    if (candidate.isPublic() && candidate != function)
      return fail("multiple finalized batch entry points");
  if (!function || !function.isPublic() ||
      function.getNumArguments() !=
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
  if (!request.cv) {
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
  // These explicit zero keys are part of the published control contract.
  if (cvControlFlow) {
    report.operations.try_emplace("scf.for");
    report.operations.try_emplace("scf.if");
  }
  BatchGuardWriter::encodeGuard(report, plan->facts(), &plan->effects(),
                                plan->axis(), plan->factor(), matrix,
                                plan.get(), layouts);
  report.status = "REWRITTEN";
  report.reason.clear();
  return std::move(report);
}
} // namespace mlir::triton::cfg
