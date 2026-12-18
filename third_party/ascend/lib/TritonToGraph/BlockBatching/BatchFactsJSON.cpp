// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchFactsJSON.h"
#include "TritonToGraph/BlockBatching/BatchRewriteResult.h"
#include "llvm/Support/FormatVariadic.h"

namespace mlir::triton::cfg {
namespace {
llvm::json::Value exprJSON(const BatchExpr &self);
} // namespace

llvm::json::Value batchEffectsJSON(const BatchFacts &facts) {
  llvm::json::Array accesses;
  using A = llvm::json::Array;
  for (auto [id, slot] : llvm::enumerate(facts.effects())) {
    const auto &fact = facts.access(id);
    A checks, shape, loops;
    for (const auto &step : fact.pointerChecks)
      checks.push_back(batchExprJSON(step));
    if (slot.jointWidth)
      shape.push_back(slot.jointWidth);
    else
      for (int64_t extent : fact.shape)
        shape.push_back(extent);
    for (unsigned loop : fact.loopIDs)
      loops.push_back(batchLoopJSON(*facts.findLoop(loop)));
    accesses.push_back(llvm::json::Object{
        {"root", fact.root},
        {"offset", batchExprJSON(slot.offset ? slot.offset : fact.byteOffset)},
        {"shape", std::move(shape)},
        {"mask", batchExprJSON(slot.mask ? slot.mask : fact.mask)},
        {"write", fact.write},
        {"bytes", fact.bytes},
        {"pointer_checks", std::move(checks)},
        {"loops", std::move(loops)},
        {"volatile", fact.isVolatile},
        {"device_address", fact.deviceAddress}});
  }
  return llvm::json::Object{{"version", 2}, {"accesses", std::move(accesses)}};
}

namespace {
// Describe the newly emitted wide arithmetic over the FULL physical tile,
// including inactive lanes. The source guard cannot authorize these new
// intermediates. Only actually rewritten plans publish this extra guard.
llvm::json::Value
layoutRuntimeGuard(const BatchPlan &batch, const BatchLayoutPlan &plan,
                   const BatchLayoutResult::Projection &projection) {
  const auto &fact = batch.facts().access(plan.accessID);
  llvm::json::Array shape, checks, loops;
  for (int64_t n : projection.shape)
    shape.push_back(n);
  for (unsigned id : fact.loopIDs)
    loops.push_back(batchLoopJSON(*batch.facts().findLoop(id)));
  for (const auto &check : projection.checks)
    checks.push_back(batchExprJSON(check));
  return llvm::json::Object{
      {"version", 1},
      {"axis", batch.axis()},
      {"factor", batch.factor()},
      {"access_id", plan.accessID},
      {"root", fact.root},
      {"bytes", fact.bytes},
      {"shape", std::move(shape)},
      {"loops", std::move(loops)},
      {"positive", llvm::json::Array{batchExprJSON(plan.elementStride)}},
      {"checks", std::move(checks)},
      {"pointer_checks",
       llvm::json::Array{batchExprJSON(projection.byteBase),
                         batchExprJSON(projection.byteOffset)}}};
}

llvm::json::Value batchProofJSON(const BatchFacts &facts,
                                 llvm::ArrayRef<BatchEffectObligation> effects,
                                 llvm::ArrayRef<unsigned> terminalIDs, int axis,
                                 int64_t factor) {
  auto wire = batchEffectsJSON(facts);
  auto &object = *wire.getAsObject();
  object["version"] = 3;
  object["plan_kind"] = "unified";
  object["semantic_contract_version"] = 4;
  object["memory_policy"] = "disjoint_or_terminal_store";
  object["factor"] = factor;
  object["axis"] = axis;
  llvm::json::Array obligations, terminalReads;
  for (const auto &obligation : effects)
    obligations.push_back(llvm::json::Object{
        {"access_id", static_cast<int64_t>(obligation.accessID)},
        {"rule", batchEffectRuleName(obligation.rule)},
        {"proof", obligation.proof == BatchEffectProof::ByteDomain
                      ? "byte_domain"
                      : "lane_correspondence"}});
  for (unsigned id : terminalIDs)
    terminalReads.push_back(id);
  object["terminal_read_ids"] = std::move(terminalReads);
  object["obligations"] = std::move(obligations);
  return wire;
}
} // namespace

// Refusal diagnostics are encoded on demand by the outer transaction. They
// are never accepted as an execution contract or stored in a planning object.
std::optional<std::string>
encodeBatchPendingGuard(const BatchFacts &facts,
                        llvm::ArrayRef<BatchEffectObligation> effects,
                        llvm::ArrayRef<unsigned> terminalIDs, int axis,
                        int64_t factor, const llvm::json::Object &extensions) {
  if (!BatchPlan::validEffects(facts, effects, terminalIDs))
    return std::nullopt;
  auto wire = batchProofJSON(facts, effects, terminalIDs, axis, factor);
  for (const auto &entry : extensions)
    (*wire.getAsObject())[entry.first.str()] = entry.second;
  return llvm::formatv("{0}", wire).str();
}

BatchResult<std::string> encodeBatchGuard(const BatchAppliedRewrite &applied) {
  using Result = BatchResult<std::string>;
  const auto &plan = applied.plan();
  auto wire = batchProofJSON(plan.facts(), plan.effects(), plan.terminalReads(),
                             plan.axis(), plan.factor());
  auto &object = *wire.getAsObject();
  auto &obligations = *object.getArray("obligations");
  llvm::json::Array layoutChecks;
  for (const auto &layout : applied.layouts()) {
    const auto &planned = plan.layouts()[layout.accessID];
    if (layout.rewritten)
      (*obligations[layout.accessID].getAsObject())["proof"] = "byte_domain";
    if (layout.projection.has_value() !=
        (planned.needsLayoutGuard() && layout.rewritten))
      return Result::error({"invalid finalized layout projection",
                            "encode",
                            {},
                            {},
                            {},
                            layout.accessID});
    if (layout.projection)
      layoutChecks.push_back(
          layoutRuntimeGuard(plan, planned, *layout.projection));
  }
  if (plan.preservesGrid())
    object["loop_schedule"] =
        llvm::json::Object{{"version", 1},
                           {"kind", "sequential_iterations_v1"},
                           {"grid_policy", "preserve"},
                           {"factor", plan.factor()},
                           {"loop", batchLoopJSON(*plan.groupedLoop())}};
  if (!layoutChecks.empty())
    object["layout_checks"] = std::move(layoutChecks);
  for (const auto &entry : applied.matrixExtensions())
    object[entry.first.str()] = entry.second;
  return Result::success(llvm::formatv("{0}", wire).str());
}

llvm::json::Value batchExprJSON(const BatchExprRef &expr) {
  return expr ? exprJSON(*expr) : llvm::json::Value(nullptr);
}
llvm::json::Value batchLoopJSON(const BatchLoopFact &loop) {
  return llvm::json::Object{{"id", loop.id},
                            {"bits", loop.bits},
                            {"lower", batchExprJSON(loop.lower)},
                            {"upper", batchExprJSON(loop.upper)},
                            {"step", batchExprJSON(loop.step)}};
}

namespace {
llvm::json::Value exprJSON(const BatchExpr &self) {
  using A = llvm::json::Array;
  switch (self.kind) {
  case BatchExpr::Constant:
    return A{"const", self.value, self.bits};
  case BatchExpr::Argument:
    return A{"arg", self.value, self.bits};
  case BatchExpr::Program:
    return A{"pid", self.value, self.bits};
  case BatchExpr::ProgramQuotient:
  case BatchExpr::ProgramRemainder:
    return A{self.kind == BatchExpr::ProgramQuotient ? "pid_div" : "pid_rem",
             self.value, self.extent, self.bits};
  case BatchExpr::Grid:
    return A{"grid", self.value, self.bits};
  case BatchExpr::Coordinate:
    return A{"coord", self.value, self.extent, self.bits};
  case BatchExpr::Induction:
    return A{"iv", self.value, self.bits};
  case BatchExpr::True:
    return A{"true"};
  case BatchExpr::False:
    return A{"false"};
  case BatchExpr::Unknown:
    return A{"unknown"};
  case BatchExpr::And:
    return A{"and", batchExprJSON(self.lhs), batchExprJSON(self.rhs)};
  case BatchExpr::SLT:
  case BatchExpr::ULT:
  case BatchExpr::EQ:
    return A{self.kind == BatchExpr::SLT   ? "slt"
             : self.kind == BatchExpr::ULT ? "ult"
                                           : "eq",
             batchExprJSON(self.lhs), batchExprJSON(self.rhs), self.bits};
  case BatchExpr::ExtSI:
  case BatchExpr::ExtUI:
  case BatchExpr::Trunc:
    return A{self.kind == BatchExpr::ExtSI   ? "extsi"
             : self.kind == BatchExpr::ExtUI ? "extui"
                                             : "trunci",
             self.bits, batchExprJSON(self.lhs), self.extent};
  case BatchExpr::MinSI:
  case BatchExpr::MaxSI:
    return A{self.kind == BatchExpr::MinSI ? "minsi" : "maxsi", self.bits,
             batchExprJSON(self.lhs), batchExprJSON(self.rhs)};
  case BatchExpr::Add:
  case BatchExpr::Sub:
  case BatchExpr::Mul:
    return A{self.kind == BatchExpr::Add   ? "addi"
             : self.kind == BatchExpr::Sub ? "subi"
                                           : "muli",
             self.bits, batchExprJSON(self.lhs), batchExprJSON(self.rhs)};
  }
  llvm_unreachable("unhandled batch coordinate expression");
}
} // namespace

} // namespace mlir::triton::cfg
