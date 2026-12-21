// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchFactsJSON.h"
#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FormatVariadic.h"

namespace mlir::triton::cfg {
namespace {
using llvm::json::Array;
using llvm::json::Object;
// The v3 wire expands SSA uses. Bound both expansion and nesting before
// committing the sandbox: Python decoding and signing need stack headroom.
struct WireBudget {
  unsigned remaining = 1 << 20;
  llvm::json::Value encode(const BatchProjection &ir, Value v,
                           unsigned depth = 0) {
    if (!v)
      return nullptr;
    if (depth >= 768 || !remaining) {
      remaining = 0;
      return nullptr;
    }
    --remaining;
    v = sourceOperand(v);
    auto encode = [&](Value x) { return this->encode(ir, x, depth + 1); };
    unsigned bits = scalarBits(v);
    auto *op = ir.definition(v);
    if (!op) {
      static constexpr StringLiteral names[] = {
          "pid", "pid_div", "pid_rem", "grid", "coord", "iv", "arg", "unknown"};
      auto [kind, id, extent] = ir.binding(v);
      StringRef name = names[kind];
      if (kind == BatchInput::Unknown)
        return Array{name};
      if (kind == BatchInput::Coordinate || kind == BatchInput::Quotient ||
          kind == BatchInput::Remainder)
        return Array{name, id, extent, bits};
      return Array{name, id, bits};
    }
    if (auto n = literal(v))
      return bits == 1 ? Array{*n ? "true" : "false"}
                       : Array{"const", *n, bits};
    StringRef name = op->getName().stripDialect();
    Value x = op->getOperand(0);
    if (op->getNumOperands() == 1)
      return Array{name, bits, encode(x), scalarBits(x)};
    Value y = op->getOperand(1);
    if (auto cmp = dyn_cast<arith::CmpIOp>(op))
      return Array{stringifyCmpIPredicate(cmp.getPredicate()), encode(x),
                   encode(y), scalarBits(x)};
    if (isa<arith::AndIOp>(op))
      return Array{"and", encode(x), encode(y)};
    return Array{name, bits, encode(x), encode(y)};
  }

  llvm::json::Value loopJSON(const BatchLoopFact &loop) {
    auto *ir = loop.owner();
    auto encode = [&](Value v) { return ir ? this->encode(*ir, v) : nullptr; };
    return Object{{"id", loop.id},
                  {"bits", loop.bits},
                  {"lower", encode(loop.lower)},
                  {"upper", encode(loop.upper)},
                  {"step", encode(loop.step)}};
  }
};

Object layoutRow(const BatchAccessLayout &slot,
                 const BatchLayoutResult &outcome, llvm::json::Value stride) {
  static constexpr StringLiteral masks[] = {
      "unknown", "shared", "independent_axes", "linear_prefix"};
  const auto &plan = *slot.geometry;
  bool rewritten = outcome.projection.has_value();
  bool refused = !outcome.refusal.empty();
  auto action = refused ? BatchLayoutPlan::Keep : plan.action;
  static constexpr StringLiteral actions[] = {"Keep", "MemoryView",
                                              "PointwiseRegion"};
  static constexpr StringLiteral bridges[] = {"not_required", "proven",
                                              "unsupported", "unknown"};
  auto effectiveShape = llvm::make_filter_range(
      plan.shape, [](int64_t extent) { return extent != 1; });
  return Object{
      {"access_id", slot.accessID},
      {"action", actions[action]},
      {"selected_grid_axis", plan.gridAxis},
      {"local_axes", Array(plan.localAxes)},
      {"original_shape", Array(plan.shape)},
      {"effective_shape", Array(effectiveShape)},
      {"control_flow_independent", slot.controlFlowIndependent},
      {"tile_extent", plan.tileExtent},
      {"origin", plan.origin},
      {"reason", refused ? outcome.refusal : plan.reason},
      {"mask_class", masks[plan.maskClass]},
      {"source_location", slot.location},
      {"rewritten", rewritten},
      {"bridge", !rewritten ? "not_applied"
                 : action == BatchLayoutPlan::PointwiseRegion
                     ? "direct_pointwise"
                     : "ordered_view"},
      {"expected_memory_form",
       rewritten ? "strided_block_candidate" : "semantic"},
      {"symbolic_bridge", bridges[static_cast<unsigned>(plan.symbolicBridge)]},
      {"symbolic_layout", plan.symbolic},
      {"symbolic_stride", plan.stride && !plan.stride->parameters.empty()},
      {"requires_layout_guard",
       plan.action != BatchLayoutPlan::Keep && plan.linearMemoryView},
      {"element_stride", std::move(stride)},
      // A materialized view also needs absolute pointer bounds.
      {"proof_scope", rewritten ? "original_and_layout_runtime_guard"
                                : "existing_guard_no_wrap"}};
}

Object effectsJSON(WireBudget &budget, const BatchFacts &facts,
                   const BatchEffects *effects, const BatchPlan *candidate,
                   ArrayRef<BatchLayoutResult> layouts, Array &rows) {
  assert(layouts.empty() ||
         (candidate && effects && layouts.size() == facts.accesses().size()));
  auto encode = [&](Value value) {
    return budget.encode(facts.projection(), value);
  };
  // The generic Array range constructor copies nested JSON values.
  auto encodeAll = [&](ArrayRef<Value> values) {
    Array result;
    result.reserve(values.size());
    for (Value v : values)
      result.push_back(encode(v));
    return result;
  };
  Array accesses, obligations, layoutChecks;
  accesses.reserve(facts.accesses().size());
  if (effects)
    obligations.reserve(facts.accesses().size());
  if (candidate)
    rows.reserve(facts.accesses().size());
  const BatchLayoutResult pending;
  for (auto [id, fact] : llvm::enumerate(facts.accesses())) {
    Array loops;
    for (unsigned id : fact.loopIDs)
      loops.push_back(budget.loopJSON(*facts.findLoop(id)));
    const auto &outcome = layouts.empty() ? pending : layouts[id];
    bool rewritten = outcome.projection.has_value();
    if (candidate && !candidate->layouts().empty()) {
      const auto &slot = candidate->layouts()[id];
      const auto &plan = *slot.geometry;
      // One encoding feeds both the diagnostic and the verified obligation.
      auto stride = encode(slot.elementStride);
      if (rewritten) {
        // Every wide intermediate executes on the full physical tile, even
        // for inactive lanes. Only a verified rewrite may publish this guard.
        const auto &view = *outcome.projection;
        layoutChecks.push_back(Object{
            {"version", 1},
            {"axis", candidate->axis()},
            {"factor", candidate->factor()},
            {"access_id", id},
            {"root", fact.root},
            {"bytes", fact.bytes},
            {"shape", Array(plan.targetShape)},
            {"loops", Array(loops)},
            {"positive", Array{stride}},
            {"checks", encodeAll(view.checks)},
            {"pointer_checks", encodeAll({view.byteBase, view.byteOffset})}});
      }
      rows.push_back(layoutRow(slot, outcome, std::move(stride)));
    }
    const auto &joint = fact.joint;
    accesses.push_back(Object{
        {"root", fact.root},
        {"offset", encode(joint.offset ? joint.offset : fact.byteOffset)},
        {"shape", joint.width ? Array{joint.width} : Array(fact.shape)},
        {"mask", encode(joint.mask ? joint.mask : fact.mask)},
        {"write", fact.write},
        {"bytes", fact.bytes},
        {"pointer_checks", encodeAll(fact.pointerChecks)},
        {"loops", std::move(loops)},
        {"volatile", fact.isVolatile},
        {"device_address", fact.deviceAddress}});
    if (!effects)
      continue;
    bool uniform = effects->invariantLoads[id];
    bool checkBytes = fact.write || fact.isVolatile || fact.normalizedPointer ||
                      uniform || rewritten;
    // Keep diagnostic rule selection independent of a realized view, which
    // strengthens only the byte proof.
    auto rule = fact.deviceAddress ? "ReplicateEffect"
                : fact.isVolatile  ? "PreserveVolatile"
                : uniform          ? "ShareInvariantLoad"
                : fact.write       ? "SupportedEffect"
                                   : "ReplicateEffect";
    obligations.push_back(
        Object{{"access_id", id},
               {"rule", rule},
               {"proof", checkBytes ? "byte_domain" : "lane_correspondence"}});
  }
  Object wire{{"version", effects ? 3 : 2}, {"accesses", std::move(accesses)}};
  if (effects) {
    wire["terminal_read_ids"] = Array(effects->terminalReads);
    wire["obligations"] = std::move(obligations);
  }
  if (!layoutChecks.empty())
    wire["layout_checks"] = std::move(layoutChecks);
  return wire;
}

} // namespace

llvm::json::Value batchEffectsJSON(const BatchFacts &facts) {
  WireBudget budget;
  Array rows;
  auto result = effectsJSON(budget, facts, nullptr, nullptr, {}, rows);
  return budget.remaining ? llvm::json::Value(std::move(result)) : nullptr;
}

void BatchGuardWriter::encodeGuard(
    BatchRewriteReport &report, const BatchFacts &facts,
    const BatchEffects &effects, int axis, int64_t factor,
    const Object &extensions, const BatchPlan *plan,
    std::optional<ArrayRef<BatchLayoutResult>> verified) {
  WireBudget budget;
  Array rows;
  auto object =
      effectsJSON(budget, facts, &effects, plan,
                  verified.value_or(ArrayRef<BatchLayoutResult>()), rows);
  if (verified && plan->preservesGrid())
    object["loop_schedule"] =
        Object{{"version", 1},
               {"kind", "sequential_iterations_v1"},
               {"grid_policy", "preserve"},
               {"factor", factor},
               {"loop", budget.loopJSON(*plan->groupedLoop())}};
  if (!budget.remaining)
    return;
  if (verified || !rows.empty()) {
    Object layout{{"planner_version", kBatchLayoutPlannerVersion},
                  {"accesses", std::move(rows)}};
    report.layoutJSON =
        llvm::formatv("{0}", llvm::json::Value(std::move(layout))).str();
  }
  object["plan_kind"] = "unified";
  object["semantic_contract_version"] = 4;
  object["memory_policy"] = "disjoint_or_terminal_store";
  object["factor"] = factor;
  object["axis"] = axis;
  for (const auto &entry : extensions)
    object[entry.first.str()] = entry.second;
  report.guardJSON =
      llvm::formatv("{0}", llvm::json::Value(std::move(object))).str();
}

llvm::json::Value batchLoopJSON(const BatchLoopFact &loop) {
  WireBudget budget;
  auto result = budget.loopJSON(loop);
  return budget.remaining ? std::move(result) : nullptr;
}

} // namespace mlir::triton::cfg
