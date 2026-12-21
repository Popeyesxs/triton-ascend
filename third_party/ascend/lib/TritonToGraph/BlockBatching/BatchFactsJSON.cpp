// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchFactsJSON.h"
#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FormatVariadic.h"

namespace mlir::triton::cfg {
namespace {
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
    using A = llvm::json::Array;
    auto *op = v.getDefiningOp();
    if (!op) {
      static constexpr StringLiteral names[] = {
          "pid", "pid_div", "pid_rem", "grid", "coord", "iv", "arg", "unknown"};
      auto [kind, id, extent] = ir.binding(v);
      StringRef name = names[kind];
      if (kind == BatchInput::Unknown)
        return A{name};
      if (kind == BatchInput::Coordinate || kind == BatchInput::Quotient ||
          kind == BatchInput::Remainder)
        return A{name, id, extent, bits};
      return A{name, id, bits};
    }
    if (auto n = literal(v))
      return bits == 1 ? A{*n ? "true" : "false"} : A{"const", *n, bits};
    StringRef name = op->getName().stripDialect();
    Value x = op->getOperand(0);
    if (op->getNumOperands() == 1)
      return A{name, bits, encode(x), scalarBits(x)};
    Value y = op->getOperand(1);
    if (auto cmp = dyn_cast<arith::CmpIOp>(op))
      return A{stringifyCmpIPredicate(cmp.getPredicate()), encode(x), encode(y),
               scalarBits(x)};
    if (isa<arith::AndIOp>(op))
      return A{"and", encode(x), encode(y)};
    return A{name, bits, encode(x), encode(y)};
  }

  llvm::json::Value loopJSON(const BatchLoopFact &loop) {
    auto *ir = loop.owner();
    auto encode = [&](Value v) { return ir ? this->encode(*ir, v) : nullptr; };
    return llvm::json::Object{{"id", loop.id},
                              {"bits", loop.bits},
                              {"lower", encode(loop.lower)},
                              {"upper", encode(loop.upper)},
                              {"step", encode(loop.step)}};
  }
};

llvm::json::Object layoutRow(const BatchAccessLayout &slot,
                             const BatchLayoutResult &outcome,
                             llvm::json::Value stride) {
  static constexpr StringLiteral masks[] = {
      "unknown", "shared", "independent_axes", "linear_prefix"};
  const auto &plan = *slot.geometry;
  using Array = llvm::json::Array;
  bool rewritten = outcome.projection.has_value();
  bool refused = !outcome.refusal.empty();
  auto action = refused ? BatchLayoutPlan::Keep : plan.action;
  static constexpr StringLiteral actions[] = {"Keep", "MemoryView",
                                              "PointwiseRegion"};
  static constexpr StringLiteral bridges[] = {"not_required", "proven",
                                              "unsupported", "unknown"};
  auto effectiveShape = llvm::make_filter_range(
      plan.shape, [](int64_t extent) { return extent != 1; });
  return llvm::json::Object{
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
      {"symbolic_stride", plan.projection->uses(plan.elementStride).parameter},
      {"requires_layout_guard",
       plan.action != BatchLayoutPlan::Keep && plan.linearMemoryView},
      {"element_stride", std::move(stride)},
      // A materialized view also needs absolute pointer bounds.
      {"proof_scope", rewritten ? "original_and_layout_runtime_guard"
                                : "existing_guard_no_wrap"}};
}

std::string encodeLayouts(llvm::json::Array rows) {
  llvm::json::Object layout{{"planner_version", kBatchLayoutPlannerVersion},
                            {"accesses", std::move(rows)}};
  return llvm::formatv("{0}", llvm::json::Value(std::move(layout))).str();
}

struct ProofJSON {
  llvm::json::Object wire;
  llvm::json::Array rows;
};
ProofJSON effectsJSON(WireBudget &budget, const BatchFacts &facts,
                      const BatchEffects *effects,
                      const BatchPlan *candidate = nullptr,
                      ArrayRef<BatchLayoutResult> layouts = {}) {
  assert(layouts.empty() ||
         (candidate && effects && layouts.size() == facts.accesses().size()));
  auto encode = [&](Value value) {
    return budget.encode(facts.projection(), value);
  };
  // The generic Array range constructor copies nested JSON values.
  auto encodeAll = [&](ArrayRef<Value> values) {
    llvm::json::Array result;
    result.reserve(values.size());
    for (Value v : values)
      result.push_back(encode(v));
    return result;
  };
  llvm::json::Array accesses, obligations, layoutChecks, rows;
  accesses.reserve(facts.accesses().size());
  if (effects)
    obligations.reserve(facts.accesses().size());
  if (candidate)
    rows.reserve(facts.accesses().size());
  using A = llvm::json::Array;
  const BatchLayoutResult pending;
  for (auto [id, fact] : llvm::enumerate(facts.accesses())) {
    A loops;
    for (unsigned id : fact.loopIDs)
      loops.push_back(budget.loopJSON(*facts.findLoop(id)));
    const auto &outcome = layouts.empty() ? pending : layouts[id];
    bool rewritten = outcome.projection.has_value();
    if (candidate && !candidate->layouts().empty()) {
      const auto &slot = candidate->layouts()[id];
      const auto &plan = *slot.geometry;
      // One encoding feeds both the diagnostic and the verified obligation.
      auto stride = encode(plan.elementStride);
      if (rewritten) {
        // Every wide intermediate executes on the full physical tile, even
        // for inactive lanes. Only a verified rewrite may publish this guard.
        const auto &view = *outcome.projection;
        layoutChecks.push_back(
            llvm::json::Object{{"version", 1},
                               {"axis", candidate->axis()},
                               {"factor", candidate->factor()},
                               {"access_id", static_cast<int64_t>(id)},
                               {"root", fact.root},
                               {"bytes", fact.bytes},
                               {"shape", A(plan.targetShape)},
                               {"loops", A(loops)},
                               {"positive", A{stride}},
                               {"checks", encodeAll(view.checks)},
                               {"pointer_checks", A{encode(view.byteBase),
                                                    encode(view.byteOffset)}}});
      }
      rows.push_back(layoutRow(slot, outcome, std::move(stride)));
    }
    const auto &joint = fact.joint;
    accesses.push_back(llvm::json::Object{
        {"root", fact.root},
        {"offset", encode(joint.offset ? joint.offset : fact.byteOffset)},
        {"shape", joint.width ? A{joint.width} : A(fact.shape)},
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
    obligations.push_back(llvm::json::Object{
        {"access_id", static_cast<int64_t>(id)},
        {"rule", rule},
        {"proof", checkBytes ? "byte_domain" : "lane_correspondence"}});
  }
  llvm::json::Object wire{{"version", effects ? 3 : 2},
                          {"accesses", std::move(accesses)}};
  if (effects) {
    wire["terminal_read_ids"] = A(effects->terminalReads);
    wire["obligations"] = std::move(obligations);
  }
  if (!layoutChecks.empty())
    wire["layout_checks"] = std::move(layoutChecks);
  return {std::move(wire), std::move(rows)};
}

std::string encodeProof(llvm::json::Object object, int axis, int64_t factor,
                        const llvm::json::Object &extensions) {
  object["plan_kind"] = "unified";
  object["semantic_contract_version"] = 4;
  object["memory_policy"] = "disjoint_or_terminal_store";
  object["factor"] = factor;
  object["axis"] = axis;
  for (const auto &entry : extensions)
    object[entry.first.str()] = entry.second;
  return llvm::formatv("{0}", llvm::json::Value(std::move(object))).str();
}
} // namespace

llvm::json::Value batchEffectsJSON(const BatchFacts &facts) {
  WireBudget budget;
  auto result = effectsJSON(budget, facts, nullptr);
  return budget.remaining ? llvm::json::Value(std::move(result.wire)) : nullptr;
}

// Refusal diagnostics are encoded on demand by the outer transaction. They
// are never accepted as an execution contract or stored in a planning object.
std::optional<std::string>
encodeBatchPendingGuard(const BatchFacts &facts, const BatchEffects &effects,
                        int axis, int64_t factor,
                        const llvm::json::Object &extensions) {
  if (!effects.validFor(facts))
    return std::nullopt;
  WireBudget budget;
  auto result = effectsJSON(budget, facts, &effects);
  if (!budget.remaining)
    return std::string{};
  return encodeProof(std::move(result.wire), axis, factor, extensions);
}

void BatchGuardWriter::encodeGuard(
    BatchRewriteReport &report, const BatchPlan &plan,
    std::optional<ArrayRef<BatchLayoutResult>> verified,
    const llvm::json::Object &extensions) {
  WireBudget budget;
  auto [object, rows] =
      effectsJSON(budget, plan.facts(), &plan.effects(), &plan,
                  verified.value_or(ArrayRef<BatchLayoutResult>()));
  if (verified && plan.preservesGrid())
    object["loop_schedule"] =
        llvm::json::Object{{"version", 1},
                           {"kind", "sequential_iterations_v1"},
                           {"grid_policy", "preserve"},
                           {"factor", plan.factor()},
                           {"loop", budget.loopJSON(*plan.groupedLoop())}};
  if (!budget.remaining)
    return;
  if (verified || !rows.empty())
    report.layoutJSON = encodeLayouts(std::move(rows));
  report.guardJSON =
      encodeProof(std::move(object), plan.axis(), plan.factor(), extensions);
}

llvm::json::Value batchLoopJSON(const BatchLoopFact &loop) {
  WireBudget budget;
  auto result = budget.loopJSON(loop);
  return budget.remaining ? std::move(result) : nullptr;
}

} // namespace mlir::triton::cfg
