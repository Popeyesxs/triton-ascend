// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchFactsJSON.h"
#include "TritonToGraph/BlockBatching/BatchRewriteFinalizer.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FormatVariadic.h"

namespace mlir::triton::cfg {
namespace {
llvm::json::Array loopsJSON(const BatchFacts &facts,
                            const BatchFacts::Access &fact) {
  return llvm::json::Array(llvm::map_range(fact.loopIDs, [&](unsigned id) {
    return batchLoopJSON(*facts.findLoop(id));
  }));
}
llvm::json::Value effectsJSON(const BatchFacts &facts,
                              const BatchEffects *effects,
                              ArrayRef<BatchLayoutResult> layouts = {}) {
  auto encode = [&](Value value) {
    return guardJSON(facts.projection(), value);
  };
  llvm::json::Array accesses, obligations;
  using A = llvm::json::Array;
  for (auto [id, slot] : llvm::enumerate(facts.effects())) {
    const auto &fact = facts.access(id);
    accesses.push_back(llvm::json::Object{
        {"root", fact.root},
        {"offset", encode(slot.offset ? slot.offset : fact.byteOffset)},
        {"shape", slot.jointWidth ? A{slot.jointWidth} : A(fact.shape)},
        {"mask", encode(slot.mask ? slot.mask : fact.mask)},
        {"write", fact.write},
        {"bytes", fact.bytes},
        {"pointer_checks", A(llvm::map_range(fact.pointerChecks, encode))},
        {"loops", loopsJSON(facts, fact)},
        {"volatile", fact.isVolatile},
        {"device_address", fact.deviceAddress}});
    if (!effects)
      continue;
    bool uniform = effects->invariantLoads[id];
    bool checkBytes = fact.write || fact.isVolatile || fact.normalizedPointer ||
                      uniform || (!layouts.empty() && layouts[id].projection);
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
  return wire;
}

// Describe the newly emitted wide arithmetic over the FULL physical tile,
// including inactive lanes. The source guard cannot authorize these new
// intermediates. Only actually rewritten plans publish this extra guard.
llvm::json::Value
layoutRuntimeGuard(const BatchPlan &batch, const BatchLayoutPlan &plan,
                   const BatchLayoutResult::Projection &projection) {
  auto encode = [&](Value value) {
    return guardJSON(batch.facts().projection(), value);
  };
  const auto &fact = batch.facts().access(plan.accessID);
  return llvm::json::Object{
      {"version", 1},
      {"axis", batch.axis()},
      {"factor", batch.factor()},
      {"access_id", plan.accessID},
      {"root", fact.root},
      {"bytes", fact.bytes},
      {"shape", llvm::json::Array(projection.shape)},
      {"loops", loopsJSON(batch.facts(), fact)},
      {"positive", llvm::json::Array{encode(plan.elementStride)}},
      {"checks", llvm::json::Array(llvm::map_range(projection.checks, encode))},
      {"pointer_checks", llvm::json::Array{encode(projection.byteBase),
                                           encode(projection.byteOffset)}}};
}

llvm::json::Value batchProofJSON(const BatchFacts &facts,
                                 const BatchEffects &effects, int axis,
                                 int64_t factor,
                                 const llvm::json::Object &extensions,
                                 ArrayRef<BatchLayoutResult> layouts = {}) {
  auto wire = effectsJSON(facts, &effects, layouts);
  auto &object = *wire.getAsObject();
  object["plan_kind"] = "unified";
  object["semantic_contract_version"] = 4;
  object["memory_policy"] = "disjoint_or_terminal_store";
  object["factor"] = factor;
  object["axis"] = axis;
  for (const auto &entry : extensions)
    object[entry.first.str()] = entry.second;
  return wire;
}
} // namespace

llvm::json::Value batchEffectsJSON(const BatchFacts &facts) {
  return effectsJSON(facts, nullptr);
}

// Refusal diagnostics are encoded on demand by the outer transaction. They
// are never accepted as an execution contract or stored in a planning object.
std::optional<std::string>
encodeBatchPendingGuard(const BatchFacts &facts, const BatchEffects &effects,
                        int axis, int64_t factor,
                        const llvm::json::Object &extensions) {
  if (!effects.validFor(facts))
    return std::nullopt;
  auto wire = batchProofJSON(facts, effects, axis, factor, extensions);
  return llvm::formatv("{0}", wire).str();
}

std::string
BatchRewriteFinalizer::encodeGuard(const BatchPlan &plan,
                                   ArrayRef<BatchLayoutResult> layouts,
                                   const llvm::json::Object &extensions) {
  auto wire = batchProofJSON(plan.facts(), plan.effects(), plan.axis(),
                             plan.factor(), extensions, layouts);
  auto &object = *wire.getAsObject();
  llvm::json::Array layoutChecks;
  for (const auto &layout : layouts) {
    const auto &planned = plan.layouts()[layout.accessID];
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
  return llvm::formatv("{0}", wire).str();
}

llvm::json::Value guardJSON(const BatchProjection &ir, Value v) {
  if (!v)
    return nullptr;
  v = sourceOperand(v);
  auto encode = [&](Value x) { return guardJSON(ir, x); };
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
llvm::json::Value batchLoopJSON(const BatchLoopFact &loop) {
  return llvm::json::Object{{"id", loop.id},
                            {"bits", loop.bits},
                            {"lower", guardJSON(*loop.projection, loop.lower)},
                            {"upper", guardJSON(*loop.projection, loop.upper)},
                            {"step", guardJSON(*loop.projection, loop.step)}};
}

} // namespace mlir::triton::cfg
