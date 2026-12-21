// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchFactsJSON.h"
#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "llvm/Support/JSON.h"

namespace mlir::triton::cfg {
namespace {
using llvm::json::Object;
using Stream = llvm::json::OStream;

template <typename Range>
void numbers(Stream &s, StringRef key, const Range &values) {
  s.attributeArray(key, [&] {
    for (auto n : values)
      s.value(n);
  });
}

// Charge expanded uses, not distinct SSA definitions. A failed write still
// balances the stream, but cannot authorize publishing either report.
struct Proof {
  const BatchProjection *ir;
  unsigned remaining = 1 << 20;
  void emit(Stream &s, Value v, unsigned depth = 0) {
    if (!ir || !v)
      return s.value(nullptr);
    if (depth >= 768 || !remaining) {
      remaining = 0;
      return s.value(nullptr);
    }
    --remaining;
    v = sourceOperand(v);
    auto bits = scalarBits(v);
    s.array([&] {
      auto *op = ir->definition(v);
      if (!op) {
        static constexpr StringLiteral names[] = {"pid",  "pid_div", "pid_rem",
                                                  "grid", "coord",   "iv",
                                                  "arg",  "unknown"};
        auto [kind, id, extent] = ir->binding(v);
        s.value(names[kind]);
        if (kind == BatchInput::Unknown)
          return;
        s.value(id);
        if (kind == BatchInput::Coordinate || kind == BatchInput::Quotient ||
            kind == BatchInput::Remainder)
          s.value(extent);
        return s.value(bits);
      }
      if (auto n = literal(v)) {
        if (bits == 1)
          return s.value(*n ? "true" : "false");
        s.value("const");
        s.value(*n);
        return s.value(bits);
      }
      auto cmp = dyn_cast<arith::CmpIOp>(op);
      if (cmp)
        s.value(stringifyCmpIPredicate(cmp.getPredicate()));
      else if (isa<arith::AndIOp>(op))
        s.value("and");
      else {
        s.value(op->getName().stripDialect());
        s.value(bits);
      }
      for (Value operand : op->getOperands())
        emit(s, operand, depth + 1);
      if (cmp || op->getNumOperands() == 1)
        s.value(scalarBits(op->getOperand(0)));
    });
  }
  void field(Stream &s, StringRef key, Value value) {
    s.attributeBegin(key);
    emit(s, value);
    s.attributeEnd();
  }
  void checks(Stream &s, StringRef key, ArrayRef<Value> values) {
    s.attributeArray(key, [&] {
      for (Value v : values)
        emit(s, v);
    });
  }
  void loop(Stream &s, const BatchLoopFact &l) {
    s.object([&] {
      s.attribute("bits", l.bits);
      s.attribute("id", l.id);
      field(s, "lower", l.lower);
      field(s, "step", l.step);
      field(s, "upper", l.upper);
    });
  }
};

void layoutRow(Stream &s, const BatchAccessLayout &slot,
               const BatchLayoutResult &outcome, StringRef stride) {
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
  s.objectBegin();
  s.attribute("access_id", slot.accessID);
  s.attribute("action", actions[action]);
  s.attribute("bridge", !rewritten ? "not_applied"
                        : action == BatchLayoutPlan::PointwiseRegion
                            ? "direct_pointwise"
                            : "ordered_view");
  s.attribute("control_flow_independent", slot.controlFlowIndependent);
  numbers(s, "effective_shape", effectiveShape);
  s.attributeBegin("element_stride");
  s.rawValue(stride);
  s.attributeEnd();
  s.attribute("expected_memory_form",
              rewritten ? "strided_block_candidate" : "semantic");
  numbers(s, "local_axes", plan.localAxes);
  s.attribute("mask_class", masks[plan.maskClass]);
  s.attribute("origin", plan.origin);
  numbers(s, "original_shape", plan.shape);
  s.attribute("proof_scope", rewritten ? "original_and_layout_runtime_guard"
                                       : "existing_guard_no_wrap");
  s.attribute("reason", refused ? outcome.refusal : plan.reason);
  s.attribute("requires_layout_guard",
              plan.action != BatchLayoutPlan::Keep && plan.linearMemoryView);
  s.attribute("rewritten", rewritten);
  s.attribute("selected_grid_axis", plan.gridAxis);
  s.attribute("source_location", slot.location);
  s.attribute("symbolic_bridge",
              bridges[static_cast<unsigned>(plan.symbolicBridge)]);
  s.attribute("symbolic_layout", plan.symbolic);
  s.attribute("symbolic_stride",
              plan.stride && !plan.stride->parameters.empty());
  s.attribute("tile_extent", plan.tileExtent);
  s.objectEnd();
}

void writeReports(BatchRewriteReport &report, const BatchFacts &facts,
                  const BatchEffects *effects, int axis, int64_t factor,
                  const Object &extensions, const BatchPlan *candidate,
                  std::optional<ArrayRef<BatchLayoutResult>> verified) {
  Proof proof{&facts.projection()};
  std::string guard, layout, checks;
  llvm::raw_string_ostream guardOS(guard), layoutOS(layout), checkOS(checks);
  Stream g(guardOS), l(layoutOS), c(checkOS);
  bool hasLayout = candidate && !candidate->layouts().empty();
  bool hasChecks = false;
  const BatchLayoutResult pending;
  l.objectBegin();
  l.attributeBegin("accesses");
  l.arrayBegin();
  c.arrayBegin();
  g.objectBegin();
  g.attributeArray("accesses", [&] {
    for (unsigned id = 0; id < facts.accesses().size(); ++id) {
      const auto &fact = facts.access(id);
      const auto &joint = fact.joint;
      const auto &outcome = verified && hasLayout ? (*verified)[id] : pending;
      std::string loops;
      llvm::raw_string_ostream loopOS(loops);
      Stream loopStream(loopOS);
      loopStream.array([&] {
        for (unsigned i : fact.loopIDs)
          proof.loop(loopStream, *facts.findLoop(i));
      });
      auto writeLoops = [&](Stream &s) {
        s.attributeBegin("loops");
        s.rawValue(loops);
        s.attributeEnd();
      };
      g.objectBegin();
      g.attribute("bytes", fact.bytes);
      g.attribute("device_address", fact.deviceAddress);
      writeLoops(g);
      proof.field(g, "mask", joint.mask ? joint.mask : fact.mask);
      proof.field(g, "offset", joint.offset ? joint.offset : fact.byteOffset);
      proof.checks(g, "pointer_checks", fact.pointerChecks);
      g.attribute("root", fact.root);
      numbers(g, "shape",
              joint.width ? ArrayRef<int64_t>(joint.width)
                          : ArrayRef<int64_t>(fact.shape));
      g.attribute("volatile", fact.isVolatile);
      g.attribute("write", fact.write);
      g.objectEnd();
      if (hasLayout) {
        const auto &slot = candidate->layouts()[id];
        std::string stride;
        llvm::raw_string_ostream strideOS(stride);
        Stream strideStream(strideOS);
        proof.emit(strideStream, slot.elementStride);
        layoutRow(l, slot, outcome, stride);
        if (const auto &view = outcome.projection) {
          hasChecks = true;
          c.objectBegin();
          c.attribute("access_id", id);
          c.attribute("axis", candidate->axis());
          c.attribute("bytes", fact.bytes);
          proof.checks(c, "checks", view->checks);
          c.attribute("factor", candidate->factor());
          writeLoops(c);
          proof.checks(c, "pointer_checks", {view->byteBase, view->byteOffset});
          c.attributeArray("positive", [&] { c.rawValue(stride); });
          c.attribute("root", fact.root);
          numbers(c, "shape", slot.geometry->targetShape);
          c.attribute("version", 1);
          c.objectEnd();
        }
      }
    }
  });
  l.arrayEnd();
  l.attributeEnd();
  l.attribute("planner_version", kBatchLayoutPlannerVersion);
  l.objectEnd();
  c.arrayEnd();
  if (effects) {
    g.attribute("axis", axis);
    SmallVector<StringRef> keys;
    for (const auto &entry : extensions)
      keys.push_back(entry.first);
    llvm::sort(keys);
    for (StringRef k : keys)
      g.attribute(k, *extensions.get(k));
    g.attribute("factor", factor);
    if (hasChecks) {
      g.attributeBegin("layout_checks");
      g.rawValue(checks);
      g.attributeEnd();
    }
    if (verified && candidate->preservesGrid())
      g.attributeObject("loop_schedule", [&] {
        g.attribute("factor", factor);
        g.attribute("grid_policy", "preserve");
        g.attribute("kind", "sequential_iterations_v1");
        g.attributeBegin("loop");
        proof.loop(g, *candidate->groupedLoop());
        g.attributeEnd();
        g.attribute("version", 1);
      });
    g.attribute("memory_policy", "disjoint_or_terminal_store");
    g.attributeArray("obligations", [&] {
      for (auto [id, fact] : llvm::enumerate(facts.accesses())) {
        const auto &outcome = verified && hasLayout ? (*verified)[id] : pending;
        bool uniform = effects->invariantLoads[id];
        bool checkBytes = fact.write || fact.isVolatile ||
                          fact.normalizedPointer || uniform ||
                          outcome.projection;
        auto rule = fact.deviceAddress ? "ReplicateEffect"
                    : fact.isVolatile  ? "PreserveVolatile"
                    : uniform          ? "ShareInvariantLoad"
                    : fact.write       ? "SupportedEffect"
                                       : "ReplicateEffect";
        g.objectBegin();
        g.attribute("access_id", id);
        g.attribute("proof",
                    checkBytes ? "byte_domain" : "lane_correspondence");
        g.attribute("rule", rule);
        g.objectEnd();
      }
    });
    g.attribute("plan_kind", "unified");
    g.attribute("semantic_contract_version", 4);
    numbers(g, "terminal_read_ids", effects->terminalReads);
  }
  g.attribute("version", effects ? 3 : 2);
  g.objectEnd();
  if (proof.remaining) {
    report.guardJSON = std::move(guard);
    if (verified || hasLayout)
      report.layoutJSON = std::move(layout);
  }
}
} // namespace

std::string batchEffectsText(const BatchFacts &facts) {
  BatchRewriteReport report;
  writeReports(report, facts, nullptr, 0, 0, {}, nullptr, {});
  return report.guardJSON.empty() ? "null" : std::move(report.guardJSON);
}

void BatchGuardWriter::encodeGuard(
    BatchRewriteReport &report, const BatchFacts &facts,
    const BatchEffects &effects, int axis, int64_t factor,
    const Object &extensions, const BatchPlan *plan,
    std::optional<ArrayRef<BatchLayoutResult>> verified) {
  writeReports(report, facts, &effects, axis, factor, extensions, plan,
               verified);
}

std::string batchLoopText(const BatchLoopFact &loop) {
  Proof proof{loop.owner()};
  std::string result;
  llvm::raw_string_ostream os(result);
  Stream stream(os);
  proof.loop(stream, loop);
  return proof.remaining ? std::move(result) : "null";
}
} // namespace mlir::triton::cfg
