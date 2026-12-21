// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchFactsJSON.h"
#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "llvm/Support/JSON.h"

namespace mlir::triton::cfg {
namespace {
using Stream = llvm::json::OStream;

template <typename Range>
void numbers(Stream &s, StringRef key, const Range &values) {
  s.attributeArray(key, [&] {
    for (auto n : values)
      s.value(n);
  });
}

// Only reuse complete values produced by this writer. User-provided strings
// always go through OStream, never rawValue.
struct Fragment {
  SmallString<128> text;
  llvm::raw_svector_ostream os{text};
  Stream out{os};
  void write(Stream &s, StringRef name) const {
    s.attributeBegin(name);
    s.rawValue(text.str());
    s.attributeEnd();
  }
};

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
               const BatchLayoutResult &outcome, const Fragment &stride) {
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
  stride.write(s, "element_stride");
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

void writeMatrix(Stream &s, const BatchMatrixContract &matrix,
                 BatchRewriteReport &report) {
  if (!matrix.control.empty())
    s.attributeObject("cv_control_flow_contract", [&] {
      s.attribute("dot_rank", matrix.mask ? 3 : 2);
      s.attribute("for_count", report.operations["scf.for"]);
      s.attribute("if_count", report.operations["scf.if"]);
      s.attribute("lane_semantics", matrix.control);
      s.attribute("uniform_bounds", true);
      s.attribute("version", 1);
    });
  if (matrix.integer)
    s.attributeObject("cv_integer_contract", [&] {
      s.attribute("accumulator_bits", 32);
      s.attribute("dot_rank", 2);
      s.attribute("input_bits", 8);
      s.attribute("lane_semantics", "original_program_clone");
      s.attribute("version", 1);
    });
  if (!matrix.rejection.empty())
    s.attribute("cv_loop_fusion_rejection", matrix.rejection);
  if (const auto &mask = matrix.mask)
    s.attributeObject("cv_mask_contract", [&] {
      s.attributeArray("inputs", [&] {
        for (auto [index, input] : llvm::enumerate(mask->inputs)) {
          s.objectBegin();
          s.attribute("access", input.access);
          numbers(s, "axes", input.axes);
          s.attribute("operand", index);
          s.objectEnd();
        }
      });
      numbers(s, "outputs", mask->outputs);
      s.attribute("version", 1);
    });
}

void writeReports(BatchRewriteReport &report, const BatchFacts &facts,
                  const BatchEffects *effects, int axis, int64_t factor,
                  const BatchMatrixContract &matrix, const BatchPlan *candidate,
                  std::optional<ArrayRef<BatchLayoutResult>> verified) {
  Proof proof{&facts.projection()};
  std::string guard, layout;
  llvm::raw_string_ostream guardOS(guard), layoutOS(layout);
  Stream g(guardOS), l(layoutOS);
  Fragment checks;
  Stream &c = checks.out;
  bool hasLayout = candidate && !candidate->layouts().empty();
  const BatchLayoutResult pending;
  auto outcome = [&](unsigned id) -> const BatchLayoutResult & {
    return verified && hasLayout ? (*verified)[id] : pending;
  };
  l.objectBegin();
  l.attributeBegin("accesses");
  l.arrayBegin();
  c.arrayBegin();
  g.objectBegin();
  g.attributeArray("accesses", [&] {
    for (unsigned id = 0; id < facts.accesses().size(); ++id) {
      const auto &fact = facts.access(id);
      const auto &joint = fact.joint;
      Fragment loops;
      loops.out.array([&] {
        for (unsigned i : fact.loopIDs)
          proof.loop(loops.out, *facts.findLoop(i));
      });
      g.objectBegin();
      g.attribute("bytes", fact.bytes);
      g.attribute("device_address", fact.deviceAddress);
      loops.write(g, "loops");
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
      if (!hasLayout)
        continue;

      const auto &slot = candidate->layouts()[id];
      Fragment stride;
      proof.emit(stride.out, slot.elementStride);
      layoutRow(l, slot, outcome(id), stride);
      if (const auto &view = outcome(id).projection) {
        c.objectBegin();
        c.attribute("access_id", id);
        c.attribute("axis", candidate->axis());
        c.attribute("bytes", fact.bytes);
        proof.checks(c, "checks", view->checks);
        c.attribute("factor", candidate->factor());
        loops.write(c, "loops");
        proof.checks(c, "pointer_checks", {view->byteBase, view->byteOffset});
        c.attributeArray("positive", [&] { c.rawValue(stride.text.str()); });
        c.attribute("root", fact.root);
        numbers(c, "shape", slot.geometry->targetShape);
        c.attribute("version", 1);
        c.objectEnd();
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
    writeMatrix(g, matrix, report);
    g.attribute("factor", factor);
    if (checks.text != "[]")
      checks.write(g, "layout_checks");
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
        bool uniform = effects->invariantLoads[id];
        bool checkBytes = fact.write || fact.isVolatile ||
                          fact.normalizedPointer || uniform ||
                          outcome(id).projection;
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
    const BatchMatrixContract &matrix, const BatchPlan *plan,
    std::optional<ArrayRef<BatchLayoutResult>> verified) {
  writeReports(report, facts, &effects, axis, factor, matrix, plan, verified);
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
