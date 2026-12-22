// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchFactsJSON.h"
#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "llvm/Support/JSON.h"
#include <type_traits>

namespace mlir::triton::cfg {
namespace {
using Stream = llvm::json::OStream;

// Only reuse complete values produced by this writer. User-provided strings
// always go through OStream, never rawValue.
struct Fragment {
  SmallString<128> text;
  llvm::raw_svector_ostream os{text};
  Stream out{os};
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
  // Stream each pair immediately. Ranges here are MLIR operands or native
  // dimensions, never a collection of intermediate JSON values.
  void emit(Stream &s, const Fragment &f) { s.rawValue(f.text.str()); }
  template <typename T> void emit(Stream &s, const T &v) {
    if constexpr (std::is_integral_v<T>)
      s.value(v);
    else if constexpr (std::is_convertible_v<const T &, StringRef>)
      s.value(StringRef(v));
    else
      s.array([&] {
        for (const auto &item : v)
          emit(s, item);
      });
  }
  template <typename T, typename... Rest>
  void fields(Stream &s, StringRef name, const T &value, const Rest &...rest) {
    s.attributeBegin(name);
    emit(s, value);
    s.attributeEnd();
    if constexpr (sizeof...(rest) != 0)
      fields(s, rest...);
  }
  template <typename... T> void row(Stream &s, const T &...fieldsToWrite) {
    s.object([&] { fields(s, fieldsToWrite...); });
  }
  void emit(Stream &s, const BatchLoopFact &l) {
    row(s, "bits", l.bits, "id", l.id, "lower", l.lower, "step", l.step,
        "upper", l.upper);
  }
};

void layoutRow(Proof &proof, Stream &s, const BatchAccessLayout &slot,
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
  const auto bridge = !rewritten ? "not_applied"
                      : action == BatchLayoutPlan::PointwiseRegion
                          ? "direct_pointwise"
                          : "ordered_view";
  s.objectBegin();
  proof.fields(s, "access_id", slot.accessID, "action", actions[action],
               "bridge", bridge, "control_flow_independent",
               slot.controlFlowIndependent);
  proof.fields(s, "effective_shape", effectiveShape, "element_stride", stride,
               "expected_memory_form",
               rewritten ? "strided_block_candidate" : "semantic");
  proof.fields(s, "local_axes", plan.localAxes, "mask_class",
               masks[plan.maskClass], "origin", plan.origin, "original_shape",
               plan.shape);
  proof.fields(s, "proof_scope",
               rewritten ? "original_and_layout_runtime_guard"
                         : "existing_guard_no_wrap",
               "reason", refused ? outcome.refusal : plan.reason,
               "requires_layout_guard",
               plan.action != BatchLayoutPlan::Keep && plan.linearMemoryView);
  proof.fields(s, "rewritten", rewritten, "selected_grid_axis", plan.gridAxis,
               "source_location", slot.location);
  proof.fields(s, "symbolic_bridge",
               bridges[static_cast<unsigned>(plan.symbolicBridge)],
               "symbolic_layout", plan.symbolic, "symbolic_stride",
               plan.stride && !plan.stride->parameters.empty(), "tile_extent",
               plan.tileExtent);
  s.objectEnd();
}

void writeMatrix(Proof &proof, Stream &s, const BatchMatrixContract &matrix,
                 const BatchRewriteReport &report) {
  const auto &lowering = report.cvLowering;
  if (lowering == "static_uniform_control_lanes_v1" ||
      lowering == "rank3_uniform_control_batch_v1" ||
      lowering == "m_concat_matmul_uniform_control" ||
      lowering == "n_concat_matmul_uniform_control")
    s.attributeObject("cv_control_flow_contract", [&] {
      proof.fields(s, "dot_rank", matrix.mask ? 3 : 2, "for_count",
                   report.operations.at("scf.for"), "if_count",
                   report.operations.at("scf.if"), "lane_semantics",
                   matrix.mask                ? "independent_batch"
                   : matrix.rejection.empty() ? "spatial_concatenation"
                                              : "original_program_clone",
                   "uniform_bounds", true, "version", 1);
    });
  if (lowering == "static_integer_lanes_v1")
    s.attributeObject("cv_integer_contract", [&] {
      proof.fields(s, "accumulator_bits", 32, "dot_rank", 2, "input_bits", 8,
                   "lane_semantics", "original_program_clone", "version", 1);
    });
  if (!matrix.rejection.empty())
    s.attribute("cv_loop_fusion_rejection", matrix.rejection);
  if (const auto &mask = matrix.mask)
    s.attributeObject("cv_mask_contract", [&] {
      s.attributeArray("inputs", [&] {
        for (auto [index, input] : llvm::enumerate(mask->inputs)) {
          proof.row(s, "access", input.access, "axes", input.axes, "operand",
                    index);
        }
      });
      proof.fields(s, "outputs", mask->outputs, "version", 1);
    });
}

} // namespace

void BatchGuardWriter::encodeGuard(
    BatchRewriteReport &report, const BatchMatrixContract &matrix,
    std::optional<ArrayRef<BatchLayoutResult>> verified) const {
  assert((candidate || !verified) && "cannot publish a pending proof");
  Proof proof{&facts.projection()};
  std::string guard, layout;
  llvm::raw_string_ostream guardOS(guard), layoutOS(layout);
  Stream g(guardOS), l(layoutOS);
  Fragment checks;
  Stream &c = checks.out;
  bool hasLayout = candidate && !candidate->layouts().empty();
  bool hasChecks = false;
  const BatchLayoutResult pending;
  auto outcome = [&](unsigned id) -> const BatchLayoutResult & {
    return verified && hasLayout ? (*verified)[id] : pending;
  };
  l.objectBegin();
  g.objectBegin();
  c.arrayBegin();
  l.attributeArray("accesses", [&] {
    g.attributeArray("accesses", [&] {
      for (auto [id, fact] : llvm::enumerate(facts.accesses())) {
        const auto &joint = fact.joint;
        Fragment loops;
        loops.out.array([&, ids = ArrayRef<unsigned>(fact.loopIDs)] {
          for (unsigned i : ids)
            proof.emit(loops.out, *facts.findLoop(i));
        });
        proof.row(g, "bytes", fact.bytes, "device_address", fact.deviceAddress,
                  "loops", loops, "mask", joint.mask ? joint.mask : fact.mask,
                  "offset", joint.offset ? joint.offset : fact.byteOffset,
                  "pointer_checks", fact.pointerChecks, "root", fact.root,
                  "shape",
                  joint.width ? ArrayRef<int64_t>(joint.width)
                              : ArrayRef<int64_t>(fact.shape),
                  "volatile", fact.isVolatile, "write", fact.write);
        if (!hasLayout)
          continue;

        const auto &slot = candidate->layouts()[id];
        Fragment stride;
        proof.emit(stride.out, slot.elementStride);
        const auto &result = outcome(id);
        layoutRow(proof, l, slot, result, stride);
        if (const auto &view = result.projection) {
          hasChecks = true;
          proof.row(c, "access_id", id, "axis", axis, "bytes", fact.bytes,
                    "checks", view->checks, "factor", factor, "loops", loops,
                    "pointer_checks",
                    ArrayRef<Value>{view->byteBase, view->byteOffset},
                    "positive", ArrayRef<Fragment>(stride), "root", fact.root,
                    "shape", slot.geometry->targetShape, "version", 1);
        }
      }
    });
  });
  l.attribute("planner_version", kBatchLayoutPlannerVersion);
  l.objectEnd();
  c.arrayEnd();
  if (effects) {
    g.attribute("axis", axis);
    writeMatrix(proof, g, matrix, report);
    g.attribute("factor", factor);
    if (hasChecks)
      proof.fields(g, "layout_checks", checks);
    if (verified && candidate->preservesGrid())
      g.attributeObject("loop_schedule", [&] {
        proof.fields(g, "factor", factor, "grid_policy", "preserve", "kind",
                     "sequential_iterations_v1", "loop",
                     *candidate->groupedLoop(), "version", 1);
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
        proof.row(g, "access_id", id, "proof",
                  checkBytes ? "byte_domain" : "lane_correspondence", "rule",
                  rule);
      }
    });
    g.attribute("plan_kind", "unified");
    proof.fields(g, "semantic_contract_version", 4, "terminal_read_ids",
                 effects->terminalReads);
  }
  g.attribute("version", effects ? 3 : 2);
  g.objectEnd();
  if (!proof.remaining) {
    report.guardJSON = effects ? "" : "null";
    return;
  }
  report.guardJSON = std::move(guard);
  if (verified || hasLayout)
    report.layoutJSON = std::move(layout);
}

std::string batchEffectsText(const BatchFacts &facts) {
  BatchRewriteReport report;
  BatchGuardWriter(facts).encodeGuard(report, {});
  return std::move(report.guardJSON);
}

std::string batchLoopText(const BatchLoopFact &loop) {
  Proof proof{loop.owner()};
  std::string result;
  llvm::raw_string_ostream os(result);
  Stream stream(os);
  proof.emit(stream, loop);
  return proof.remaining ? std::move(result) : "null";
}
} // namespace mlir::triton::cfg
