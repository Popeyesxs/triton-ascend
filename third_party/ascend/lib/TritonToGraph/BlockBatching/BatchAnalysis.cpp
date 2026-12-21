// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "BatchRewrite.h"
#include "TritonToGraph/BlockBatching/BatchOpRegistry.h"
#include "TritonToGraph/BlockBatching/ReductionModels.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include <limits>

namespace mlir::triton::cfg {
void BatchRewrite::describeComputation() {
  aggregations.emplace();
  llvm::DenseMap<Operation *, std::optional<unsigned>> ids;
  for (auto [id, op] : llvm::enumerate(workspace.aggregations)) {
    ids[op] = id;
    auto &a = aggregations->emplace_back();
    a.scan = isa<triton::ScanOp>(op);
    if (op->getNumOperands())
      a.type = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    if (auto axis = op->getAttrOfType<IntegerAttr>("axis"))
      a.axis = axis.getInt();
    // Only direct SSA producers, even when the source is later rejected.
    for (Value input : op->getOperands())
      a.inputs.push_back(ids.lookup(input.getDefiningOp()));
    for (Operation *p = op->getParentOp(); p && p != function.getOperation();
         p = p->getParentOp()) {
      a.loops += isa<scf::ForOp>(p);
      a.branches += isa<scf::IfOp>(p);
    }
  }
}

namespace {
constexpr llvm::StringLiteral vvAggregationId = "__vv_aggregation_id";
}

void BatchRewrite::markAggregations() {
  Builder builder(function.getContext());
  for (auto [id, op] : llvm::enumerate(workspace.aggregations))
    op->setAttr(vvAggregationId, builder.getI64IntegerAttr(id));
}

// Consume correspondence markers in the same postorder traversal that
// verifies lane op closure. Sequential groups instead use the SCF unroller.
LogicalResult BatchRewrite::verifyEmission(bool maskedBatch) {
  const bool sequential = plan->preservesGrid();
  unsigned generated = 0;
  auto checked = module.walk([&](Operation *op) -> WalkResult {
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
  if (!sequential && failed(verifyEffects(workspace.semanticAccesses)))
    return function.emitError("missing or invalid planned memory effect");
  if (request.cv)
    return success();
  for (const auto &a : *aggregations)
    if (a.targets.empty() || (!sequential && a.targets.size() != 1))
      return function.emitError("missing VV aggregation correspondence"),
             failure();
  computationSchedule = sequential ? "sequential_iterations" : "program_lanes";
  return success();
}

std::string BatchRewrite::computationJSON() const {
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
  if (!computationSchedule.empty())
    s.attribute("schedule", computationSchedule);
  s.attribute("scope", "normalized_original_program");
  if (!computationSchedule.empty())
    s.attribute("stage", "semantic_ttir_before_memory_views");
  s.attribute("version", computationSchedule.empty() ? 1 : 2);
  s.objectEnd();
  return result;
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
  if (request.factor == 1) {
    report.status = "DISABLED";
    report.reason = "DISABLED";
    return report;
  }
  if (request.factor > std::numeric_limits<int32_t>::max()) {
    report.reason = "FACTOR_OUT_OF_RANGE";
    return report;
  }
  if (llvm::count_if(module.getOps<triton::FuncOp>(),
                     [](triton::FuncOp f) { return f.isPublic(); }) != 1) {
    report.reason = "EXPECTED_SINGLE_PUBLIC_ENTRY";
    return report;
  }
  module.walk([&](Operation *op) {
    const auto name = op->getName().getStringRef();
    ++report.operations[name.str()];
  });
  // Keep the pre-normalization operation counts in the public analysis.
  request.semanticOnly = true;
  auto rewrite = probeBlockBatching(module, request);
  if (failed(rewrite))
    return failure();
  if (rewrite->status == "REWRITTEN")
    rewrite->status = "ANALYZED";
  rewrite->operations = std::move(report.operations);
  return BatchAnalysisReport(std::move(*rewrite));
}
} // namespace mlir::triton::cfg
