// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include "TritonToGraph/BlockBatching/BatchFactsJSON.h"
#include "TritonToGraph/BlockBatching/BatchLayoutPlan.h"
#include "TritonToGraph/BlockBatching/BatchLoopSchedule.h"
#include "TritonToGraph/BlockBatching/ShapeModels.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MathExtras.h"
#include <tuple>
#include <utility>
namespace mlir::triton::cfg {
namespace {
using Forms = DenseMap<Value, std::optional<BatchAffineForm>>;
const BatchAffineForm *lookup(const BatchProjection &ir, Forms &forms, Value e,
                              BatchAffineForm::Profile profile) {
  auto [it, fresh] = forms.try_emplace(e);
  if (fresh) {
    bool address = profile == BatchAffineForm::Profile::Parameter;
    unsigned budget = address ? 512 : 256;
    it->second = BatchAffineForm::fromExpr(
        ir, e, budget,
        address ? ArrayRef<StringLiteral>(kAddressLeaves)
                : ArrayRef<StringLiteral>(kBatchLoopLeaves),
        profile);
  }
  return it->second ? &*it->second : nullptr;
}
using E = Value;
using Key = BatchAffineForm::Key;
using Bridge = BatchLayoutPlan::Bridge;
bool leadingAxes(ArrayRef<int64_t> axes) {
  return llvm::all_of(llvm::enumerate(axes), [](auto item) {
    return item.value() == static_cast<int64_t>(item.index());
  });
}
// Block-pointer boundary checks include x >= 0, represented by -1 < x.
// Program ids and local coordinates are nonnegative. Remove this predicate
// from layout matching only when exact affine algebra proves it redundant.
// The original access mask and its no-wrap guard remain unchanged; arbitrary
// scalar parameters, induction variables and negative origins are not proven.
bool redundantNonnegativeBound(const BatchProjection &ir, E predicate) {
  auto cmp = predicate.getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
      literal(cmp.getLhs()) != -1)
    return false;
  unsigned budget = 256;
  auto form = BatchAffineForm::fromExpr(ir, cmp.getRhs(), budget,
                                        {"pid", "coord", "grid"},
                                        BatchAffineForm::Profile::Integer);
  return form && form->offset.constant >= 0 &&
         llvm::all_of(form->terms, [](const auto &term) {
           return term.second.constant >= 0;
         });
}
void conjuncts(const BatchProjection &ir, E mask, SmallVectorImpl<E> &out) {
  if (!mask)
    return;
  if (auto both = mask.getDefiningOp<arith::AndIOp>()) {
    conjuncts(ir, both.getLhs(), out);
    conjuncts(ir, both.getRhs(), out);
  } else if (!redundantNonnegativeBound(ir, mask))
    out.push_back(mask);
}
// A bound on a coordinate, before byte scaling, associates that coordinate's
// local projections with the selected program direction. It excludes all
// other program directions, even if their strides happen to be equal.
bool bindProgramDirection(Forms &directions, E predicate,
                          const BatchFacts::Access &fact, BatchLayoutPlan &plan,
                          SmallVectorImpl<int64_t> &weights) {
  auto &ir = *plan.projection;
  auto cmp = predicate.getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt)
    return false;
  auto upper = ir.uses(cmp.getRhs());
  if (upper.coordinates || upper.programs)
    return false;
  auto *form =
      lookup(ir, directions, cmp.getLhs(), BatchAffineForm::Profile::Integer);
  if (!form)
    return false;
  SmallVector<int64_t> axes;
  for (const auto &[key, coefficient] : form->terms) {
    int64_t value = coefficient.constant;
    if (!value)
      continue;
    if (std::get<0>(key) == "coord" && value > 0)
      axes.push_back(std::get<1>(key));
    // The mask may advance independently of the pointer (e.g. a fixed
    // column bound shared by successive rows).
    else if (std::get<0>(key) == "iv")
      plan.maskInductions.emplace_back(std::get<1>(key), value);
    else if (key != Key{"pid", plan.gridAxis, 0})
      return false;
  }
  if (axes.empty())
    return false;
  int64_t extent = 1;
  SmallVector<int64_t> shape;
  for (int64_t axis : axes) {
    if (axis < 0 || axis >= static_cast<int64_t>(fact.shape.size()) ||
        fact.shape[axis] <= 0 ||
        llvm::MulOverflow(extent, fact.shape[axis], extent))
      return false;
    shape.push_back(fact.shape[axis]);
  }
  auto strides = mlir::computeStrides(shape);
  weights.assign(strides.begin(), strides.end());
  for (auto [axis, weight] : llvm::zip_equal(axes, weights))
    if (form->lookup({"coord", axis, 0}).constant != weight)
      return false;
  if (form->lookup({"pid", plan.gridAxis, 0}).constant != extent)
    return false;
  plan.localAxes = std::move(axes);
  plan.tileExtent = extent;
  plan.origin = form->offset.constant;
  plan.upper = cmp.getRhs();
  return true;
}
// The last local dimension sets the byte stride. Every other local
// dimension and the grid axis must continue that same mixed-radix chain.
bool hasStrideChain(const BatchAffineForm &address, const BatchLayoutPlan &plan,
                    ArrayRef<int64_t> weights) {
  const auto &stride = address.lookup({"coord", plan.localAxes.back(), 0});
  if (stride.parameters.empty() && stride.constant <= 0)
    return false;
  auto matches = [&](Key key, int64_t weight) {
    return address.lookup(key).divide(weight) == stride;
  };
  for (auto [local, weight] : llvm::zip_equal(plan.localAxes, weights))
    if (!matches({"coord", local, 0}, weight))
      return false;
  return matches({"pid", plan.gridAxis, 0}, plan.tileExtent);
}

// Only after the direction and stride checks can byte coefficients become
// element offsets. Preserve the reason, action and partial proof on refusal.
const char *planElementLayout(const BatchFacts::Access &fact,
                              const BatchAffineForm &address,
                              SmallVector<E> masks, int64_t factor,
                              BatchLayoutPlan &plan) {
  plan.maskClass = "linear_prefix";
  auto origin = address.offset.divide(fact.bytes);
  auto stride =
      address.lookup({"coord", plan.localAxes.back(), 0}).divide(fact.bytes);
  if (!origin || !stride)
    return "NON_ELEMENT_ALIGNED_LAYOUT";
  plan.symbolic = address.symbolic();
  bool leading = leadingAxes(plan.localAxes);
  bool column =
      fact.shape.size() == 2 && plan.localAxes == SmallVector<int64_t>{1};
  // A rank-one tile can have a separate, uniform grid row origin.
  bool rowVector =
      fact.shape.size() == 1 && fact.loopIDs.empty() &&
      plan.localAxes == SmallVector<int64_t>{0} &&
      llvm::any_of(address.terms, [&](const auto &term) {
        auto [kind, id, divisor] = term.first;
        return kind == "pid" && id != plan.gridAxis && !term.second.is(0);
      });
  plan.elementOrigin = std::move(*origin);
  plan.elementStride = std::move(stride);
  bool contiguous = (column || rowVector) && plan.elementStride->is(1);
  auto unsupported = [&]() {
    plan.symbolicBridge = Bridge::Unsupported;
    return "SYMBOLIC_LAYOUT_BRIDGE_UNSUPPORTED";
  };
  if (plan.symbolic && !leading && !contiguous)
    return unsupported();

  // Keep the full magnitude bound even if some terms preclude a simple view.
  auto magnitudeOf = [](int64_t n) {
    return n < 0 ? -__int128(n) : __int128(n);
  };
  __int128 maxCoordinate = (__int128(INT32_MAX) + factor) * plan.tileExtent;
  __int128 magnitude = maxCoordinate * plan.elementStride->constant +
                       magnitudeOf(plan.elementOrigin.constant);
  bool simple = (leading || column) && fact.shape.size() <= 3;
  for (const auto &[key, coefficient] : address.terms) {
    auto [kind, id, divisor] = key;
    if (coefficient.is(0) || key == Key{"pid", plan.gridAxis, 0} ||
        (kind == "coord" && llvm::is_contained(plan.localAxes, id)))
      continue;
    auto scaled = coefficient.divide(fact.bytes);
    if (!scaled) {
      simple = false;
      continue;
    }
    // A closed unit-column region may retain dynamic pitches. Loop induction
    // offsets and uniform program splits carry their own runtime proofs.
    bool division = kind == "pid_div" || kind == "pid_rem";
    if (kind != "iv" && !division &&
        ((kind != "coord" && kind != "pid" && kind != "grid") ||
         (!contiguous && !scaled->parameters.empty())))
      simple = false;
    plan.symbolic |= division;
    magnitude += (__int128(INT32_MAX) + 1) * magnitudeOf(scaled->constant);
    plan.restTerms.push_back({kind, id, std::move(*scaled), divisor});
  }
  // Preserve the original emission order independently of tag spelling.
  // The map already orders equal kinds by axis and divisor.
  constexpr StringLiteral order[] = {"pid",  "pid_div", "pid_rem",
                                     "grid", "coord",   "iv"};
  llvm::stable_sort(plan.restTerms, [&](const auto &a, const auto &b) {
    return llvm::find(order, a.kind) < llvm::find(order, b.kind);
  });
  plan.residualMasks = std::move(masks);
  __int128 maxIndex = maxCoordinate + plan.origin;
  if ((!plan.symbolic && magnitude * fact.bytes > INT64_MAX) ||
      maxIndex > INT64_MAX || maxIndex < INT64_MIN)
    return "NEW_BYTE_ENDPOINT_UNPROVEN";
  if (plan.symbolic) {
    if (!simple)
      return unsupported();
    plan.symbolicBridge = Bridge::Proven;
  }
  plan.linearMemoryView = simple;
  auto &ir = *plan.projection;
  plan.canMaterialize = simple && ir.uses(plan.upper).upper &&
                        llvm::all_of(plan.residualMasks, [&](Value mask) {
                          auto u = ir.uses(mask);
                          return u.predicate && !u.usesProgram(plan.gridAxis);
                        });
  plan.action = plan.localAxes.front() == 0 && !(rowVector && contiguous)
                    ? BatchLayoutPlan::MemoryView
                    : BatchLayoutPlan::PointwiseRegion;
  return plan.symbolic ? "PROVEN_SYMBOLIC_STRIDE_CHAIN"
                       : "PROVEN_DIRECTION_AND_STRIDE_CHAIN";
}

const char *planAccess(Forms &directions, Forms &addresses,
                       const BatchFacts::Access &fact, E offset, E mask,
                       ArrayRef<E> predicates, int64_t factor,
                       BatchLayoutPlan &plan) {
  const int axis = plan.gridAxis;
  auto &ir = *plan.projection;
  unsigned bit = 1u << axis;
  auto offsetUses = ir.uses(offset);
  SmallVector<int64_t> weights;
  bool unknown = false;
  auto bound = predicates.end();
  for (auto &predicate : predicates) {
    auto uses = ir.uses(predicate);
    unknown |= uses.unknown;
    if (uses.programs & bit) {
      if (bound != predicates.end() ||
          !bindProgramDirection(directions, predicate, fact, plan, weights))
        unknown = true;
      else
        bound = &predicate;
    }
  }
  if (!(offsetUses.programs & bit)) {
    plan.maskClass = "shared";
    return "SHARED_ACCESS";
  }
  if (unknown)
    return "MASK_NOT_INTERVAL_OR_RECTANGLE";
  if (bound == predicates.end()) {
    if (ir.uses(mask).programs & bit)
      return "DIRECTION_UNPROVEN";
    plan.maskClass = "independent_axes";
    return "ALREADY_STRUCTURED";
  }
  int64_t total;
  if (llvm::MulOverflow(plan.tileExtent, factor, total) ||
      total > kMaxBatchTileElements)
    return "ANALYSIS_BUDGET_EXCEEDED";
  unsigned fused = 0;
  for (int64_t local : plan.localAxes)
    fused |= 1u << local;
  if (plan.localAxes.size() > 1) {
    auto uses = ir.uses(bound->getDefiningOp<arith::CmpIOp>().getLhs());
    if (uses.bare || (uses.group && *uses.group != fused))
      return "MULTI_AXIS_PROVENANCE_UNPROVEN";
  }
  // Reject selected-axis splits before cancellation, independently of the
  // shared mathematical decomposition.
  auto *address =
      lookup(ir, addresses, offset, BatchAffineForm::Profile::Parameter);
  // A coupled column tail with an unproved parameterized pitch cannot
  // safely fall back to a full-tile read/select/write.
  if (!address && !leadingAxes(plan.localAxes) && offsetUses.parameter)
    plan.symbolicBridge = Bridge::Unknown;
  if (!address || (offsetUses.splits & bit) ||
      !hasStrideChain(*address, plan, weights))
    return "STRIDE_CHAIN_UNPROVEN";

  // Remove only the exact bound consumed by the direction proof. A second
  // constraint on a collapsed coordinate cannot be emitted as a residual.
  SmallVector<E> residual(predicates);
  residual.erase(residual.begin() + (bound - predicates.begin()));
  for (Value predicate : residual)
    if (ir.uses(predicate).coordinates & fused)
      return "MASK_NOT_INTERVAL_OR_RECTANGLE";
  return planElementLayout(fact, *address, std::move(residual), factor, plan);
}
} // namespace

BatchLayoutPlanner::BatchLayoutPlanner(const BatchFacts &facts)
    : ir(facts.projection()) {
  inputs.reserve(facts.accesses().size());
  for (const auto &fact : facts.accesses()) {
    Input input{fact, fact.byteOffset, fact.mask, {}};
    for (unsigned id : fact.loopIDs)
      std::tie(input.offset, input.mask) = normalizeBatchAccessOnLogicalAxis(
          input.offset, input.mask, *facts.findLoop(id));
    conjuncts(ir, input.mask, input.predicates);
    inputs.push_back(std::move(input));
  }
}

SmallVector<BatchLayoutPlan, 0> BatchLayoutPlanner::plan(int axis,
                                                         int64_t factor) {
  SmallVector<BatchLayoutPlan, 0> plans;
  plans.reserve(inputs.size());
  for (auto [id, input] : llvm::enumerate(inputs)) {
    auto &plan = plans.emplace_back();
    plan.projection = &ir;
    plan.accessID = id;
    plan.gridAxis = axis;
    plan.shape = input.fact.shape;
    plan.reason =
        !input.fact.loopIDs.empty() && !input.offset
            ? "LOOP_ORIGIN_UNPROVEN"
            : planAccess(directions, addresses, input.fact, input.offset,
                         input.mask, input.predicates, factor, plan);
  }
  return plans;
}
SmallVector<BatchLayoutResult, 0>
initialBatchLayoutResults(ArrayRef<BatchLayoutPlan> plans) {
  SmallVector<BatchLayoutResult, 0> results;
  for (const auto &plan : plans)
    results.push_back({plan.accessID, plan.action, plan.reason, false, {}});
  return results;
}
// Unmaterialized plans still report their candidate stride.
static Value reportStride(const BatchLayoutPlan &plan,
                          const BatchLayoutResult &result) {
  if (result.projection)
    return result.projection->stride;
  if (!plan.elementStride)
    return {};
  auto &ir = *plan.projection;
  return plan.elementStride->emit(
      [&](int64_t n) { return ir.constant(n); },
      [&](int64_t id, unsigned bits) {
        return ir.castWidth(ir.input(BatchInput::Argument, id, bits), 64);
      },
      [&](StringRef name, E a, E b) {
        return name == "muli" ? ir.combine<arith::MulIOp>(a, b)
                              : ir.combine<arith::AddIOp>(a, b);
      });
}

std::string serializeBatchLayouts(ArrayRef<BatchLayoutPlan> plans) {
  return serializeBatchLayoutResults(plans, initialBatchLayoutResults(plans));
}
std::string serializeBatchLayoutResults(ArrayRef<BatchLayoutPlan> plans,
                                        ArrayRef<BatchLayoutResult> results) {
  llvm::json::Array rows;
  for (auto [plan, result] : llvm::zip_equal(plans, results)) {
    using Array = llvm::json::Array;
    auto effectiveShape = llvm::make_filter_range(
        plan.shape, [](int64_t extent) { return extent != 1; });
    rows.push_back(llvm::json::Object{
        {"access_id", plan.accessID},
        {"action", result.action == BatchLayoutPlan::Keep ? "Keep"
                   : result.action == BatchLayoutPlan::MemoryView
                       ? "MemoryView"
                       : "PointwiseRegion"},
        {"selected_grid_axis", plan.gridAxis},
        {"local_axes", Array(plan.localAxes)},
        {"original_shape", Array(plan.shape)},
        {"effective_shape", Array(effectiveShape)},
        {"control_flow_independent", plan.controlFlowIndependent},
        {"tile_extent", plan.tileExtent},
        {"origin", plan.origin},
        {"reason", result.reason},
        {"mask_class", plan.maskClass},
        {"source_location", plan.location},
        {"rewritten", result.rewritten},
        {"bridge", !result.rewritten ? "not_applied"
                   : result.action == BatchLayoutPlan::PointwiseRegion
                       ? "direct_pointwise"
                       : "ordered_view"},
        {"expected_memory_form",
         result.rewritten ? "strided_block_candidate" : "semantic"},
        {"symbolic_bridge",
         plan.symbolicBridge == Bridge::Proven        ? "proven"
         : plan.symbolicBridge == Bridge::Unsupported ? "unsupported"
         : plan.symbolicBridge == Bridge::Unknown     ? "unknown"
                                                      : "not_required"},
        {"symbolic_layout", plan.symbolic},
        {"symbolic_stride",
         plan.elementStride && !plan.elementStride->parameters.empty()},
        {"requires_layout_guard",
         plan.action != BatchLayoutPlan::Keep && plan.linearMemoryView},
        {"element_stride",
         guardJSON(*plan.projection, reportStride(plan, result))},
        // A materialized view also needs absolute pointer bounds.
        {"proof_scope", result.projection ? "original_and_layout_runtime_guard"
                                          : "existing_guard_no_wrap"}});
  }
  return llvm::formatv("{0}",
                       llvm::json::Value(llvm::json::Object{
                           {"planner_version", kBatchLayoutPlannerVersion},
                           {"accesses", std::move(rows)}}))
      .str();
}
} // namespace mlir::triton::cfg
