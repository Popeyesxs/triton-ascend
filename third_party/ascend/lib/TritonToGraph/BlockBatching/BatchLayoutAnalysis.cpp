// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include "TritonToGraph/BlockBatching/BatchFactsJSON.h"
#include "TritonToGraph/BlockBatching/BatchLayoutPlan.h"
#include "TritonToGraph/BlockBatching/BatchLoopSchedule.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include <tuple>
#include <utility>
namespace mlir::triton::cfg {
namespace {
using E = BatchExprRef;
using K = BatchExpr;
using Key = BatchAffineForm::Key;
using Coefficient = BatchAffineForm::Coefficient;
E toBatchExpr(const Coefficient &c) {
  E result = K::leaf(K::Constant, c.constant, 64);
  for (const auto &[atom, coefficient] : c.parameters) {
    auto [kind, id, bits] = atom;
    E term = K::leaf(kind, id, bits);
    if (bits != 64)
      term = K::node(K::ExtSI, 64, term, {}, bits);
    if (coefficient != 1)
      term = K::node(K::Mul, 64, term, K::leaf(K::Constant, coefficient, 64));
    if (result->kind == K::Constant && result->value == 0)
      result = term;
    else
      result = K::node(K::Add, 64, result, term);
  }
  return result;
}

bool contains(E e, K::Kind kind, int64_t id = -1) {
  if (!e)
    return false;
  return (e->kind == kind && (id < 0 || e->value == id)) ||
         contains(e->lhs, kind, id) || contains(e->rhs, kind, id);
}
void conjuncts(E mask, SmallVectorImpl<E> &out) {
  if (!mask)
    return;
  if (mask->kind == K::And) {
    conjuncts(mask->lhs, out);
    conjuncts(mask->rhs, out);
  } else
    out.push_back(mask);
}
// Block-pointer boundary checks include x >= 0, represented by -1 < x.
// Program ids and local coordinates are nonnegative. Remove this predicate
// from layout matching only when exact affine algebra proves it redundant.
// The original access mask and its no-wrap guard remain unchanged; arbitrary
// scalar parameters, induction variables and negative origins are not proven.
bool redundantNonnegativeBound(E predicate) {
  if (predicate->kind != K::SLT || !predicate->lhs ||
      predicate->lhs->kind != K::Constant || predicate->lhs->value != -1)
    return false;
  unsigned budget = 256;
  auto form = BatchAffineForm::fromExpr(
      predicate->rhs, budget,
      batchLeaf(K::Program) | batchLeaf(K::Coordinate) | batchLeaf(K::Grid),
      BatchAffineForm::Profile::Integer, -1);
  return form && form->offset.constant >= 0 &&
         llvm::all_of(form->terms, [](const auto &term) {
           return term.second.constant >= 0;
         });
}
void coordinateIDs(E e, SmallVectorImpl<int64_t> &ids) {
  if (!e)
    return;
  if (e->kind == K::Coordinate && !llvm::is_contained(ids, e->value))
    ids.push_back(e->value);
  coordinateIDs(e->lhs, ids);
  coordinateIDs(e->rhs, ids);
}
bool rangeGroup(E e, ArrayRef<int64_t> axes) {
  if (!e)
    return true;
  if (e->rangeOrigin) {
    SmallVector<int64_t> ids;
    coordinateIDs(e, ids);
    llvm::sort(ids);
    return ArrayRef<int64_t>(ids) == axes;
  }
  if (e->kind == K::Coordinate)
    return false;
  return rangeGroup(e->lhs, axes) && rangeGroup(e->rhs, axes);
}
// A bound on a coordinate, before byte scaling, associates that coordinate's
// local projections with the selected program direction. It excludes all
// other program directions, even if their strides happen to be equal.
// Avoid naming this bind: std::shared_ptr arguments would bring std::bind
// into the overload set through ADL.
bool bindProgramDirection(E predicate, const BatchFacts::Access &fact,
                          BatchLayoutPlan &plan) {
  if (predicate->kind != K::SLT || contains(predicate->rhs, K::Coordinate) ||
      contains(predicate->rhs, K::Program))
    return false;
  unsigned budget = 256;
  auto form =
      BatchAffineForm::fromExpr(predicate->lhs, budget, kBatchLoopLeaves,
                                BatchAffineForm::Profile::Integer, -1);
  if (!form)
    return false;
  SmallVector<int64_t> axes;
  for (const auto &[key, coefficient] : form->terms) {
    int64_t value = coefficient.constant;
    if (!value)
      continue;
    if (std::get<0>(key) == K::Coordinate && value > 0)
      axes.push_back(std::get<1>(key));
    // The mask may advance independently of the pointer (e.g. a fixed
    // column bound shared by successive rows).
    else if (std::get<0>(key) == K::Induction)
      plan.maskInductions.emplace_back(std::get<1>(key), value);
    else if (key != Key{K::Program, plan.gridAxis, 0})
      return false;
  }
  if (axes.empty())
    return false;
  int64_t extent = 1;
  for (int64_t axis : llvm::reverse(axes)) {
    if (axis < 0 || axis >= static_cast<int64_t>(fact.shape.size()) ||
        form->terms[{K::Coordinate, axis, 0}].constant != extent ||
        fact.shape[axis] <= 0 ||
        llvm::MulOverflow(extent, fact.shape[axis], extent))
      return false;
  }
  if (form->terms[{K::Program, plan.gridAxis, 0}].constant != extent)
    return false;
  plan.localAxes = axes;
  plan.tileExtent = extent;
  plan.origin = form->offset.constant;
  plan.coordinate = predicate->lhs;
  plan.upper = predicate->rhs;
  return true;
}
// The last local dimension sets the byte stride. Every other local
// dimension and the grid axis must continue that same mixed-radix chain.
bool hasStrideChain(BatchAffineForm &address, const BatchLayoutPlan &plan) {
  const auto &stride = address.terms[{K::Coordinate, plan.localAxes.back(), 0}];
  if (stride.parameters.empty() && stride.constant <= 0)
    return false;
  int64_t weight = 1;
  auto matches = [&](Key key) {
    auto expected = stride.multiply(Coefficient{weight, {}});
    return expected && address.terms[key] == *expected;
  };
  for (int64_t local : llvm::reverse(plan.localAxes))
    if (!matches({K::Coordinate, local, 0}) ||
        llvm::MulOverflow(weight, plan.shape[local], weight))
      return false;
  return matches({K::Program, plan.gridAxis, 0});
}

// Only after the direction and stride checks can byte coefficients become
// element offsets. Preserve the reason, action and partial proof on refusal.
const char *planElementLayout(const BatchFacts::Access &fact,
                              BatchAffineForm &address, SmallVector<E> masks,
                              int64_t factor, BatchLayoutPlan &plan) {
  plan.maskClass = "linear_prefix";
  auto origin = address.offset.divide(fact.bytes);
  auto stride = address.terms[{K::Coordinate, plan.localAxes.back(), 0}].divide(
      fact.bytes);
  if (!origin || !stride)
    return "NON_ELEMENT_ALIGNED_LAYOUT";
  plan.symbolic = address.symbolic();
  plan.elementOrigin = toBatchExpr(*origin);
  plan.elementStride = toBatchExpr(*stride);

  bool leading = llvm::all_of(llvm::enumerate(plan.localAxes), [](auto item) {
    return item.value() == static_cast<int64_t>(item.index());
  });
  bool column =
      fact.shape.size() == 2 && plan.localAxes == SmallVector<int64_t>{1};
  // A rank-one tile can have a separate, uniform grid row origin.
  bool rowVector = fact.shape.size() == 1 && fact.loopIDs.empty() &&
                   plan.localAxes == SmallVector<int64_t>{0} &&
                   llvm::any_of(address.terms, [&](const auto &term) {
                     auto [kind, id, divisor] = term.first;
                     return kind == K::Program && id != plan.gridAxis &&
                            !term.second.isZero();
                   });
  bool contiguous = (column || rowVector) && stride->parameters.empty() &&
                    stride->constant == 1;
  if (plan.symbolic && !leading && !contiguous)
    return "SYMBOLIC_LAYOUT_BRIDGE_UNSUPPORTED";

  // Keep the full magnitude bound even if some terms preclude a simple view.
  auto magnitudeOf = [](int64_t n) {
    return n < 0 ? -__int128(n) : __int128(n);
  };
  __int128 maxCoordinate = (__int128(INT32_MAX) + factor) * plan.tileExtent;
  __int128 magnitude =
      maxCoordinate * stride->constant + magnitudeOf(origin->constant);
  bool simple = (leading || column) && fact.shape.size() <= 3;
  for (const auto &[key, coefficient] : address.terms) {
    auto [kind, id, divisor] = key;
    if (coefficient.isZero() || key == Key{K::Program, plan.gridAxis, 0} ||
        (kind == K::Coordinate && llvm::is_contained(plan.localAxes, id)))
      continue;
    auto scaled = coefficient.divide(fact.bytes);
    if (!scaled) {
      simple = false;
      continue;
    }
    // A closed unit-column region may retain dynamic pitches. Loop induction
    // offsets and uniform program splits carry their own runtime proofs.
    bool division = kind == K::ProgramQuotient || kind == K::ProgramRemainder;
    if (kind != K::Induction && !division &&
        ((kind != K::Coordinate && kind != K::Program && kind != K::Grid) ||
         (!contiguous && !scaled->parameters.empty())))
      simple = false;
    plan.symbolic |= division;
    plan.restTerms.push_back({kind, id, toBatchExpr(*scaled), divisor});
    magnitude += (__int128(INT32_MAX) + 1) * magnitudeOf(scaled->constant);
  }
  plan.residualMasks = std::move(masks);
  __int128 maxIndex = maxCoordinate + plan.origin;
  if ((!plan.symbolic && magnitude * fact.bytes > INT64_MAX) ||
      maxIndex > INT64_MAX || maxIndex < INT64_MIN)
    return "NEW_BYTE_ENDPOINT_UNPROVEN";
  if (plan.symbolic && !simple)
    return "SYMBOLIC_LAYOUT_BRIDGE_UNSUPPORTED";
  plan.linearMemoryView = simple;
  plan.action = plan.localAxes.front() == 0 && !(rowVector && contiguous)
                    ? BatchLayoutPlan::MemoryView
                    : BatchLayoutPlan::PointwiseRegion;
  return plan.symbolic ? "PROVEN_SYMBOLIC_STRIDE_CHAIN"
                       : "PROVEN_DIRECTION_AND_STRIDE_CHAIN";
}

const char *planAccess(const BatchFacts::Access &fact, int64_t factor,
                       BatchLayoutPlan &plan) {
  const int axis = plan.gridAxis;
  SmallVector<E> predicates;
  conjuncts(fact.mask, predicates);
  llvm::erase_if(predicates, redundantNonnegativeBound);
  bool bound = false, unknown = false;
  for (const auto &predicate : predicates) {
    unknown |= predicate->kind == K::Unknown;
    if (contains(predicate, K::Program, axis)) {
      if (bound || !bindProgramDirection(predicate, fact, plan))
        unknown = true;
      else
        bound = true;
    }
  }
  if (!contains(fact.byteOffset, K::Program, axis)) {
    plan.maskClass = "shared";
    return "SHARED_ACCESS";
  }
  if (unknown)
    return "MASK_NOT_INTERVAL_OR_RECTANGLE";
  if (!bound) {
    if (contains(fact.mask, K::Program, axis))
      return "DIRECTION_UNPROVEN";
    plan.maskClass = "independent_axes";
    return "ALREADY_STRUCTURED";
  }
  int64_t total;
  if (llvm::MulOverflow(plan.tileExtent, factor, total) || total > (1 << 20))
    return "ANALYSIS_BUDGET_EXCEEDED";
  if (plan.localAxes.size() > 1 && !rangeGroup(plan.coordinate, plan.localAxes))
    return "MULTI_AXIS_PROVENANCE_UNPROVEN";
  unsigned budget = 512;
  auto address = BatchAffineForm::fromExpr(
      fact.byteOffset, budget,
      kBatchLoopLeaves | batchLeaf(K::ProgramQuotient) |
          batchLeaf(K::ProgramRemainder),
      BatchAffineForm::Profile::Parameter, axis);
  if (!address || !hasStrideChain(*address, plan))
    return "STRIDE_CHAIN_UNPROVEN";

  // Remove only the exact bound consumed by the direction proof. A second
  // constraint on a collapsed coordinate cannot be emitted as a residual.
  llvm::erase_if(predicates, [&](const E &p) {
    return p->lhs == plan.coordinate && p->rhs == plan.upper;
  });
  for (const auto &predicate : predicates)
    for (int64_t local : plan.localAxes)
      if (contains(predicate, K::Coordinate, local))
        return "MASK_NOT_INTERVAL_OR_RECTANGLE";
  return planElementLayout(fact, *address, std::move(predicates), factor, plan);
}
} // namespace

SmallVector<BatchLayoutPlan, 0>
planBatchLayouts(const BatchRewriteWorkspace &scope, int axis, int64_t factor) {
  SmallVector<BatchLayoutPlan, 0> plans;
  plans.reserve(scope.facts->accesses().size());
  for (auto [id, original] : llvm::enumerate(scope.facts->accesses())) {
    // Normalize both expressions once. A missing origin cannot be treated as
    // a shared address, and the mask proof depends on node identity.
    BatchFacts::Access fact = original;
    for (unsigned loopID : original.loopIDs) {
      const auto &loop = *scope.facts->findLoop(loopID);
      fact.byteOffset =
          normalizeBatchAccessOnLogicalAxis(fact.byteOffset, loop);
      fact.mask = normalizeBatchAccessOnLogicalAxis(fact.mask, loop);
    }
    auto &plan = plans.emplace_back();
    plan.accessID = id;
    plan.gridAxis = axis;
    plan.shape = fact.shape;
    Operation *source = scope.sourceAccesses()[id];
    plan.controlFlowIndependent = isa<triton::FuncOp>(source->getParentOp()) &&
                                  !fact.deviceAddress && fact.byteOffset &&
                                  !contains(fact.byteOffset, K::Unknown) &&
                                  !contains(fact.mask, K::Unknown);
    llvm::raw_string_ostream stream(plan.location);
    source->getLoc().print(stream);
    plan.reason = !fact.loopIDs.empty() && !fact.byteOffset
                      ? "LOOP_ORIGIN_UNPROVEN"
                      : planAccess(fact, factor, plan);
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
std::string serializeBatchLayouts(ArrayRef<BatchLayoutPlan> plans) {
  return serializeBatchLayoutResults(plans, initialBatchLayoutResults(plans));
}
std::string serializeBatchLayoutResults(ArrayRef<BatchLayoutPlan> plans,
                                        ArrayRef<BatchLayoutResult> results) {
  llvm::json::Array rows;
  for (auto [plan, result] : llvm::zip_equal(plans, results)) {
    llvm::json::Array axes, shape, effectiveShape;
    for (auto axis : plan.localAxes)
      axes.push_back(axis);
    for (auto extent : plan.shape) {
      shape.push_back(extent);
      if (extent != 1)
        effectiveShape.push_back(extent);
    }
    rows.push_back(llvm::json::Object{
        {"access_id", plan.accessID},
        {"action", result.action == BatchLayoutPlan::Keep ? "Keep"
                   : result.action == BatchLayoutPlan::MemoryView
                       ? "MemoryView"
                       : "PointwiseRegion"},
        {"selected_grid_axis", plan.gridAxis},
        {"local_axes", std::move(axes)},
        {"original_shape", std::move(shape)},
        {"effective_shape", std::move(effectiveShape)},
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
        {"symbolic_stride", plan.symbolic},
        {"element_stride", batchExprJSON(plan.elementStride)},
        {"proof_scope", plan.needsLayoutGuard()
                            ? "original_and_layout_runtime_guard"
                            : "existing_guard_no_wrap"}});
  }
  return llvm::formatv("{0}",
                       llvm::json::Value(llvm::json::Object{
                           {"planner_version", kBatchLayoutPlannerVersion},
                           {"accesses", std::move(rows)}}))
      .str();
}
} // namespace mlir::triton::cfg
