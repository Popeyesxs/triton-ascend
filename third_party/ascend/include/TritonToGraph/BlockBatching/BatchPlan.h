// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_PLAN_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_PLAN_H
#include "TritonToGraph/BlockBatching/BatchFacts.h"
#include "TritonToGraph/BlockBatching/BatchLayoutFacts.h"
#include "TritonToGraph/BlockBatching/BatchLoopSchedule.h"
#include "TritonToGraph/BlockBatching/BatchResult.h"
#include <memory>
#include <optional>

namespace mlir::triton::cfg {
// Strategy describes lowering semantics, not a second class hierarchy.
enum class BatchStrategy {
  VectorLanes,
  SequentialLoop,
  MatrixStaticLanes,
  MatrixSpatial,
  MatrixBatch
};

// Access order is the effect identity. Only invariance depends on the
// selected axis. The source facts already own the write and pointer policy.
struct BatchEffects {
  llvm::SmallVector<bool, 0> invariantLoads;
  llvm::SmallVector<unsigned, 0> terminalReads;
  bool validFor(const BatchFacts &facts) const {
    if (invariantLoads.size() != facts.accesses().size())
      return false;
    for (auto [id, fact] : llvm::enumerate(facts.accesses()))
      if (invariantLoads[id] && (fact.write || fact.isVolatile))
        return false;
    return llvm::all_of(
        terminalReads, [&](unsigned id) { return id < invariantLoads.size(); });
  }
};
// Only source access IDs and the two applied permutations outlive the dot.
// No operation or region from a discarded matrix attempt may escape.
struct BatchMatrixContract {
  struct Mask {
    struct Input {
      unsigned access;
      int32_t axes[2];
    } inputs[2];
    SmallVector<unsigned, 1> outputs;
  };
  std::optional<Mask> mask;
  std::string rejection;
  StringRef control;
  bool integer = false;
  bool empty() const {
    return !mask && rejection.empty() && control.empty() && !integer;
  }
};

// All consumers share exactly the decision validated by createChecked. Layout
// and effect buffers transfer only on success so refusals can still report
// the original obligations.
class BatchPlan {
public:
  BatchPlan(const BatchPlan &) = delete;
  BatchPlan &operator=(const BatchPlan &) = delete;
  static BatchResult<std::shared_ptr<const BatchPlan>>
  createChecked(std::shared_ptr<const BatchFacts> facts, int axis,
                int64_t factor, BatchStrategy strategy,
                std::optional<BatchLogicalAxis> logicalAxis,
                llvm::SmallVector<BatchAccessLayout, 0> &&layouts,
                BatchEffects &&effects) {
    using Result = BatchResult<std::shared_ptr<const BatchPlan>>;
    auto invalid = [](std::string reason,
                      std::optional<unsigned> sourceID = {}) {
      return Result::error({std::move(reason), "plan", {}, {}, {}, sourceID});
    };
    if (!facts || axis < 0 || axis >= 3 || factor <= 1 || factor > INT32_MAX)
      return invalid("INVALID_BATCH_PLAN_REQUEST");
    if (!effects.validFor(*facts))
      return invalid("INVALID_BATCH_EFFECT_OBLIGATIONS");
    if (logicalAxis &&
        (logicalAxis->gridAxis != axis ||
         !facts->findLoop(logicalAxis->loopID) || logicalAxis->chunk < 1 ||
         (logicalAxis->distribution != BatchLogicalAxis::Blocked &&
          logicalAxis->distribution != BatchLogicalAxis::Cyclic)))
      return invalid("INVALID_BATCH_LOGICAL_AXIS");
    switch (strategy) {
    case BatchStrategy::VectorLanes:
    case BatchStrategy::MatrixBatch:
      if (layouts.size() != facts->accesses().size())
        return invalid("INCOMPLETE_BATCH_LAYOUT_MAPPING");
      for (auto [id, slot] : llvm::enumerate(layouts)) {
        if (slot.accessID != id || !slot.geometry ||
            slot.geometry->projection != &facts->projection())
          return invalid("INVALID_BATCH_LAYOUT_MAPPING", id);
        const auto &layout = *slot.geometry;
        if (layout.canMaterialize() &&
            (layout.gridAxis != axis ||
             layout.shape != facts->access(id).shape ||
             layout.localAxes.empty() ||
             uint64_t(layout.localAxes.front()) >= layout.targetShape.size() ||
             layout.targetShape[layout.localAxes.front()] !=
                 __int128(layout.tileExtent) * factor))
          return invalid("INVALID_BATCH_LAYOUT_GEOMETRY", id);
      }
      break;
    case BatchStrategy::SequentialLoop:
      if (!logicalAxis)
        return invalid("MISSING_BATCH_LOGICAL_AXIS");
      [[fallthrough]];
    case BatchStrategy::MatrixSpatial:
    case BatchStrategy::MatrixStaticLanes:
      if (!layouts.empty())
        return invalid("UNEXPECTED_BATCH_LAYOUTS");
      break;
    default:
      return invalid("INVALID_BATCH_STRATEGY");
    }
    return Result::success(std::shared_ptr<const BatchPlan>(
        new BatchPlan(std::move(facts), axis, factor, strategy, logicalAxis,
                      std::move(layouts), std::move(effects))));
  }

  BatchStrategy strategy() const { return selectedStrategy; }
  bool isMatrix() const {
    return selectedStrategy == BatchStrategy::MatrixStaticLanes ||
           selectedStrategy == BatchStrategy::MatrixSpatial ||
           selectedStrategy == BatchStrategy::MatrixBatch;
  }
  const BatchFacts &facts() const { return *sourceFacts; }
  int axis() const { return selectedAxis; }
  int64_t factor() const { return laneWidth; }
  BatchSchedule schedule() const {
    return selectedStrategy == BatchStrategy::SequentialLoop
               ? BatchSchedule::SequentialIterations
               : BatchSchedule::ProgramLanes;
  }
  bool preservesGrid() const {
    return schedule() == BatchSchedule::SequentialIterations;
  }
  unsigned hiddenExtentCount() const { return preservesGrid() ? 0 : 3; }
  const std::optional<BatchLogicalAxis> &logicalAxis() const {
    return loopAxis;
  }
  const BatchLoopFact *groupedLoop() const {
    return preservesGrid() ? sourceFacts->findLoop(loopAxis->loopID) : nullptr;
  }
  llvm::ArrayRef<BatchAccessLayout> layouts() const { return layoutPlans; }
  const BatchEffects &effects() const { return proof; }

private:
  BatchPlan(std::shared_ptr<const BatchFacts> facts, int axis, int64_t factor,
            BatchStrategy strategy, std::optional<BatchLogicalAxis> logicalAxis,
            llvm::SmallVector<BatchAccessLayout, 0> &&layouts,
            BatchEffects &&effects)
      : sourceFacts(std::move(facts)), selectedAxis(axis), laneWidth(factor),
        selectedStrategy(strategy), loopAxis(logicalAxis),
        layoutPlans(std::move(layouts)), proof(std::move(effects)) {}
  std::shared_ptr<const BatchFacts> sourceFacts;
  int selectedAxis;
  int64_t laneWidth;
  BatchStrategy selectedStrategy;
  std::optional<BatchLogicalAxis> loopAxis;
  llvm::SmallVector<BatchAccessLayout, 0> layoutPlans;
  BatchEffects proof;
};
// Only a verified rewrite can publish an executable contract.
struct BatchRewriteReport;
class BatchGuardWriter {
  friend class BatchRewrite;
  friend std::string batchEffectsText(const BatchFacts &);
  // A missing outcome describes a decline. A verified schedule may have
  // an empty outcome, for instance when it groups loop iterations.
  static void
  encodeGuard(BatchRewriteReport &report, const BatchFacts &facts,
              const BatchEffects *effects, int axis, int64_t factor,
              const BatchMatrixContract &matrix, const BatchPlan *plan,
              std::optional<ArrayRef<BatchLayoutResult>> verified = {});
};
} // namespace mlir::triton::cfg
#endif
