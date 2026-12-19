// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_BATCHREWRITEWORKSPACE_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_BATCHREWRITEWORKSPACE_H
#include "TritonToGraph/BlockBatching/BatchFacts.h"
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallBitVector.h"
namespace mlir::triton::cfg {
enum class BatchVariation { Unknown, Uniform, Varying };
class BatchRewriteWorkspace {
public:
  struct GeneratedBinding {
    Value value;
    bool varying = false;
  };

private:
  struct ValueState {
    BatchVariation source = BatchVariation::Unknown;
    GeneratedBinding generated;
    bool aggregationUnknown = false;
    llvm::SmallBitVector aggregationRows;
  };
  llvm::DenseMap<Value, ValueState> values;
  Operation *indexedRoot = nullptr;
  SmallVector<Operation *> sources;
  llvm::DenseMap<Operation *, SmallVector<Value, 0>> captures;
  llvm::DenseMap<Operation *, unsigned> sourceIDs, loopIDs;

public:
  std::shared_ptr<const BatchFacts> facts;
  SmallVector<Operation *> semanticAccesses, aggregations;
  llvm::DenseMap<Value, BatchPointerPlan> integerAddresses;
  void indexSource(
      Operation *function,
      llvm::function_ref<void(Operation *, const WalkStage &)> visit = nullptr);
  ArrayRef<Value> combinerCaptures(Operation *op);
  // Scalar prefix of lanes entering the current program-loop iteration, before
  // the grid mask. Shared by semantic lanes and projected memory views.
  Value iterationLanes;
  ArrayRef<Operation *> sourceAccesses() const { return sources; }
  const auto &sourceIDsByOp() const { return sourceIDs; }
  const BatchFacts::Access *sourceFact(Operation *op) const {
    auto it = sourceIDs.find(op);
    if (!facts || it == sourceIDs.end() ||
        sources.size() != facts->accesses().size() ||
        it->second >= sources.size() || sources[it->second] != op)
      return nullptr;
    return &facts->access(it->second);
  }
  void recordAccess(Operation *op) {
    // Preserve frozen facts for diagnostics until a new source is recorded.
    facts.reset();
    sourceIDs[op] = sources.size();
    sources.push_back(op);
  }
  void recordLoop(Operation *op, unsigned id) { loopIDs[op] = id; }
  std::optional<unsigned> loopID(Operation *op) const {
    auto i = loopIDs.find(op);
    return i == loopIDs.end() ? std::nullopt
                              : std::optional<unsigned>(i->second);
  }
  bool validSourceMapping(size_t count) const {
    if (sources.size() != count || sourceIDs.size() != count)
      return false;
    for (auto [id, source] : llvm::enumerate(sources)) {
      auto it = sourceIDs.find(source);
      if (!source || it == sourceIDs.end() || it->second != id)
        return false;
    }
    return true;
  }
  void beginVariationScope() {
    for (auto &item : values)
      item.second.source = BatchVariation::Unknown;
  }
  bool known(Value v) const {
    auto i = values.find(v);
    return i != values.end() && i->second.source != BatchVariation::Unknown;
  }
  bool isVarying(Value v) const {
    auto i = values.find(v);
    return i != values.end() && i->second.source == BatchVariation::Varying;
  }
  void recordVariation(Value v, bool varies) {
    auto &state = values[v].source;
    if (varies || state == BatchVariation::Unknown)
      state = varies ? BatchVariation::Varying : BatchVariation::Uniform;
  }
  bool mergeRows(Value v, const llvm::SmallBitVector &rows, bool unknown) {
    if (rows.none() && !unknown)
      return false;
    auto &state = values[v];
    auto old = state.aggregationRows;
    bool changed = unknown && !state.aggregationUnknown;
    state.aggregationUnknown |= unknown;
    // operator|= widens to the longer operand by itself. Resizing to
    // rows.size() first would let a narrower later merge truncate the
    // recorded domain, silently dropping rows and reporting that loss as a
    // change. Widening only keeps the merge monotone.
    state.aggregationRows |= rows;
    return changed || old != state.aggregationRows;
  }
  std::optional<std::pair<llvm::SmallBitVector, bool>>
  aggregation(Value v) const {
    auto i = values.find(v);
    if (i == values.end() ||
        (!i->second.aggregationUnknown && i->second.aggregationRows.none()))
      return std::nullopt;
    return std::make_pair(i->second.aggregationRows,
                          i->second.aggregationUnknown);
  }
  void bindGenerated(Value v, Value generated, bool varies) {
    values[v].generated = {generated, varies};
  }
  GeneratedBinding generatedBinding(Value v) const {
    auto i = values.find(v);
    return i == values.end() ? GeneratedBinding{} : i->second.generated;
  }
  Value lookupGenerated(Value v) const { return generatedBinding(v).value; }
  // An omitted entry would leave the original SSA value in the clone.
  std::optional<IRMapping>
  cloneOperands(ValueRange inputs,
                llvm::function_ref<Value(Value)> remap = nullptr) const {
    IRMapping mapped;
    for (Value input : inputs) {
      Value value = remap ? remap(input) : lookupGenerated(input);
      if (!value)
        return std::nullopt;
      mapped.map(input, value);
    }
    return mapped;
  }
  void invalidateSource() {
    indexedRoot = nullptr;
    sources.clear();
    aggregations.clear();
    captures.clear();
    integerAddresses.clear();
    sourceIDs.clear();
    loopIDs.clear();
    values.clear();
  }
  void invalidateGenerated() {
    semanticAccesses.clear();
    iterationLanes = {};
    for (auto &entry : values)
      entry.second.generated = {};
  }
};
} // namespace mlir::triton::cfg
#endif
