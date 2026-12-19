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
class BatchRewriteWorkspace {
  // These tables have different lifetimes. A new axis invalidates variation,
  // while reduction provenance and generated SSA bindings remain unchanged.
  DenseMap<Value, bool> variation;
  using Domain = std::pair<llvm::SmallBitVector, bool>;
  DenseMap<Value, Domain> domains;
  Operation *indexedRoot = nullptr;
  SmallVector<Operation *> sources;
  llvm::DenseMap<Operation *, SmallVector<Value, 0>> captures;
  llvm::DenseMap<Operation *, unsigned> sourceIDs, loopIDs;

public:
  std::shared_ptr<const BatchFacts> facts;
  IRMapping generated;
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
    if (op)
      sourceIDs.try_emplace(op, sources.size());
    sources.push_back(op);
  }
  void recordLoop(Operation *op, unsigned id) { loopIDs[op] = id; }
  std::optional<unsigned> loopID(Operation *op) const {
    auto i = loopIDs.find(op);
    return i == loopIDs.end() ? std::nullopt
                              : std::optional<unsigned>(i->second);
  }
  bool validSourceMapping(size_t count) const {
    // recordAccess appends in ID order. A duplicate or missing op leaves
    // the reverse index strictly smaller than the source list.
    return sources.size() == count && sourceIDs.size() == count;
  }
  void beginVariationScope() { variation.clear(); }
  bool known(Value v) const { return variation.contains(v); }
  bool isVarying(Value v) const { return variation.lookup(v); }
  void recordVariation(Value v, bool varies) { variation[v] |= varies; }

  bool mergeRows(Value v, const llvm::SmallBitVector &rows, bool unknown) {
    if (rows.none() && !unknown)
      return false;
    auto &domain = domains[v];
    auto old = domain;
    // SmallBitVector union grows to the longer input, never losing rows.
    domain.first |= rows;
    domain.second |= unknown;
    return old != domain;
  }
  std::optional<Domain> aggregation(Value v) const {
    auto it = domains.find(v);
    return it == domains.end() ? std::nullopt : std::optional(it->second);
  }
  // An omitted entry would leave the original SSA value in the clone.
  std::optional<IRMapping>
  cloneOperands(ValueRange inputs,
                llvm::function_ref<Value(Value)> remap = nullptr) const {
    IRMapping mapped;
    for (Value input : inputs) {
      Value value = remap ? remap(input) : generated.lookupOrNull(input);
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
    variation.clear();
    domains.clear();
    generated.clear();
  }
  void invalidateGenerated() {
    semanticAccesses.clear();
    iterationLanes = {};
    generated.clear();
  }
};
} // namespace mlir::triton::cfg
#endif
