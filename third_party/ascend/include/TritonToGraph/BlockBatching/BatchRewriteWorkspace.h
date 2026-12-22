// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_BATCHREWRITEWORKSPACE_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_BATCHREWRITEWORKSPACE_H
#include "TritonToGraph/BlockBatching/BatchFacts.h"
#include "TritonToGraph/BlockBatching/BatchResult.h"
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallBitVector.h"
namespace mlir::triton {
class FuncOp;
} // namespace mlir::triton
namespace mlir::triton::cfg {
class BatchRewriteWorkspace {
  // These tables have different lifetimes. A new axis invalidates variation,
  // while the reduction provenance of the source stays unchanged.
  DenseMap<Value, bool> variation;
  using Domain = std::pair<llvm::SmallBitVector, bool>;
  DenseMap<Value, Domain> domains;
  unsigned indexBits = 0;
  SmallVector<Operation *> sources;
  llvm::DenseMap<Operation *, SmallVector<Value, 0>> captures;
  llvm::DenseMap<Operation *, unsigned> sourceIDs, loopIDs;

public:
  // Reverse clone bindings expire with source analysis.
  IRMapping scalars;
  std::shared_ptr<const BatchFacts> facts;
  SmallVector<Operation *> semanticAccesses;
  llvm::SmallMapVector<Operation *, std::optional<unsigned>, 2> aggregations;
  llvm::DenseMap<Value, BatchPointerPlan> integerAddresses;
  // Only direct signed divisions of an original pid. A dynamic or invalid
  // divisor is still a split and must not opt a matrix path into fusion.
  struct ProgramSplit {
    int axis = -1;
    int64_t period = 0;
  };
  llvm::SmallMapVector<Operation *, ProgramSplit, 4> programSplits;
  bool proveIndexLayout(ModuleOp module);
  BatchResult<std::shared_ptr<const BatchFacts>>
  collectBatchFacts(triton::FuncOp function, bool pointerRecurrences,
                    Operation *fallbackLocation);
  void recordSource(Operation *op);
  ArrayRef<Value> combinerCaptures(Operation *op);
  // Scalar prefix of lanes entering the current program-loop iteration, before
  // the grid mask. Shared by semantic lanes and projected memory views.
  Value iterationLanes;
  ArrayRef<Operation *> sourceAccesses() const { return sources; }
  std::optional<unsigned> sourceID(Operation *op) const {
    auto it = sourceIDs.find(op);
    if (!facts || it == sourceIDs.end() ||
        !validSourceMapping(facts->accesses().size()))
      return std::nullopt;
    return it->second;
  }
  const BatchFacts::Access *sourceFact(Operation *op) const {
    auto id = sourceID(op);
    return id ? &facts->access(*id) : nullptr;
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
  void invalidateSource() {
    indexBits = 0;
    sources.clear();
    aggregations.clear();
    captures.clear();
    integerAddresses.clear();
    programSplits.clear();
    sourceIDs.clear();
    loopIDs.clear();
    variation.clear();
    domains.clear();
  }
  void invalidateGenerated() {
    semanticAccesses.clear();
    iterationLanes = {};
  }
};
} // namespace mlir::triton::cfg
#endif
