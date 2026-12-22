// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_MEMORY_MODELS_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_MEMORY_MODELS_H
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/SmallVector.h"
#include <string>
#include <utility>
namespace mlir::triton::cfg {
// Candidate-only normalization; discard the clone on rejection.
LogicalResult normalizeBatchMemory(ModuleOp module, Operation *&failedOp,
                                   std::string &reason);
// Non-owning operands and policy of a real TTIR load or store.
struct BatchMemoryAccess {
  Value ptr, mask, other;
  bool write, isVolatile, hasBoundary;
  int64_t cache, evict;
};
BatchMemoryAccess batchMemoryAccess(Operation *op);
unsigned batchElementBytes(Value pointer, bool normalizedBool = false);
bool isBatchBoolToByteCast(Operation *op);
Value batchBoolLoadSource(Operation *op);
inline bool isBatchNormalizedBoolLoad(Operation *op) {
  return bool(batchBoolLoadSource(op));
}
// Signed scalar address arithmetic. Source validation requires 64-bit index.
Value castBatchAddressI64(OpBuilder &builder, Location loc, Value value);
// Only a module owned by block batching may provide lowering evidence.
struct BatchMemoryObservation {
  unsigned indirectLoads = 0, indirectStores = 0, copies = 0, transposes = 0;
  bool dynamicContiguousCopy = false, owned = false;
};
// Clear private markers on the final lowering walk only.
BatchMemoryObservation observeBatchMemory(ModuleOp module,
                                          bool clearOwner = false);
bool hasBatchDynamicContiguousCopy(ModuleOp module);
struct BatchPointerPlan {
  Value base;
  llvm::SmallVector<std::pair<Value, bool>, 0> byteOffsets;
  // Zero unless every original byte step can be emitted in these units.
  unsigned bytes = 0;
};
} // namespace mlir::triton::cfg
#endif
