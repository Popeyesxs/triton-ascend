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
unsigned batchElementBytes(Value pointer, bool normalizedBool = false);
bool isBatchBoolToByteCast(Operation *op);
bool isBatchNormalizedBoolLoad(Operation *op);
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
  bool lowerable = true;
  // Zero means the byte steps cannot be emitted as element displacements.
  unsigned elementBytes(Type result) const;
};
} // namespace mlir::triton::cfg
#endif
