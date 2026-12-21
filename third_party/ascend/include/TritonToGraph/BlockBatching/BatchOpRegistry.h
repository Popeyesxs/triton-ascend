// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_OP_REGISTRY_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_OP_REGISTRY_H

#include "mlir/IR/Operation.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include <cstdint>

namespace mlir::triton::cfg {
inline constexpr unsigned kBatchImplementationVersion = 65;
enum class BatchModel : uint8_t {
  Domain,
  Constant,
  Elementwise,
  Shape,
  Memory,
  Reduction,
  Scan,
  ControlFlow,
  IndexCast,
  Dot,
  Structural,
  Deferred,
  Rejected
};
enum class BatchAttributePolicy : uint8_t {
  None,
  Constant,
  Axis,
  Range,
  Memory,
  Rounding,
  Clamp,
  Compare,
  Overflow,
  FastMath,
  Reshape,
  Transpose,
  Scan,
  External,
  Dot
};
enum class BatchInactivePolicy : uint8_t {
  Preserve,
  IEEE,
  Zero,
  Positive,
  Divide,
  Shift,
  FloatToInt
};
struct BatchOpDescriptor {
  llvm::StringLiteral name;
  char specLevel;
  BatchModel model;
  BatchAttributePolicy attributes;
  BatchInactivePolicy inactiveInputs;
  bool implemented;
  // The public catalog uses the original spellings, without indexing a
  // second table by the underlying values of these enums.
  const char *modelName, *attributePolicyName, *inactivePolicyName;
};

llvm::ArrayRef<BatchOpDescriptor> getBatchOpRegistry();
const BatchOpDescriptor *lookupBatchOp(llvm::StringRef name);
LogicalResult verifyBatchAttributes(Operation *op,
                                    const BatchOpDescriptor &descriptor);
} // namespace mlir::triton::cfg
#endif
