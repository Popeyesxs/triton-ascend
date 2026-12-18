// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::triton::cfg {
BatchMemoryObservation observeBatchMemory(ModuleOp module) {
  BatchMemoryObservation result;
  auto owner = module->getAttrOfType<StringAttr>("hacc.block_mapping_owner");
  if (!owner || owner.getValue() != "block_batching")
    return result;

  auto isHelper = [](StringRef name, StringRef base) {
    return name.consume_front(base) &&
           (name.empty() ||
            (name.consume_front("_") && !name.empty() &&
             name.find_first_not_of("0123456789") == StringRef::npos));
  };
  // A dynamic outer prefix with complete, densely packed inner dimensions
  // lowers to a variable-length 1D transfer. A padded row, strided element
  // or dynamic inner dimension does not establish this property.
  auto isDynamicContiguous = [](Type type) {
    auto memref = dyn_cast<MemRefType>(type);
    if (!memref || memref.getRank() == 0 || !memref.isDynamicDim(0))
      return false;
    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(memref.getStridesAndOffset(strides, offset)))
      return false;
    int64_t expected = 1;
    for (int64_t dim = memref.getRank() - 1; dim > 0; --dim) {
      int64_t size = memref.getDimSize(dim);
      if (strides[dim] != expected || size <= 0 ||
          llvm::MulOverflow(expected, size, expected))
        return false;
    }
    return strides.front() == expected;
  };

  module.walk([&](Operation *op) {
    if (auto call = dyn_cast<func::CallOp>(op)) {
      result.indirectLoads +=
          isHelper(call.getCallee(), "triton_indirect_load");
      result.indirectStores +=
          isHelper(call.getCallee(), "triton_indirect_store");
    } else if (auto copy = dyn_cast<memref::CopyOp>(op)) {
      ++result.copies;
      result.dynamicContiguousCopy |=
          isDynamicContiguous(copy.getSource().getType()) &&
          isDynamicContiguous(copy.getTarget().getType());
    } else if (auto store =
                   dyn_cast<bufferization::MaterializeInDestinationOp>(op))
      result.dynamicContiguousCopy |=
          isDynamicContiguous(store.getDest().getType());
    else if (isa<linalg::TransposeOp>(op))
      ++result.transposes;
  });
  return result;
}

bool hasBatchDynamicContiguousCopy(ModuleOp module) {
  return observeBatchMemory(module).dynamicContiguousCopy;
}
} // namespace mlir::triton::cfg
