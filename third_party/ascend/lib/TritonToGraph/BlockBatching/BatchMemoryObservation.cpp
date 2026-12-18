// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::triton::cfg {
BatchMemoryObservation observeBatchMemory(ModuleOp module, bool clearOwner) {
  BatchMemoryObservation result;
  auto owner = module->getAttrOfType<StringAttr>("hacc.block_mapping_owner");
  if (!owner || owner.getValue() != "block_batching")
    return result;
  result.owned = true;

  // A dynamic outer prefix with complete, densely packed inner dimensions
  // lowers to a variable-length 1D transfer. A padded row, strided element
  // or dynamic inner dimension does not establish this property.
  auto isDynamicContiguous = [](Value value) {
    auto memref = dyn_cast<MemRefType>(value.getType());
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
      StringRef name = call.getCallee();
      auto [base, suffix] = name.rsplit('_');
      if (!suffix.empty() &&
          suffix.find_first_not_of("0123456789") == StringRef::npos)
        name = base;
      result.indirectLoads += name == "triton_indirect_load";
      result.indirectStores += name == "triton_indirect_store";
    } else if (auto copy = dyn_cast<memref::CopyOp>(op)) {
      ++result.copies;
      result.dynamicContiguousCopy |= isDynamicContiguous(copy.getSource()) &&
                                      isDynamicContiguous(copy.getTarget());
    } else if (auto store =
                   dyn_cast<bufferization::MaterializeInDestinationOp>(op))
      result.dynamicContiguousCopy |= isDynamicContiguous(store.getDest());
    else if (isa<linalg::TransposeOp>(op))
      ++result.transposes;
    if (clearOwner) {
      op->removeAttr("hacc.block_mapping_owner");
      op->removeAttr("hacc.batch_effect_order_verified");
    }
  });
  return result;
}

bool hasBatchDynamicContiguousCopy(ModuleOp module) {
  return observeBatchMemory(module).dynamicContiguousCopy;
}
} // namespace mlir::triton::cfg
