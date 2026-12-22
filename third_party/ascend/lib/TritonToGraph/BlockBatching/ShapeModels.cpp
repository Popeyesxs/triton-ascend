// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/ShapeModels.h"
#include "TritonToGraph/Transforms/BlockValueBuilder.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::triton::cfg {
Value broadcastBatchValue(graph::BlockValueBuilder &builder, Location loc,
                          Value value, RankedTensorType target,
                          unsigned firstAxis) {
  auto tensor = dyn_cast<RankedTensorType>(value.getType());
  if (!tensor)
    return builder.make<triton::SplatOp>(loc, target, value);
  for (unsigned dim = 0; dim < target.getRank(); ++dim)
    if (dim < firstAxis || dim >= firstAxis + tensor.getRank())
      value = builder.make<triton::ExpandDimsOp>(loc, value, dim);
  return value.getType() == target
             ? value
             : builder.make<triton::BroadcastOp>(loc, target, value);
}

int64_t batchTileElements(RankedTensorType tile) {
  if (tile.getEncoding())
    return 0;
  int64_t count = 1;
  for (int64_t extent : tile.getShape()) {
    // Reject dynamic and zero extents before multiplying untrusted dimensions.
    if (extent <= 0 || extent > kMaxBatchTileElements / count)
      return 0;
    count *= extent;
  }
  return count;
}

Operation *cloneBatchLeaf(OpBuilder &builder, Operation *op,
                          ValueRange operands, Type resultType) {
  assert(!op->getNumRegions() && !op->getNumSuccessors() &&
         op->getNumOperands() == operands.size() &&
         op->getNumResults() == (resultType ? 1u : 0u));
  Operation *copy = builder.cloneWithoutRegions(*op);
  copy->setOperands(operands);
  if (resultType)
    copy->getResult(0).setType(resultType);
  return copy;
}

Operation *cloneWithLaneAxis(Operation *op, TypeRange results,
                             IRMapping &operands, IRRewriter &rewriter) {
  if (isa<triton::UnsplatOp>(op))
    return rewriter
        .create<triton::ReshapeOp>(op->getLoc(), results.front(),
                                   operands.lookup(op->getOperand(0)))
        .getOperation();
  Operation *result = rewriter.clone(*op, operands);
  for (auto [value, type] : llvm::zip_equal(result->getResults(), results))
    value.setType(type);
  if (auto axis = op->getAttrOfType<IntegerAttr>("axis"))
    result->setAttr("axis", rewriter.getI32IntegerAttr(axis.getInt() + 1));
  if (auto order = op->getAttrOfType<DenseI32ArrayAttr>("order")) {
    SmallVector<int32_t> mapped{0};
    for (int32_t axis : order.asArrayRef())
      mapped.push_back(axis + 1);
    result->setAttr("order", rewriter.getDenseI32ArrayAttr(mapped));
  }
  return result;
}
} // namespace mlir::triton::cfg
