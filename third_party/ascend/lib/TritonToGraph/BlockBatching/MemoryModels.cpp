// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
namespace mlir::triton::cfg {
Value castBatchAddressI64(OpBuilder &builder, Location loc, Value value) {
  if (!value)
    return {};
  if (value.getType().isIndex())
    return builder.create<arith::IndexCastOp>(loc, builder.getI64Type(), value);
  auto integer = dyn_cast<IntegerType>(value.getType());
  if (!integer || integer.getWidth() > 64)
    return {};
  if (integer.getWidth() == 64)
    return value;
  return builder.create<arith::ExtSIOp>(loc, builder.getI64Type(), value);
}

unsigned batchElementBytes(Value pointer, bool normalizedBool) {
  auto type = dyn_cast<triton::PointerType>(getElementTypeOrSelf(pointer));
  if (!type || !type.getPointeeType().isIntOrFloat())
    return 0;
  unsigned n = triton::getPointeeBitWidth(type);
  if (n == 1 && normalizedBool)
    return 1;
  return n == 8 || n == 16 || n == 32 || n == 64 ? n / 8 : 0;
}

bool isBatchBoolToByteCast(Operation *op) {
  auto cast = dyn_cast_or_null<triton::BitcastOp>(op);
  if (!cast)
    return false;
  auto source = dyn_cast<triton::PointerType>(
      getElementTypeOrSelf(cast.getSrc().getType()));
  auto result =
      dyn_cast<triton::PointerType>(getElementTypeOrSelf(cast.getType()));
  return source && result && source.getAddressSpace() == 1 &&
         result.getAddressSpace() == 1 &&
         source.getPointeeType().isInteger(1) &&
         result.getPointeeType().isInteger(8);
}
bool isBatchNormalizedBoolLoad(Operation *op) {
  auto load = dyn_cast_or_null<triton::LoadOp>(op);
  if (!load)
    return false;
  auto marker = load->getAttrOfType<BoolAttr>("was_bool_to_int8");
  return marker && marker.getValue() &&
         isBatchBoolToByteCast(load.getPtr().getDefiningOp());
}
} // namespace mlir::triton::cfg
