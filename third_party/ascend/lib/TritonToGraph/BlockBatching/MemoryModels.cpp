// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
namespace mlir::triton::cfg {
Value castBatchAddressI64(OpBuilder &builder, Location loc, Value value) {
  if (!value || !(value.getType().isIndex() ||
                  (isa<IntegerType>(value.getType()) &&
                   value.getType().getIntOrFloatBitWidth() <= 64)))
    return {};
  return convertScalarToDtype(builder, loc, value, builder.getI64Type(), false);
}

BatchMemoryAccess batchMemoryAccess(Operation *op) {
  auto load = dyn_cast<triton::LoadOp>(op);
  auto read = [&](auto access) -> BatchMemoryAccess {
    return {access.getPtr(),
            access.getMask(),
            load ? load.getOther() : Value{},
            !load,
            load && load.getIsVolatile(),
            !access.getBoundaryCheck().empty() || (load && load.getPadding()),
            static_cast<int64_t>(access.getCache()),
            static_cast<int64_t>(access.getEvict())};
  };
  return load ? read(load) : read(cast<triton::StoreOp>(op));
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
Value batchBoolLoadSource(Operation *op) {
  auto load = dyn_cast_or_null<triton::LoadOp>(op);
  auto marker =
      load ? load->getAttrOfType<BoolAttr>("was_bool_to_int8") : BoolAttr{};
  if (!marker || !marker.getValue())
    return {};
  auto *cast = load.getPtr().getDefiningOp();
  return isBatchBoolToByteCast(cast) ? cast->getOperand(0) : Value{};
}
} // namespace mlir::triton::cfg
