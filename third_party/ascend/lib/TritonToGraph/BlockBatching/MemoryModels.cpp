// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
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
  unsigned n = type.getPointeeType().getIntOrFloatBitWidth();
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
unsigned BatchPointerPlan::elementBytes(Type result) const {
  auto pointer = dyn_cast<triton::PointerType>(getElementTypeOrSelf(result));
  if (!base || !lowerable || !pointer || pointer != getElementTypeOrSelf(base))
    return 0;
  unsigned bytes = pointer.getPointeeType().getIntOrFloatBitWidth() / 8;
  if (bytes != 2 && bytes != 4 && bytes != 8)
    return 0;
  llvm::DenseMap<std::pair<Value, unsigned>, unsigned> alignment;
  auto zeroBits = [&](auto &&self, Value value, unsigned depth) -> unsigned {
    auto *op = value.getDefiningOp();
    if (!op || depth > 32)
      return 0;
    auto key = std::make_pair(value, depth);
    if (auto it = alignment.find(key); it != alignment.end())
      return it->second;
    unsigned bits = 0;
    APInt literal;
    auto child = [&](unsigned i) {
      return self(self, op->getOperand(i), depth + 1);
    };
    if (isa<arith::ConstantOp>(op) && matchPattern(op, m_ConstantInt(&literal)))
      bits = literal.countTrailingZeros();
    else if (isa<triton::SplatOp>(op))
      bits = child(0);
    else if (isa<arith::MulIOp>(op))
      bits = std::min(64u, child(0) + child(1));
    else if (isa<arith::AddIOp, arith::SubIOp>(op))
      bits = std::min(child(0), child(1));
    else if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(op))
      bits = std::min(getElementTypeOrSelf(value).getIntOrFloatBitWidth(),
                      child(0));
    if (!value.hasOneUse())
      alignment[key] = bits;
    return bits;
  };
  for (auto step : byteOffsets)
    if (zeroBits(zeroBits, step.first, 0) < llvm::Log2_32(bytes))
      return 0;
  return bytes;
}
} // namespace mlir::triton::cfg
