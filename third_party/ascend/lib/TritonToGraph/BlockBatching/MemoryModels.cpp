// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <utility>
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
namespace {
unsigned zeroBits(Value value, unsigned depth = 0) {
  if (depth > 32)
    return 0;
  Operation *op = value.getDefiningOp();
  if (!op)
    return 0;
  APInt literal;
  if (isa<arith::ConstantOp>(op) && matchPattern(op, m_ConstantInt(&literal)))
    return literal.countTrailingZeros();
  if (auto splat = dyn_cast<triton::SplatOp>(op))
    return zeroBits(splat.getSrc(), depth + 1);
  if (isa<arith::MulIOp, arith::AddIOp, arith::SubIOp>(op)) {
    unsigned a = zeroBits(op->getOperand(0), depth + 1);
    unsigned b = op->getOperand(0) == op->getOperand(1)
                     ? a
                     : zeroBits(op->getOperand(1), depth + 1);
    return isa<arith::MulIOp>(op) ? std::min(64u, a + b) : std::min(a, b);
  }
  if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(op))
    return std::min(
        getElementTypeOrSelf(value.getType()).getIntOrFloatBitWidth(),
        zeroBits(op->getOperand(0), depth + 1));
  return 0;
}
std::optional<BatchPointerPlan> match(Value value, unsigned bytes,
                                      unsigned depth) {
  if (depth > 32)
    return std::nullopt;
  Operation *op = value.getDefiningOp();
  if (!op)
    return std::nullopt;
  if (auto cast = dyn_cast<triton::PtrToIntOp>(op))
    return BatchPointerPlan{cast.getSrc(), {}};
  if (auto splat = dyn_cast<triton::SplatOp>(op))
    return match(splat.getSrc(), bytes, depth + 1);
  if (!isa<arith::AddIOp, arith::SubIOp>(op) ||
      op->getOperand(0) == op->getOperand(1))
    return std::nullopt;
  auto lhs = match(op->getOperand(0), bytes, depth + 1);
  auto rhs = match(op->getOperand(1), bytes, depth + 1);
  if (static_cast<bool>(lhs) == static_cast<bool>(rhs) ||
      (rhs && isa<arith::SubIOp>(op)))
    return std::nullopt;
  bool left = static_cast<bool>(lhs);
  Value delta = op->getOperand(left ? 1 : 0);
  if (zeroBits(delta) < static_cast<unsigned>(llvm::Log2_32(bytes)))
    return std::nullopt;
  auto result = left ? std::move(*lhs) : std::move(*rhs);
  result.byteOffsets.emplace_back(delta, isa<arith::SubIOp>(op));
  return result;
}
} // namespace
std::optional<BatchPointerPlan> getBatchPointerPlan(Value address,
                                                    unsigned bytes) {
  if (bytes != 2 && bytes != 4 && bytes != 8)
    return std::nullopt;
  return match(address, bytes, 0);
}
} // namespace mlir::triton::cfg
