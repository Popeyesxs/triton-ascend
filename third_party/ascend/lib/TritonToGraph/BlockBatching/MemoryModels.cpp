// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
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
// Scope both queries to one address and element width. A shared subexpression
// can have different remaining depth on different paths.
struct PointerMatcher {
  using Key = std::pair<Value, unsigned>;
  using Plan = std::optional<BatchPointerPlan>;
  explicit PointerMatcher(unsigned bytes)
      : requiredBits(llvm::Log2_32(bytes)) {}
  const unsigned requiredBits;
  llvm::DenseMap<Key, unsigned> alignment;
  llvm::DenseMap<Key, Plan> roots;

  template <class T, class Compute>
  T query(llvm::DenseMap<Key, T> &cache, Value value, unsigned depth,
          Compute compute) {
    auto *op = value.getDefiningOp();
    if (!op || depth > 32)
      return {};
    if (value.hasOneUse())
      return compute(op);
    Key key{value, depth};
    if (auto it = cache.find(key); it != cache.end())
      return it->second;
    // Recursive calls can reallocate the table. Cache failures as well.
    return cache.try_emplace(key, compute(op)).first->second;
  }

  unsigned zeroBits(Value value, unsigned depth = 0) {
    return query(alignment, value, depth, [&](Operation *op) -> unsigned {
      APInt literal;
      if (isa<arith::ConstantOp>(op) &&
          matchPattern(op, m_ConstantInt(&literal)))
        return literal.countTrailingZeros();
      if (auto splat = dyn_cast<triton::SplatOp>(op))
        return zeroBits(splat.getSrc(), depth + 1);
      if (isa<arith::MulIOp, arith::AddIOp, arith::SubIOp>(op)) {
        unsigned a = zeroBits(op->getOperand(0), depth + 1);
        unsigned b = zeroBits(op->getOperand(1), depth + 1);
        return isa<arith::MulIOp>(op) ? std::min(64u, a + b) : std::min(a, b);
      }
      if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(op))
        return std::min(
            getElementTypeOrSelf(value.getType()).getIntOrFloatBitWidth(),
            zeroBits(op->getOperand(0), depth + 1));
      return 0;
    });
  }

  Plan match(Value value, unsigned depth = 0) {
    return query(roots, value, depth, [&](Operation *op) -> Plan {
      if (auto cast = dyn_cast<triton::PtrToIntOp>(op))
        return BatchPointerPlan{cast.getSrc(), {}};
      if (auto splat = dyn_cast<triton::SplatOp>(op))
        return match(splat.getSrc(), depth + 1);
      if (!isa<arith::AddIOp, arith::SubIOp>(op) ||
          op->getOperand(0) == op->getOperand(1))
        return {};
      auto lhs = match(op->getOperand(0), depth + 1);
      auto rhs = match(op->getOperand(1), depth + 1);
      bool subtract = isa<arith::SubIOp>(op);
      if (lhs.has_value() == rhs.has_value() || (rhs && subtract))
        return {};
      Value delta = op->getOperand(lhs ? 1 : 0);
      if (zeroBits(delta) < requiredBits)
        return {};
      auto &base = lhs ? lhs : rhs;
      base->byteOffsets.emplace_back(delta, subtract);
      return std::move(base);
    });
  }
};
} // namespace
std::optional<BatchPointerPlan> getBatchPointerPlan(Value address,
                                                    unsigned bytes) {
  if (bytes != 2 && bytes != 4 && bytes != 8)
    return std::nullopt;
  return PointerMatcher(bytes).match(address);
}
} // namespace mlir::triton::cfg
