// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchExpr.h"

namespace mlir::triton::cfg {
uint32_t BatchExpr::collectKinds() const {
  static_assert(MaxSI < 32);
  uint32_t own = bit(kind);
  bool binary = own & mask<Add, Sub, Mul, And, SLT, ULT, EQ, MinSI, MaxSI>;
  bool unary = own & mask<ExtSI, ExtUI, Trunc>;
  if (bool(lhs) != (unary || binary) || bool(rhs) != binary)
    own |= bit(Unknown);
  return own | (lhs ? lhs->kinds : 0) | (rhs ? rhs->kinds : 0);
}

bool BatchExpr::contains(const BatchExprRef &e, Kind kind, int64_t id) {
  if (!e || kind > MaxSI || !(e->kinds & bit(kind)))
    return false;
  return id < 0 || !e->allOf(bit(kind), [id](int64_t n) { return n != id; });
}
BatchExprRef BatchExpr::leaf(Kind kind, int64_t value, unsigned bits,
                             int64_t extent) {
  return std::make_shared<BatchExpr>(
      BatchExpr{kind, bits, value, extent, {}, {}});
}
BatchExprRef BatchExpr::node(Kind kind, unsigned bits, BatchExprRef lhs,
                             BatchExprRef rhs, unsigned sourceBits) {
  return std::make_shared<BatchExpr>(
      BatchExpr{kind, bits, 0, sourceBits, std::move(lhs), std::move(rhs)});
}
BatchExprRef BatchExpr::range(BatchExprRef start, BatchExprRef projection) {
  return std::make_shared<BatchExpr>(
      BatchExpr{Add, 32, 0, 0, std::move(start), std::move(projection), true});
}
} // namespace mlir::triton::cfg
