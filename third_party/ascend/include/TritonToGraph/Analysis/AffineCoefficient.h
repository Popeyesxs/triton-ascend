// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_ANALYSIS_AFFINE_COEFFICIENT_H
#define TRITON_TO_GRAPH_ANALYSIS_AFFINE_COEFFICIENT_H
#include "mlir/Analysis/FlatLinearValueConstraints.h"
#include "mlir/IR/AffineMap.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::triton::graph {
// Emit the bias followed by one coefficient per dimension. The caller must
// establish linearity in dimensions and symbols separately, and bound all
// intermediate coefficients before constructing an AffineExpr.
template <typename Emit>
LogicalResult extractLinearCoefficients(AffineExpr expr, unsigned dims,
                                        unsigned symbols, Emit emit) {
  if (expr.isPureAffine()) {
    SmallVector<int64_t> row;
    if (failed(getFlattenedAffineExpr(expr, dims, symbols, &row)) ||
        row.size() != dims + symbols + 1)
      return failure();
    emit(0, row.back(), ArrayRef<int64_t>(row).slice(dims, symbols));
    for (unsigned i = 0; i < dims; ++i)
      emit(i + 1, row[i], {});
    return success();
  }
  // For a dynamic pitch d_i*s_j only the coefficient is pure affine.
  // Flatten f(0,s) and f(e_i,s) together, then subtract the common bias.
  auto *ctx = expr.getContext();
  auto zero = getAffineConstantExpr(0, ctx);
  SmallVector<AffineExpr> point(dims, zero), results{expr.replaceDims(point)};
  for (unsigned i = 0; i < dims; ++i) {
    point[i] = getAffineConstantExpr(1, ctx);
    results.push_back(expr.replaceDims(point));
    point[i] = zero;
  }
  if (!llvm::all_of(results, [](AffineExpr e) { return e.isPureAffine(); }))
    return failure();
  std::vector<SmallVector<int64_t, 8>> rows;
  if (failed(getFlattenedAffineExprs(AffineMap::get(0, symbols, results, ctx),
                                     &rows)))
    return failure();
  for (auto [i, row] : llvm::enumerate(rows)) {
    if (row.size() != symbols + 1)
      return failure();
    if (i)
      for (auto [value, bias] : llvm::zip_equal(row, rows.front()))
        if (llvm::SubOverflow(value, bias, value))
          return failure();
    emit(i, row.back(), ArrayRef<int64_t>(row).drop_back());
  }
  return success();
}
} // namespace mlir::triton::graph
#endif
