// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include <utility>
namespace mlir::triton::cfg {
namespace {
using E = BatchExprRef;
using K = BatchExpr;
} // namespace
std::optional<BatchAffineForm>
BatchAffineForm::fromExpr(const E &e, unsigned &budget, BatchLeafMask leaves,
                          Profile profile, int axis) {
  if (!e || !budget)
    return std::nullopt;
  --budget;
  const bool parameter = profile == Profile::Parameter;
  if (e->kind == K::Constant || (leaves & batchLeaf(e->kind))) {
    BatchAffineForm form;
    if (e->kind == K::Constant) {
      form.offset.constant = e->value;
    } else if (parameter && e->kind == K::Argument) {
      if (e->bits != 32 && e->bits != 64)
        return std::nullopt;
      form.offset.parameters[{e->kind, e->value, e->bits}] = 1;
    } else {
      // Quotients and remainders must be uniform on the selected axis.
      int64_t divisor = 0;
      if (parameter &&
          (e->kind == K::ProgramQuotient || e->kind == K::ProgramRemainder)) {
        if (e->value == axis || e->extent <= 0)
          return std::nullopt;
        divisor = e->extent;
      }
      form.terms[{e->kind, e->value, divisor}].constant = 1;
    }
    return form;
  }
  if (e->kind == K::ExtSI)
    return fromExpr(e->lhs, budget, leaves, profile, axis);
  if (e->kind != K::Add && e->kind != K::Sub && e->kind != K::Mul)
    return std::nullopt;
  auto a = fromExpr(e->lhs, budget, leaves, profile, axis);
  auto b = fromExpr(e->rhs, budget, leaves, profile, axis);
  if (!a || !b)
    return std::nullopt;
  // Integer proofs count cancelled keys. Parameter proofs cap live terms.
  bool ok = e->kind == K::Mul
                ? a->multiply(std::move(*b), parameter)
                : a->addScaled(*b, e->kind == K::Sub ? -1 : 1, parameter);
  if (!ok || (parameter && a->terms.size() > 32))
    return std::nullopt;
  return a;
}
bool batchExprEquivalent(const BatchExprRef &a, const BatchExprRef &b) {
  // Bounds often share subtrees, such as the same SSA value at both segment
  // ends. Compare pointers first for a fast path and to traverse shared DAG
  // structure instead of repeatedly expanding it into a tree.
  if (a == b)
    return true;
  if (!a || !b)
    return false;
  return a->kind == b->kind && a->bits == b->bits && a->value == b->value &&
         a->extent == b->extent && a->rangeOrigin == b->rangeOrigin &&
         batchExprEquivalent(a->lhs, b->lhs) &&
         batchExprEquivalent(a->rhs, b->rhs);
}
} // namespace mlir::triton::cfg
