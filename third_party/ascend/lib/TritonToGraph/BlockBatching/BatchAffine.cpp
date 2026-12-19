// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include <utility>
namespace mlir::triton::cfg {
namespace {
using E = ArrayAttr;
} // namespace
std::optional<BatchAffineForm>
BatchAffineForm::fromExpr(E e, unsigned &budget, ArrayRef<StringLiteral> leaves,
                          Profile profile, int axis) {
  if (!e || !budget)
    return std::nullopt;
  --budget;
  const bool parameter = profile == Profile::Parameter;
  if (guard::op(e) == "const" || llvm::is_contained(leaves, guard::op(e))) {
    BatchAffineForm form;
    if (guard::op(e) == "const") {
      form.offset.constant = guard::number(e);
    } else if (parameter && guard::op(e) == "arg") {
      if (static_cast<unsigned>(guard::number(e, 2)) != 32 &&
          static_cast<unsigned>(guard::number(e, 2)) != 64)
        return std::nullopt;
      form.offset.parameters[{guard::op(e), guard::number(e),
                              static_cast<unsigned>(guard::number(e, 2))}] = 1;
    } else {
      // Quotients and remainders must be uniform on the selected axis.
      int64_t divisor = 0;
      if (parameter &&
          (guard::op(e) == "pid_div" || guard::op(e) == "pid_rem")) {
        if (guard::number(e) == axis || guard::number(e, 2) <= 0)
          return std::nullopt;
        divisor = guard::number(e, 2);
      }
      form.terms[{guard::op(e), guard::number(e), divisor}].constant = 1;
    }
    return form;
  }
  if (guard::op(e) == "extsi")
    return fromExpr(guard::input(e), budget, leaves, profile, axis);
  if (guard::op(e) != "addi" && guard::op(e) != "subi" &&
      guard::op(e) != "muli")
    return std::nullopt;
  auto a = fromExpr(guard::input(e), budget, leaves, profile, axis);
  auto b = fromExpr(guard::input(e, 1), budget, leaves, profile, axis);
  if (!a || !b)
    return std::nullopt;
  // Integer proofs count cancelled keys. Parameter proofs cap live terms.
  bool ok = guard::op(e) == "muli"
                ? a->multiply(std::move(*b), parameter)
                : a->addScaled(*b, guard::op(e) == "subi" ? -1 : 1, parameter);
  if (!ok || (parameter && a->terms.size() > 32))
    return std::nullopt;
  return a;
}
} // namespace mlir::triton::cfg
