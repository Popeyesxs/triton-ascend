// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/ElementwiseModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::triton::cfg {
namespace {
bool hasSafeConstantPowExponent(triton::ExternElementwiseOp call) {
  auto constant = call.getOperand(1).getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return false;
  auto value = dyn_cast<DenseFPElementsAttr>(constant.getValue());
  if (!value || !value.isSplat())
    return false;
  double exponent = value.getSplatValue<APFloat>().convertToDouble();
  // SIMT pow casts abs(exponent) to signed i32. Both endpoints are
  // excluded: abs(INT32_MIN) is not representable. NaN/Inf fail the same
  // comparisons. Keep the original literal; do not rewrite pow's math.
  return exponent > -2147483648.0 && exponent < 2147483648.0;
}

enum class InactiveFill { Preserve, Zero, One };

InactiveFill inactiveFill(Operation *op, const BatchOpDescriptor &descriptor,
                          unsigned operand) {
  auto policy = descriptor.inactiveInputs;
  if (policy == BatchInactivePolicy::Preserve ||
      policy == BatchInactivePolicy::IEEE)
    return InactiveFill::Preserve;
  // The registered f32 tanh entry lowers to floating min/max, exp and div.
  // None has immediate integer UB on an inactive lane, including NaN/Inf.
  // pow's base also enters only floating arithmetic or bit reinterpretation;
  // its exponent retains sanitization unless its literal is cast-safe.
  // Unknown external signatures retain the conservative descriptor policy.
  if (auto call = dyn_cast<triton::ExternElementwiseOp>(op))
    if ((call.getSymbol() == "__hmf_tanhf" ||
         (call.getSymbol() == "__hmf_pow_fp32" &&
          (operand == 0 || hasSafeConstantPowExponent(call)))) &&
        call.getPure() && call.getLibname().empty() &&
        call.getLibpath().empty())
      return InactiveFill::Preserve;
  if (policy == BatchInactivePolicy::Positive ||
      (policy == BatchInactivePolicy::Divide && operand == 1))
    return InactiveFill::One;
  return InactiveFill::Zero;
}
} // namespace

bool needsBatchActiveMask(Operation *op, const BatchOpDescriptor &descriptor) {
  return llvm::any_of(op->getOpOperands(), [&](OpOperand &operand) {
    return inactiveFill(op, descriptor, operand.getOperandNumber()) !=
           InactiveFill::Preserve;
  });
}

FailureOr<Operation *>
rewriteBatchElementwise(Operation *op, const BatchOpDescriptor &descriptor,
                        MutableArrayRef<Value> operands,
                        RankedTensorType resultType, Value activeMask,
                        IRRewriter &rewriter) {
  Location loc = op->getLoc();
  for (auto [index, operand] : llvm::enumerate(operands)) {
    auto fill = inactiveFill(op, descriptor, index);
    if (fill == InactiveFill::Preserve)
      continue;
    if (!activeMask)
      return failure();
    // Selecting the result is too late for division, shifts and FP-to-int.
    Type type = operand.getType();
    auto value = fill == InactiveFill::One ? rewriter.getOneAttr(type)
                                           : rewriter.getZeroAttr(type);
    Value safe = rewriter.create<arith::ConstantOp>(loc, value);
    auto select =
        rewriter.create<arith::SelectOp>(loc, activeMask, operand, safe);
    select->setAttr(kBatchSafeInputAttr, rewriter.getUnitAttr());
    operands[index] = select;
  }
  if (isa<arith::CeilDivUIOp>(op)) {
    // q + (r != 0) is exact throughout the original unsigned domain. It
    // cannot overflow: b == 1 implies r == 0; b > 1 leaves room for +1.
    Value quotient =
        rewriter.create<arith::DivUIOp>(loc, operands[0], operands[1]);
    Value remainder =
        rewriter.create<arith::RemUIOp>(loc, operands[0], operands[1]);
    Value zeros = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getZeroAttr(resultType));
    Value nonzero = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ne, remainder, zeros);
    Value increment = rewriter.create<arith::ExtUIOp>(loc, resultType, nonzero);
    return rewriter.create<arith::AddIOp>(loc, quotient, increment)
        .getOperation();
  }
  // Preserve the existing last binding for repeated SSA operands, including
  // slots with different safe inputs. ceildivui above uses each slot directly.
  IRMapping mapping;
  mapping.map(op->getOperands(), operands);
  Operation *result = rewriter.cloneWithoutRegions(*op, mapping);
  result->getResult(0).setType(resultType);
  return result;
}
} // namespace mlir::triton::cfg
