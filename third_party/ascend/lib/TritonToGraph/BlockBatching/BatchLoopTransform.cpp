// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchLoopTransform.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::triton::cfg {
LogicalResult groupBatchLoopIterations(scf::ForOp loop, int64_t factor) {
  // Recheck the actual IR immediately before the upstream utility, which
  // performs host arithmetic for static bounds. Keep direct callers safe too.
  auto type = dyn_cast<IntegerType>(loop.getInductionVar().getType());
  unsigned bits = type ? type.getWidth() : 64;
  if (bits > 64)
    return failure();
  BatchLoopConstants bounds{bits, getConstantIntValue(loop.getLowerBound()),
                            getConstantIntValue(loop.getUpperBound()),
                            getConstantIntValue(loop.getStep())};
  if (bounds.checkGrouping(factor).first == BatchLoopArithmetic::Unsafe)
    return failure();
  MLIRContext *context = loop.getContext();
  auto grouped = loopUnrollByFactor(loop, factor);
  if (failed(grouped))
    return failure();
  // Match the existing Triton loop-unroll epilogue contract.
  if (grouped->epilogueLoopOp)
    (*grouped->epilogueLoopOp)
        ->setAttr("tt.num_stages",
                  IntegerAttr::get(IntegerType::get(context, 32), 1));
  return success();
}
BatchResult<std::array<Value, 3>>
retileBatchLoopBounds(OpBuilder &builder, scf::ForOp loop,
                      const BatchLogicalAxis &axis, Value programId,
                      Value foldedProgramId, BatchValueRemap remap) {
  return retileBatchLoopBounds(builder, loop, axis, programId, foldedProgramId,
                               remap, {}, nullptr);
}

BatchResult<std::array<Value, 3>> retileBatchLoopBounds(
    OpBuilder &builder, scf::ForOp loop, const BatchLogicalAxis &axis,
    Value programId, Value foldedProgramId, BatchValueRemap remap,
    llvm::function_ref<bool(Value)> equivalent, Value *blockedSpacing) {
  using Result = BatchResult<std::array<Value, 3>>;
  auto decline = [] {
    return Result::decline({"LOOP_RETILING_FAILED", "retile", {}, {}, {}, {}});
  };
  if (!programId || !foldedProgramId ||
      programId.getType() != foldedProgramId.getType())
    return decline();

  auto isProgram = [&](Value v) {
    return v == programId || (equivalent && equivalent(v));
  };
  // Zero denotes a program-dependent operand or potential region capture.
  llvm::SmallDenseMap<Value, unsigned, 8> costs;

  auto probe = [&](auto &self, Value value, unsigned limit) -> unsigned {
    if (isProgram(value))
      return 0;
    if (!limit)
      return 1; // Any non-PID value exceeds the remaining budget.
    if (auto found = costs.find(value); found != costs.end())
      return found->second;
    Operation *op = value.getDefiningOp();
    if (!op)
      return 1;
    if (op->getNumRegions())
      return 0;
    unsigned size = 1;
    for (Value operand : op->getOperands()) {
      unsigned child = self(self, operand, limit - size);
      if (!child)
        return costs[value] = 0;
      size += child;
      if (size > limit)
        return size; // A partial count is not a reusable proof.
    }
    return costs[value] = size;
  };
  // Charge each expanded use, but clone each dependent operation only once
  // per substitution. The collected order is topological for both bounds.
  IRMapping mapping;
  SmallVector<Value> queries;
  llvm::SmallSetVector<Operation *, 8> dependent;
  unsigned budget = 256;
  auto collect = [&](auto &self, Value value) -> bool {
    if (isProgram(value)) {
      queries.push_back(value);
      return value.getType() == programId.getType();
    }
    if (!budget)
      return false;
    --budget;
    unsigned cost = probe(probe, value, budget);
    Operation *op = value.getDefiningOp();
    if (!op || (cost && cost <= budget)) {
      Value mapped = remap(value);
      if (mapped)
        mapping.map(value, mapped);
      return static_cast<bool>(mapped);
    }
    if (op->getNumRegions() || !isPure(op))
      return false;
    for (Value operand : op->getOperands())
      if (!self(self, operand))
        return false;
    dependent.insert(op);
    return true;
  };
  auto rebuild = [&](Value replacement) {
    for (Value query : queries)
      mapping.map(query, replacement);
    for (Operation *op : dependent)
      builder.cloneWithoutRegions(*op, mapping);
    return mapping.lookup(loop.getLowerBound());
  };
  Value start = loop.getLowerBound();
  if (!collect(collect, start))
    return decline();
  auto spacing = [&]() -> Value {
    // Use the collected query (including equivalent IDs) and its remapped
    // literal. Charge the same expansion budget as the general substitution.
    if (queries.size() == 1) {
      Value width;
      auto pid = matchers::m_Val(queries.front());
      auto operand = matchers::m_Any(&width);
      llvm::APInt n;
      if ((matchPattern(start, m_Op<arith::MulIOp>(pid, operand)) ||
           matchPattern(start, m_Op<arith::MulIOp>(operand, pid))) &&
          matchPattern(width, m_ConstantInt(&n)) && n.isStrictlyPositive())
        return mapping.lookup(width);
    }
    auto at = [&](int64_t p) {
      return rebuild(builder.create<arith::ConstantOp>(
          loop.getLoc(), builder.getIntegerAttr(programId.getType(), p)));
    };
    Value zero = at(0), one = at(1);
    return builder.create<arith::SubIOp>(loop.getLoc(), one, zero);
  };
  if (blockedSpacing && axis.distribution == BatchLogicalAxis::Blocked)
    *blockedSpacing = spacing();
  if (!collect(collect, loop.getUpperBound()))
    return decline();
  Value step = remap(loop.getStep());
  if (!step)
    return decline();
  Value lower = rebuild(foldedProgramId);
  return Result::success({lower, mapping.lookup(loop.getUpperBound()), step});
}

} // namespace mlir::triton::cfg
