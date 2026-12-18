// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchLoopTransform.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"

namespace mlir::triton::cfg {
LogicalResult groupBatchLoopIterations(scf::ForOp loop, int64_t factor) {
  // Recheck the actual IR immediately before the upstream utility, which
  // performs host arithmetic for static bounds. Keep direct callers safe too.
  BatchLoopFact fact;
  auto type = dyn_cast<IntegerType>(loop.getInductionVar().getType());
  fact.bits = type ? type.getWidth() : 64;
  auto bound = [&](Value value) -> BatchExprRef {
    llvm::APInt constant;
    if (!matchPattern(value, m_ConstantInt(&constant)))
      return BatchExpr::leaf(BatchExpr::Argument, 0, fact.bits);
    if (!constant.isSignedIntN(64))
      return {};
    return BatchExpr::leaf(BatchExpr::Constant, constant.getSExtValue(),
                           fact.bits);
  };
  fact.lower = bound(loop.getLowerBound());
  fact.upper = bound(loop.getUpperBound());
  fact.step = bound(loop.getStep());
  if (!fact.lower || !fact.upper || !fact.step ||
      batchLoopIterationArithmetic(fact, factor) == BatchLoopArithmetic::Unsafe)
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
namespace {
// Share completed probes across both bounds. Zero denotes a PID dependency or
// possible region capture. Charge the expanded tree size on each use, since
// the probe budget counts repeated operands even when the DAG is shared.
struct BoundDependencies {
  explicit BoundDependencies(Value id) : programId(id) {}
  Value programId;
  llvm::SmallDenseMap<Value, unsigned, 8> costs;

  unsigned cost(Value value, unsigned limit) {
    if (value == programId)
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
      unsigned child = cost(operand, limit - size);
      if (!child)
        return costs[value] = 0;
      size += child;
      if (size > limit)
        return size; // A partial count is not a reusable proof.
    }
    return costs[value] = size;
  }
};
} // namespace

BatchResult<std::array<Value, 3>>
retileBatchLoopBounds(OpBuilder &builder, scf::ForOp loop,
                      const BatchLogicalAxis &axis, Value programId,
                      Value foldedProgramId, BatchValueRemap remap) {
  using Result = BatchResult<std::array<Value, 3>>;
  auto decline = [] {
    return Result::decline({"LOOP_RETILING_FAILED", "retile", {}, {}, {}, {}});
  };
  (void)axis;
  if (!programId || !foldedProgramId ||
      programId.getType() != foldedProgramId.getType())
    return decline();

  BoundDependencies dependencies(programId);
  unsigned budget = 256;
  auto substitute = [&](auto &self, Value value) -> Value {
    if (value == programId)
      return foldedProgramId;
    if (!budget)
      return {};
    --budget;
    unsigned cost = dependencies.cost(value, budget);
    if (cost && cost <= budget)
      return remap(value);
    Operation *op = value.getDefiningOp();
    if (!op)
      return remap(value);
    if (op->getNumRegions())
      return {}; // A region can capture the PID without listing it.
    SmallVector<Value> operands;
    bool changed = false;
    for (Value operand : op->getOperands()) {
      Value rebuilt = self(self, operand);
      if (!rebuilt)
        return {};
      changed |= rebuilt != operand;
      operands.push_back(rebuilt);
    }
    if (!changed)
      return remap(value);
    // Cloning a load would change its access multiplicity.
    if (!isMemoryEffectFree(op))
      return {};
    Operation *clone = builder.clone(*op);
    clone->setOperands(operands);
    return clone->getResult(cast<OpResult>(value).getResultNumber());
  };
  Value lower = substitute(substitute, loop.getLowerBound());
  Value upper = substitute(substitute, loop.getUpperBound());
  // Retain the original grid stride G*R even after folding F programs.
  Value step = remap(loop.getStep());
  if (!lower || !upper || !step)
    return decline();
  return Result::success({lower, upper, step});
}

} // namespace mlir::triton::cfg
