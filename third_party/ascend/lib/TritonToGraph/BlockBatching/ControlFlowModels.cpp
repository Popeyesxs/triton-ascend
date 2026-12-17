// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/ControlFlowModels.h"
#include "TritonToGraph/Analysis/SCFValueFlow.h"
#include "TritonToGraph/BlockBatching/BatchAnalyzer.h"
#include "TritonToGraph/BlockBatching/ReductionModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/STLExtras.h"
namespace mlir::triton::cfg {
namespace {

// Accept a positive constant step or num_programs times a positive constant.
// The latter covers cyclic loops such as range(pid, N, num_programs): it is
// not constant, but the grid has at least one program. This is deliberately
// limited to those forms, not a general symbolic positivity proof.
bool provenPositiveStep(Value step) {
  if (step.getDefiningOp<triton::GetNumProgramsOp>())
    return true;
  // Sign extension preserves positive values, so inspect its operand.
  // Casting tl.program_id(0) to tl.int64 can wrap all loop bounds in
  // extsi; those wrappers must not prevent a positivity proof.
  if (auto widened = step.getDefiningOp<arith::ExtSIOp>())
    return provenPositiveStep(widened.getIn());
  if (auto product = step.getDefiningOp<arith::MulIOp>())
    return provenPositiveStep(product.getLhs()) &&
           provenPositiveStep(product.getRhs());
  auto constant = step.getDefiningOp<arith::ConstantOp>();
  auto amount =
      constant ? dyn_cast<IntegerAttr>(constant.getValue()) : IntegerAttr{};
  return amount && !amount.getValue().isNegative() &&
         !amount.getValue().isZero();
}

} // namespace
LogicalResult BatchAnalyzer::analyzeVariation(
    int axis, const llvm::DenseSet<Operation *> &replicatedLoads) {
  workspace.beginVariationScope();
  unsigned budget = 8192;
  auto reject = [&](Operation *op, llvm::StringRef why) {
    if (reason.empty()) {
      reason = why.str();
      operation = op;
    }
    return false;
  };
  auto known = [&](Value v, Operation *op) {
    return workspace.known(v) || reject(op, "VALUE_VARIATION_UNKNOWN");
  };
  auto record = [&](Value v, bool varies) {
    workspace.recordVariation(v, varies);
  };
  auto block = [&](auto &&self, Block &body, unsigned depth) -> bool {
    if (depth > 8)
      return reject(body.getParentOp(), "REGION_DEPTH_EXCEEDED");
    for (Operation &op : body) {
      if (!budget--)
        return reject(&op, "ANALYSIS_BUDGET_EXCEEDED");
      for (Value value : op.getOperands())
        if (!known(value, &op))
          return false;
      if (auto branch = dyn_cast<scf::IfOp>(op)) {
        if (workspace.isVarying(branch.getCondition()))
          return reject(&op, "VARYING_CONTROL_CONDITION");
        if (!branch.getThenRegion().hasOneBlock() ||
            (!branch.getElseRegion().empty() &&
             !branch.getElseRegion().hasOneBlock()))
          return reject(&op, "UNSUPPORTED_REGION_SHAPE");
        for (Region &region : branch->getRegions())
          if (!region.empty() && !self(self, region.front(), depth + 1))
            return false;
        if (branch.getNumResults()) {
          for (auto [result, a, b] :
               llvm::zip(branch.getResults(), branch.thenYield().getOperands(),
                         branch.elseYield().getOperands()))
            record(result, workspace.isVarying(a) || workspace.isVarying(b));
        }
        continue;
      }
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (!provenPositiveStep(loop.getStep()))
          return reject(&op, "UNPROVEN_POSITIVE_LOOP_STEP");
        if (loop.getNumRegionIterArgs() > 128)
          return reject(&op, "ANALYSIS_BUDGET_EXCEEDED");
        // A varying bound makes the semantic IV vary. The form and
        // coordinate checks decide whether scalar retiled bounds are legal.
        auto varies = [&](Value v) { return workspace.isVarying(v); };
        record(loop.getInductionVar(), varies(loop.getLowerBound()) ||
                                           varies(loop.getUpperBound()) ||
                                           varies(loop.getStep()));
        if (failed(graph::propagateSCFLoopFlag(
                loop, varies, record,
                [&](Block &nested) { return self(self, nested, depth + 1); })))
          return reject(&op, "LOOP_VARIATION_DID_NOT_CONVERGE");
        continue;
      }
      if (isa<triton::ReduceOp, triton::ScanOp>(op))
        for (Value capture : getBatchCombinerCaptures(&op)) {
          if (!known(capture, &op))
            return false;
          if (workspace.isVarying(capture))
            return reject(&op, "UNSUPPORTED_REGION_CAPTURE");
        }
      bool varying = llvm::any_of(
          op.getOperands(), [&](Value v) { return workspace.isVarying(v); });
      if (auto load = dyn_cast<triton::LoadOp>(op);
          load && (load.getIsVolatile() || replicatedLoads.contains(&op)))
        varying = true;
      if (auto pid = dyn_cast<triton::GetProgramIdOp>(op))
        varying = static_cast<int>(pid.getAxis()) == axis;
      for (Value result : op.getResults())
        record(result, varying);
    }
    return true;
  };
  for (Value arg : function.getArguments())
    record(arg, false);
  return success(block(block, function.getBody().front(), 0));
}

bool cvLoopNeedsZeroTripGuard(scf::ForOp loop) {
  auto recurrent = [&](auto &&self, Value value, Value iterArg,
                       unsigned depth) -> bool {
    if (value == iterArg)
      return true;
    if (depth > 16)
      return false;
    if (auto dot = value.getDefiningOp<triton::DotOp>())
      return dot.getC() == iterArg;
    if (auto pointer = value.getDefiningOp<triton::AddPtrOp>())
      return pointer.getPtr() == iterArg;
    if (auto branch = value.getDefiningOp<scf::IfOp>()) {
      unsigned index = cast<OpResult>(value).getResultNumber();
      for (Region &region : branch->getRegions()) {
        if (!region.hasOneBlock())
          return false;
        Value yielded = region.front().getTerminator()->getOperand(index);
        if (!self(self, yielded, iterArg, depth + 1))
          return false;
      }
      return true;
    }
    return false;
  };
  for (auto [result, arg, end] :
       llvm::zip(loop.getResults(), loop.getRegionIterArgs(),
                 loop.getYieldedValues())) {
    if (!result.use_empty() && !recurrent(recurrent, end, arg, 0))
      return true;
  }
  return false;
}
} // namespace mlir::triton::cfg
