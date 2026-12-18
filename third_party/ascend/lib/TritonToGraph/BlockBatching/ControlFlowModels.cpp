// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/ControlFlowModels.h"
#include "TritonToGraph/Analysis/SCFValueFlow.h"
#include "TritonToGraph/BlockBatching/BatchAnalyzer.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
namespace mlir::triton::cfg {
LogicalResult BatchAnalyzer::analyzeVariation(int axis) {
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
  // Steps are immutable SSA DAGs. Check each distinct factor once, even
  // across fixed-point visits. A failed proof ends this analysis immediately.
  llvm::SmallDenseSet<Value, 8> checked;
  auto positiveStep = [&](Value step) {
    SmallVector<Value> pending{step};
    while (!pending.empty()) {
      Value v = pending.pop_back_val();
      if (!checked.insert(v).second ||
          v.getDefiningOp<triton::GetNumProgramsOp>())
        continue;
      Operation *op = v.getDefiningOp();
      if (isa_and_nonnull<arith::ExtSIOp, arith::MulIOp>(op)) {
        llvm::append_range(pending, op->getOperands());
        continue;
      }
      APInt n;
      if (!isa_and_nonnull<arith::ConstantOp>(op) ||
          !matchPattern(op, m_ConstantInt(&n)) || !n.isStrictlyPositive())
        return false;
    }
    return true;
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
        if (!positiveStep(loop.getStep()))
          return reject(&op, "UNPROVEN_POSITIVE_LOOP_STEP");
        if (loop.getNumRegionIterArgs() > 128)
          return reject(&op, "ANALYSIS_BUDGET_EXCEEDED");
        // A varying bound makes the semantic IV vary. The form and
        // coordinate checks decide whether scalar retiled bounds are legal.
        auto varies = [&](Value v) { return workspace.isVarying(v); };
        auto controls =
            loop.getOperands().take_front(loop.getNumControlOperands());
        bool varyingTrips = llvm::any_of(controls, varies);
        record(loop.getInductionVar(), varyingTrips);
        // Even a uniform update can execute a different number of times.
        if (varyingTrips)
          for (Value arg : loop.getRegionIterArgs())
            record(arg, true);
        if (failed(graph::propagateSCFLoopFlag(
                loop, varies, record,
                [&](Block &nested) { return self(self, nested, depth + 1); })))
          return reject(&op, "LOOP_VARIATION_DID_NOT_CONVERGE");
        continue;
      }
      if (isa<triton::ReduceOp, triton::ScanOp>(op))
        for (Value capture : workspace.combinerCaptures(&op)) {
          if (!known(capture, &op))
            return false;
          if (workspace.isVarying(capture))
            return reject(&op, "UNSUPPORTED_REGION_CAPTURE");
        }
      bool varying = llvm::any_of(
          op.getOperands(), [&](Value v) { return workspace.isVarying(v); });
      if (auto load = dyn_cast<triton::LoadOp>(op); load && !varying) {
        const auto &ids = workspace.sourceIDsByOp();
        auto it = ids.find(&op);
        if (it == ids.end())
          return reject(&op, "INVALID_BATCH_SOURCE_MAPPING");
        varying = load.getIsVolatile() ||
                  workspace.facts->access(it->second).deviceAddress;
      }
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
      return branch.getThenRegion().hasOneBlock() &&
             branch.getElseRegion().hasOneBlock() &&
             self(self, branch.thenYield().getOperand(index), iterArg,
                  depth + 1) &&
             self(self, branch.elseYield().getOperand(index), iterArg,
                  depth + 1);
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
