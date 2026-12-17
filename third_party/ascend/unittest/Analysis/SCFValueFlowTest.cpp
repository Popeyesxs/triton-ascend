// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/Analysis/SCFValueFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/DenseSet.h"
#include "gtest/gtest.h"

namespace mlir::triton::graph {
namespace {
TEST(SCFValueFlow, TargetsFollowOperandSlots) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, scf::SCFDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func @flow(%lo: index, %hi: index, %step: index, %cond: i1, %v: i32) {
      %pair:2 = scf.for %i = %lo to %hi step %step
          iter_args(%x = %v, %y = %v) -> (i32, i32) {
        %branch:2 = scf.if %cond -> (i32, i32) {
          scf.yield %x, %y : i32, i32
        } else {
          scf.yield %y, %x : i32, i32
        }
        scf.yield %branch#1, %branch#0 : i32, i32
      }
      %other = scf.execute_region -> i32 {
        scf.yield %v : i32
      }
      return
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto func = *module->getOps<func::FuncOp>().begin();
  auto loop = *func.getOps<scf::ForOp>().begin();
  auto branch = *loop.getBody()->getOps<scf::IfOp>().begin();
  auto expect = [](OpOperand &use, SmallVector<Value, 2> expected) {
    auto targets = getSCFValueTargets(use);
    ASSERT_TRUE(succeeded(targets));
    EXPECT_EQ(*targets, expected);
  };
  for (unsigned i = 0; i < loop.getNumControlOperands(); ++i)
    expect(loop->getOpOperand(i), {});
  for (unsigned i = 0; i < 2; ++i) {
    SmallVector<Value, 2> targets{loop.getRegionIterArg(i), loop.getResult(i)};
    expect(loop->getOpOperand(loop.getNumControlOperands() + i), targets);
    expect(loop.getBody()->getTerminator()->getOpOperand(i), targets);
    expect(branch.thenYield()->getOpOperand(i), {branch.getResult(i)});
    expect(branch.elseYield()->getOpOperand(i), {branch.getResult(i)});
  }
  // The second backedge depends on the first slot from the prior round.
  llvm::DenseSet<Value> flags;
  unsigned visits = 0;
  auto read = [&](Value v) { return flags.contains(v); };
  auto record = [&](Value v, bool set) {
    if (set)
      flags.insert(v);
  };
  ASSERT_TRUE(succeeded(propagateSCFLoopFlag(loop, read, record, [&](Block &) {
    ++visits;
    record(branch.getResult(1), true);
    record(branch.getResult(0), read(loop.getRegionIterArg(0)));
    return true;
  })));
  EXPECT_EQ(visits, 3u);
  EXPECT_TRUE(read(loop.getResult(0)) && read(loop.getResult(1)));
  EXPECT_TRUE(failed(
      propagateSCFLoopFlag(loop, read, record, [](Block &) { return false; })));
  // Unsupported uses are distinct from a loop control with no destinations.
  auto other = *func.getOps<scf::ExecuteRegionOp>().begin();
  auto *yield = other.getRegion().front().getTerminator();
  EXPECT_TRUE(failed(getSCFValueTargets(yield->getOpOperand(0))));
  EXPECT_TRUE(failed(getSCFValueTargets(branch->getOpOperand(0))));
}
} // namespace
} // namespace mlir::triton::graph
