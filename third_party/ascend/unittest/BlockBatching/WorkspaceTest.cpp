// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchRewriteWorkspace.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "gtest/gtest.h"

namespace mlir::triton::cfg {
namespace {
TEST(BatchRewriteWorkspaceTest, MissingAndExpiredBindings) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  OpBuilder builder(&context);
  auto loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  Block *block = module->getBody();
  Value source = block->addArgument(builder.getI32Type(), loc);
  Value replacement = block->addArgument(builder.getI32Type(), loc);
  builder.setInsertionPointToEnd(block);
  OperationState use(loc, "test.use");
  use.addOperands(source);
  Operation *op = builder.create(use);

  BatchRewriteWorkspace workspace;
  EXPECT_FALSE(workspace.loopID(op));
  EXPECT_FALSE(workspace.aggregation(source));
  EXPECT_FALSE(workspace.sourceFact(op));
  workspace.recordLoop(op, 0);
  workspace.programSplits[op] = {2, 16};
  workspace.recordAccess(op);
  EXPECT_EQ(workspace.loopID(op), 0u);
  EXPECT_TRUE(workspace.validSourceMapping(1));
  EXPECT_FALSE(workspace.sourceFact(op));
  auto facts = BatchFacts::createChecked(
      {{}}, {}, std::make_shared<BatchProjection>(&context));
  ASSERT_TRUE(facts);
  workspace.facts = std::make_shared<const BatchFacts>(std::move(*facts));
  EXPECT_EQ(workspace.sourceFact(op), &workspace.facts->access(0));
  EXPECT_FALSE(workspace.sourceFact(module->getOperation()));
  workspace.recordAccess(op);
  EXPECT_FALSE(workspace.validSourceMapping(2));
  EXPECT_FALSE(workspace.sourceFact(op));
  workspace.invalidateSource();
  EXPECT_TRUE(workspace.programSplits.empty());
  workspace.recordAccess(nullptr);
  EXPECT_FALSE(workspace.validSourceMapping(1));
  workspace.invalidateSource();
  workspace.recordLoop(op, 0);
  EXPECT_FALSE(workspace.sourceFact(op));

  workspace.recordVariation(source, false);
  EXPECT_TRUE(workspace.known(source));
  EXPECT_FALSE(workspace.isVarying(source));
  workspace.recordVariation(source, true);
  workspace.recordVariation(source, false);
  EXPECT_TRUE(workspace.isVarying(source));
  workspace.mergeRows(source, llvm::SmallBitVector(1), true);
  workspace.beginVariationScope();
  EXPECT_FALSE(workspace.known(source));
  auto domain = workspace.aggregation(source);
  ASSERT_TRUE(domain);
  EXPECT_TRUE(domain->first.none());
  EXPECT_TRUE(domain->second);
  workspace.semanticAccesses.push_back(op);
  workspace.iterationLanes = replacement;
  workspace.invalidateGenerated();
  EXPECT_TRUE(workspace.semanticAccesses.empty());
  EXPECT_FALSE(workspace.iterationLanes);
  EXPECT_TRUE(workspace.aggregation(source));
  EXPECT_EQ(workspace.loopID(op), 0u);

  workspace.invalidateSource();
  EXPECT_FALSE(workspace.loopID(op));
  EXPECT_FALSE(workspace.aggregation(source));
}

TEST(BatchRewriteWorkspaceTest, ReindexRequiresFreshFacts) {
  MLIRContext context;
  OwningOpRef<ModuleOp> a = ModuleOp::create(UnknownLoc::get(&context));
  OwningOpRef<ModuleOp> b = ModuleOp::create(a->getLoc());
  BatchRewriteWorkspace workspace;
  workspace.recordAccess(a->getOperation());
  auto facts = BatchFacts::createChecked(
      {{}}, {}, std::make_shared<BatchProjection>(&context));
  ASSERT_TRUE(facts);
  auto frozen = std::make_shared<const BatchFacts>(std::move(*facts));
  workspace.facts = frozen;
  ASSERT_TRUE(workspace.sourceFact(a->getOperation()));
  EXPECT_EQ(workspace.sourceID(a->getOperation()), 0u);
  EXPECT_FALSE(workspace.sourceID(b->getOperation()));
  workspace.invalidateSource();
  EXPECT_EQ(workspace.facts, frozen);
  EXPECT_FALSE(workspace.sourceID(a->getOperation()));
  workspace.recordAccess(b->getOperation());
  ASSERT_TRUE(workspace.validSourceMapping(1));
  EXPECT_FALSE(workspace.sourceFact(b->getOperation()));
  EXPECT_FALSE(workspace.sourceID(b->getOperation()));
  EXPECT_EQ(frozen->accesses().size(), 1u);
}

TEST(BatchRewriteWorkspaceTest, NarrowerMergePreservesPreviouslyKnownRows) {
  MLIRContext context;
  OpBuilder builder(&context);
  Block block;
  Value source =
      block.addArgument(builder.getI32Type(), builder.getUnknownLoc());
  BatchRewriteWorkspace workspace;
  llvm::SmallBitVector wide(8), narrow(2);
  wide.set(7);
  narrow.set(1);

  EXPECT_TRUE(workspace.mergeRows(source, wide, false));
  EXPECT_TRUE(workspace.mergeRows(source, narrow, false));
  EXPECT_FALSE(workspace.mergeRows(source, narrow, false));
  auto domain = workspace.aggregation(source);
  ASSERT_TRUE(domain);
  wide.set(1);
  EXPECT_EQ(domain->first, wide);
  EXPECT_FALSE(domain->second);
}

} // namespace
} // namespace mlir::triton::cfg
