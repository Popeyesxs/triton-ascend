// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Parser/Parser.h"
#include "gtest/gtest.h"

namespace mlir::triton::cfg {
namespace {
TEST(BatchMemoryModels, ObserveOperationsAndExactHelperNames) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, memref::MemRefDialect,
                      linalg::LinalgDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module attributes {hacc.block_mapping_owner = "block_batching"} {
      func.func private @triton_indirect_load()
      func.func private @triton_indirect_store_02()
      func.func private @triton_indirect_store_()
      func.func private @triton_indirect_load_4_extra()
      func.func private @triton_indirect_load_4_2()
      func.func @copy(%a: memref<?x4xf32>, %b: memref<?x4xf32>,
                      %c: memref<4x?xf32>) attributes {
          hacc.block_mapping_owner = "block_batching", hacc.batch_effect_order_verified
      } {
        "func.call"() <{callee = @triton_indirect_load}> : () -> ()
        func.call @triton_indirect_store_02() : () -> ()
        func.call @triton_indirect_store_() : () -> ()
        func.call @triton_indirect_load_4_extra() : () -> ()
        func.call @triton_indirect_load_4_2() : () -> ()
        memref.copy %a, %b : memref<?x4xf32> to memref<?x4xf32>
        linalg.transpose ins(%a : memref<?x4xf32>) outs(%c : memref<4x?xf32>) permutation = [1, 0]
        return loc("memref.copy linalg.transpose call @triton_indirect_load")
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto observation = observeBatchMemory(*module);
  EXPECT_TRUE(observation.dynamicContiguousCopy);
  EXPECT_TRUE(hasBatchDynamicContiguousCopy(*module));
  EXPECT_EQ(observation.indirectLoads, 1u);
  EXPECT_EQ(observation.indirectStores, 1u);
  EXPECT_EQ(observation.copies, 1u);
  EXPECT_EQ(observation.transposes, 1u);
  auto final = observeBatchMemory(*module, /*clearOwner=*/true);
  EXPECT_TRUE(final.owned);
  EXPECT_TRUE(final.dynamicContiguousCopy);
  EXPECT_EQ(final.indirectLoads, observation.indirectLoads);
  EXPECT_EQ(final.indirectStores, observation.indirectStores);
  EXPECT_EQ(final.copies, observation.copies);
  EXPECT_EQ(final.transposes, observation.transposes);
  module->walk([](Operation *op) {
    EXPECT_FALSE(op->hasAttr("hacc.block_mapping_owner"));
    EXPECT_FALSE(op->hasAttr("hacc.batch_effect_order_verified"));
  });
  EXPECT_FALSE(observeBatchMemory(*module, /*clearOwner=*/true).owned);
  EXPECT_FALSE(hasBatchDynamicContiguousCopy(*module));
  EXPECT_EQ(observeBatchMemory(*module).copies, 0u);
}

TEST(BatchMemoryModels, OtherOwnersRetainPrivateMarkers) {
  MLIRContext context;
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module attributes {hacc.block_mapping_owner = "other", hacc.batch_effect_order_verified} {}
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  EXPECT_FALSE(observeBatchMemory(*module, /*clearOwner=*/true).owned);
  EXPECT_TRUE((*module)->hasAttr("hacc.block_mapping_owner"));
  EXPECT_TRUE((*module)->hasAttr("hacc.batch_effect_order_verified"));
}

TEST(BatchMemoryModels, PaddedRowsAreNotContiguous) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, memref::MemRefDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module attributes {hacc.block_mapping_owner = "block_batching"} {
      func.func @copy(%a: memref<?x4xf32, strided<[8,1]>>, %b: memref<?x4xf32>) {
        memref.copy %a, %b : memref<?x4xf32, strided<[8,1]>> to memref<?x4xf32>
        return
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  EXPECT_EQ(observeBatchMemory(*module).copies, 1u);
  EXPECT_FALSE(hasBatchDynamicContiguousCopy(*module));
}
} // namespace
} // namespace mlir::triton::cfg
