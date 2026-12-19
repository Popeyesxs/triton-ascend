// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_REWRITE_FINALIZER_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_REWRITE_FINALIZER_H
#include "TritonToGraph/BlockBatching/BatchPlan.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/JSON.h"
namespace mlir::triton::cfg {
struct BatchRewriteReport;
LogicalResult markBatchEffects(ArrayRef<Operation *> effects);
bool matchesBatchMemoryPolicy(Operation *op, const BatchFacts::Access &source);
// A successful contract can only be serialized after local verification.
// The finalizer borrows the plan and outcomes for the duration of publish().
class BatchRewriteFinalizer {
  friend class BatchRewrite;
  BatchRewriteFinalizer() = delete;
  static LogicalResult publish(ModuleOp module, const BatchPlan *plan,
                               unsigned originalArgCount,
                               ArrayRef<BatchLayoutResult> layouts, bool matrix,
                               BatchSchedule schedule,
                               const llvm::json::Object &extensions,
                               BatchRewriteReport &report);

  static std::string encodeGuard(const BatchPlan &plan,
                                 ArrayRef<BatchLayoutResult> layouts,
                                 const llvm::json::Object &extensions);
};
} // namespace mlir::triton::cfg
#endif
