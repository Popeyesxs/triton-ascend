// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_BATCH_REQUEST_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_BATCH_REQUEST_H

#include "TritonToGraph/BlockBatching/BatchResult.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"
#include <cstdint>
#include <map>
#include <optional>
#include <string>

namespace mlir::triton::cfg {

struct BatchRequest {
  int64_t factor = 1;
  int32_t axis = -1;
  bool semanticOnly = false;
  // CV supports independent lanes or a proved shared-operand spatial tile.
  // The dispatcher proves a full group before launching either candidate.
  bool cv = false;
  // An unspecified policy prefers batch MMA for proved full, straight-line
  // tiles. Explicit opt-in also permits the existing rectangular-mask path.
  std::optional<bool> cvBatchMatmul = false;
  static bool validDimensions(int64_t factor, int64_t axis) {
    return factor > 0 && axis >= -1 && axis <= 2;
  }
  bool isValid() const { return validDimensions(factor, axis); }
};

// No MLIR Value survives this read-only analysis. It may be serialized into
// compiler metadata, but must never authorize a transformed launch.
struct BatchAnalysisReport {
  std::string status = "REJECTED";
  std::string reason;
  std::string location;
  std::string operation;
  std::string context;
  std::string layoutJSON;
  std::string computationJSON;
  std::map<std::string, unsigned> operations;
};

struct BatchRewriteReport : BatchAnalysisReport {
  std::string guardJSON;
  std::string cvMode = "disabled";
  std::string cvLowering = "disabled";
  std::string vvLowering = "disabled";
  unsigned structuredMasks = 0;
  int selectedAxis = -1;
  int64_t laneWidth = 1;
};
class BatchFacts;
class BatchPlan;
struct BatchEffects;
struct BatchMatrixContract;
struct BatchLayoutResult;
// Only the rewrite transaction can emit an executable contract, after
// verifying the finalized IR. Standalone analysis has no publication API.
class BatchGuardWriter {
  friend class BatchRewrite;
  friend std::string batchEffectsText(const BatchFacts &);
  // A missing outcome describes a decline. A verified schedule may have
  // an empty outcome, for instance when it groups loop iterations.
  static void
  encodeGuard(BatchRewriteReport &report, const BatchFacts &facts,
              const BatchEffects *effects, int axis, int64_t factor,
              const BatchMatrixContract &matrix, const BatchPlan *plan,
              std::optional<ArrayRef<BatchLayoutResult>> verified = {});
};

BatchDiagnostic snapshotBatchDiagnostic(Operation *op, llvm::StringRef stage,
                                        llvm::StringRef reason);
void applyBatchDiagnostic(BatchAnalysisReport &report,
                          const BatchDiagnostic &detail);

// Commit the rewritten result to module on success.
FailureOr<BatchRewriteReport> rewriteBlockBatching(ModuleOp module,
                                                   BatchRequest request);

// Run the same rewrite without committing; module remains unchanged.
// Dry runs use this entry point to avoid cloning the whole module a second
// time merely to discard the committed result.
FailureOr<BatchRewriteReport> probeBlockBatching(ModuleOp module,
                                                 BatchRequest request);

FailureOr<BatchAnalysisReport> analyzeBlockBatching(ModuleOp module,
                                                    BatchRequest request);
} // namespace mlir::triton::cfg
#endif
