// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_LAYOUT_FACTS_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_LAYOUT_FACTS_H
#include "TritonToGraph/BlockBatching/BatchExpr.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <optional>
#include <string>
#include <utility>
namespace mlir::triton::cfg {
using llvm::SmallVector;
inline constexpr unsigned kBatchLayoutPlannerVersion = 2;
struct BatchLayoutTerm {
  BatchExpr::Kind kind;
  int64_t id;
  BatchExprRef coefficient;
  int64_t divisor = 0;
};
struct BatchLayoutPlan {
  enum Action { Keep, MemoryView, PointwiseRegion };
  Action action = Keep;
  unsigned accessID = 0;
  int gridAxis = -1;
  SmallVector<int64_t> localAxes, shape;
  int64_t tileExtent = 0, origin = 0;
  // Uniform integer expressions, independent of all program/local coordinates.
  // Owned DAGs survive the original IR, unlike an MLIR Value captured here.
  BatchExprRef elementOrigin, elementStride;
  bool symbolic = false;
  bool linearMemoryView = false;
  SmallVector<BatchLayoutTerm> restTerms;
  // Loop ID and signed coefficient in the source mask's logical coordinate.
  SmallVector<std::pair<int64_t, int64_t>, 0> maskInductions;
  SmallVector<BatchExprRef> residualMasks;
  std::string reason = "DIRECTION_UNPROVEN", maskClass = "unknown";
  std::string location;
  BatchExprRef coordinate, upper;
  bool controlFlowIndependent = false;
  bool needsLayoutGuard() const {
    return symbolic || !maskInductions.empty() ||
           llvm::any_of(restTerms, [](const BatchLayoutTerm &term) {
             return term.kind == BatchExpr::Induction;
           });
  }
};
// The accepted plan owns its proof. An attempt records only its outcome.
struct BatchLayoutResult {
  unsigned accessID;
  BatchLayoutPlan::Action action;
  std::string reason;
  bool rewritten = false;
  // Only owned arithmetic survives the candidate. No SSA handles escape.
  struct Projection {
    SmallVector<int64_t> shape;
    SmallVector<BatchExprRef, 0> checks;
    BatchExprRef byteBase, byteOffset;
  };
  std::optional<Projection> projection;
};
} // namespace mlir::triton::cfg
#endif
