// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_LAYOUT_FACTS_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_LAYOUT_FACTS_H
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <optional>
#include <string>
#include <utility>
namespace mlir::triton::cfg {
using llvm::SmallVector;
inline constexpr unsigned kBatchLayoutPlannerVersion = 3;
struct BatchLayoutTerm {
  StringRef kind;
  int64_t id;
  BatchCoefficient coefficient;
  int64_t divisor = 0;
};
struct BatchLayoutPlan {
  enum Action { Keep, MemoryView, PointwiseRegion };
  Action action = Keep;
  BatchProjection *projection = nullptr;
  unsigned accessID = 0;
  int gridAxis = -1;
  SmallVector<int64_t> localAxes, shape;
  int64_t tileExtent = 0, origin = 0;
  BatchCoefficient elementOrigin;
  std::optional<BatchCoefficient> elementStride;
  enum class Bridge { NotRequired, Proven, Unsupported, Unknown };
  Bridge symbolicBridge = Bridge::NotRequired;
  bool symbolic = false;
  bool linearMemoryView = false, canMaterialize = false;
  SmallVector<BatchLayoutTerm> restTerms;
  // Loop ID and signed coefficient in the source mask's logical coordinate.
  SmallVector<std::pair<int64_t, int64_t>, 0> maskInductions;
  SmallVector<Value> residualMasks;
  std::string reason = "DIRECTION_UNPROVEN", maskClass = "unknown";
  std::string location;
  Value upper;
  bool controlFlowIndependent = false;
};
// The accepted plan owns its proof. An attempt records only its outcome.
struct BatchLayoutResult {
  unsigned accessID;
  BatchLayoutPlan::Action action;
  std::string reason;
  bool rewritten = false;
  // The enclosing plan owns the projected block, independently of the source.
  struct Projection {
    SmallVector<int64_t> shape;
    SmallVector<Value, 0> checks;
    Value stride, byteBase, byteOffset;
  };
  std::optional<Projection> projection;
};
} // namespace mlir::triton::cfg
#endif
