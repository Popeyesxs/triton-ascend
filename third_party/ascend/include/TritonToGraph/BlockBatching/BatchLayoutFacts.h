// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_LAYOUT_FACTS_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_LAYOUT_FACTS_H
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <memory>
#include <optional>
#include <string>
#include <utility>
namespace mlir::triton::cfg {
using llvm::SmallVector;
inline constexpr unsigned kBatchLayoutPlannerVersion = 3;
struct BatchLayoutPlan {
  enum Action { Keep, MemoryView, PointwiseRegion };
  Action action = Keep;
  int gridAxis = -1;
  BatchProjection *projection = nullptr;
  SmallVector<int64_t> localAxes, shape;
  int64_t tileExtent = 0, origin = 0;
  // Only a selected view needs SSA for the origin and residual weights.
  BatchAffineForm elements;
  // The affine weight is needed only while proving the layout. The emitted
  // SSA stride is shared by lowering, diagnostics and the physical guard.
  Value elementStride;
  enum class Bridge { NotRequired, Proven, Unsupported, Unknown };
  Bridge symbolicBridge = Bridge::NotRequired;
  bool symbolic = false;
  bool loopUnitsMatch = true;
  bool linearMemoryView = false;
  // Only a leading group can collapse multiple axes. A column view widens
  // just the last dimension. An empty shape leaves the access semantic.
  SmallVector<int64_t, 3> targetShape;
  bool canMaterialize() const { return !targetShape.empty(); }
  // The lane axis may fold into a leading group, or into the last
  // dimension of a rank-two pointwise region. Unit extents retain their IDs.
  bool validView() const {
    if (localAxes.empty() || !elementStride ||
        !projection->owns({elementStride, upper}) ||
        !projection->owns(residualMasks) || localAxes.size() > shape.size() ||
        !llvm::all_of(maskInductions,
                      [&](auto iv) { return projection->owns({iv.first}); }))
      return false;
    int64_t extent = 1;
    for (auto [i, axis] : llvm::enumerate(localAxes)) {
      if (axis != int64_t(i) &&
          !(shape.size() == 2 && localAxes.size() == 1 && axis == 1))
        return false;
      if (shape[axis] <= 0 || extent > tileExtent / shape[axis])
        return false;
      extent *= shape[axis];
    }
    auto trailing = ArrayRef<int64_t>(shape).drop_front(localAxes.size() - 1);
    if (targetShape.size() != trailing.size())
      return false;
    for (auto [i, n] : llvm::enumerate(trailing))
      if (n <= 0 || (i != size_t(localAxes.front()) && targetShape[i] != n))
        return false;
    return extent == tileExtent;
  }
  std::optional<unsigned> mappedAxis(unsigned id) const {
    if (!canMaterialize() || id >= shape.size() ||
        llvm::is_contained(localAxes, id))
      return {};
    return id - (shape.size() - targetShape.size());
  }
  SmallVector<std::pair<Value, int64_t>, 0> maskInductions;
  SmallVector<Value> residualMasks;
  enum MaskClass { Unknown, Shared, Independent, LinearPrefix };
  MaskClass maskClass = Unknown;
  StringRef reason = "DIRECTION_UNPROVEN";
  Value upper;
};
// The same immutable geometry may be used by several loads and stores.
// Operation identity, source location and control history never coalesce.
struct BatchAccessLayout {
  unsigned accessID = 0;
  std::shared_ptr<const BatchLayoutPlan> geometry;
  std::string location;
  bool controlFlowIndependent = false;
};
// Results occupy the same immutable access slots as the accepted plan.
// Only a refused view overrides the planned action and reason.
struct BatchLayoutResult {
  StringRef refusal;
  // The enclosing plan owns the projected block, independently of the source.
  struct Projection {
    SmallVector<Value, 7> checks;
    Value byteBase, byteOffset;
  } storage;
  // The selected slots are sized once. A repeated view borrows its first slot.
  const Projection *projection = nullptr;
};
} // namespace mlir::triton::cfg
#endif
