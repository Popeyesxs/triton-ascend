// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchOpRegistry.h"
#include "TritonToGraph/BlockBatching/ElementwiseModels.h"
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include <iterator>

namespace mlir::triton::cfg {
namespace {
const BatchOpDescriptor descriptors[] = {
#define BATCH_OP(name, spec, model, attrs, inactive, enabled)                  \
  {name,                                                                       \
   #spec[0],                                                                   \
   BatchModel::model,                                                          \
   BatchAttributePolicy::attrs,                                                \
   BatchInactivePolicy::inactive,                                              \
   enabled},
#include "TritonToGraph/BlockBatching/BatchOps.def"
#undef BATCH_OP
};
static_assert(std::size(descriptors) == 185);

// Derive the public spellings from the same catalog without storing strings
// in every hot descriptor. An out-of-bounds policy fails constant evaluation.
constexpr auto policyNames = [] {
  struct {
    StringRef model[unsigned(BatchModel::Rejected) + 1];
    StringRef attributes[unsigned(BatchAttributePolicy::Dot) + 1];
    StringRef inactive[unsigned(BatchInactivePolicy::FloatToInt) + 1];
  } names{};
#define BATCH_OP(name, spec, m, a, i, enabled)                                 \
  names.model[unsigned(BatchModel::m)] = #m;                                   \
  names.attributes[unsigned(BatchAttributePolicy::a)] = #a;                    \
  names.inactive[unsigned(BatchInactivePolicy::i)] = #i;
#include "TritonToGraph/BlockBatching/BatchOps.def"
#undef BATCH_OP
  return names;
}();

// Discardable attributes are not in the ODS table. Keep only the explicit
// compatibility spelling and the legacy default fast-math check on cmpi.
bool allowsAttribute(Operation *op, BatchAttributePolicy policy,
                     StringAttr name) {
  using P = BatchAttributePolicy;
  if (policy == P::None)
    return false; // Includes scf.for unsignedCmp.
  if (name == "was_bool_to_int8")
    return policy == P::Memory && isBatchNormalizedBoolLoad(op);
  if ((policy == P::Rounding && name == "fp_downcast_rounding") ||
      (policy == P::Compare && name == "fastmath"))
    return true;
  // An LLVM upgrade adding an attribute must not silently opt it in.
  if (!llvm::is_contained(op->getName().getAttributeNames(), name))
    return false;
  return llvm::StringSwitch<bool>(name.getValue())
      .Cases("value", "axis", "start", "end", "order", "reverse", true)
      .Cases("boundaryCheck", "cache", "evict", "isVolatile", "padding", true)
      .Cases("operandSegmentSizes", "rounding", "propagateNan", true)
      .Cases("predicate", "fastmath", "overflowFlags", true)
      .Cases("allow_reorder", "efficient_layout", true)
      .Cases("symbol", "libname", "libpath", "pure", true)
      .Cases("inputPrecision", "maxNumImpreciseAcc", true)
      .Default(false);
}
} // namespace

llvm::ArrayRef<BatchOpDescriptor> getBatchOpRegistry() { return descriptors; }
const BatchOpDescriptor *lookupBatchOp(llvm::StringRef name) {
  static const auto index = [] {
    llvm::DenseMap<StringRef, const BatchOpDescriptor *> map(
        std::size(descriptors));
    for (const auto &op : descriptors)
      map.try_emplace(op.name, &op);
    return map;
  }();
  return index.lookup(name);
}
llvm::StringRef getBatchModelName(BatchModel model) {
  return policyNames.model[unsigned(model)];
}
llvm::StringRef getBatchAttributePolicyName(BatchAttributePolicy policy) {
  return policyNames.attributes[unsigned(policy)];
}
llvm::StringRef getBatchInactivePolicyName(BatchInactivePolicy policy) {
  return policyNames.inactive[unsigned(policy)];
}
LogicalResult verifyBatchAttributes(Operation *op,
                                    const BatchOpDescriptor &descriptor) {
  if (descriptor.attributes == BatchAttributePolicy::External) {
    auto call = dyn_cast<triton::ExternElementwiseOp>(op);
    if (!call || !call.getPure() || !call.getLibname().empty() ||
        !call.getLibpath().empty())
      return failure();
    auto symbol = call.getSymbol();
    unsigned arity = symbol == "__hmf_pow_fp32" ? 2
                     : symbol == "__hmf_tanhf"  ? 1
                                                : 0;
    if (!arity || call.getSrcs().size() != arity)
      return failure();
    if (!getElementTypeOrSelf(call.getType()).isF32() ||
        !llvm::all_of(call.getSrcs(),
                      [](Value v) { return getElementTypeOrSelf(v).isF32(); }))
      return failure();
  }
  for (NamedAttribute attr : op->getAttrs()) {
    // This lowering-only hint does not change select semantics. Rewritten IR
    // is checked again, so recognize the exact marker on selects only.
    if (attr.getName() == kBatchSafeInputAttr && isa<arith::SelectOp>(op) &&
        isa<UnitAttr>(attr.getValue()))
      continue;
    if (!allowsAttribute(op, descriptor.attributes, attr.getName()))
      return failure();
    // Non-default fast-math/overflow promises need their own proof of the new
    // execution domain. Do not silently drop or expand these promises.
    if (attr.getName() == "fastmath") {
      auto flags = dyn_cast<arith::FastMathFlagsAttr>(attr.getValue());
      if (!flags || flags.getValue() != arith::FastMathFlags::none)
        return failure();
    }
    if (attr.getName() == "overflowFlags") {
      auto flags = dyn_cast<arith::IntegerOverflowFlagsAttr>(attr.getValue());
      if (!flags || flags.getValue() != arith::IntegerOverflowFlags::none)
        return failure();
    }
  }
  return success();
}
} // namespace mlir::triton::cfg
