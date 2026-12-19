// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_GUARD_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_GUARD_H
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include <optional>

namespace mlir::triton::cfg::guard {
// Freeze exactly the operands needed by the runtime contract. Context-uniqued
// attributes survive source erasure and compare by identity. Only the tag on
// a projected make_range differs from its wire spelling (addi).
inline StringRef tag(ArrayAttr a) { return cast<StringAttr>(a[0]).getValue(); }
inline StringRef op(ArrayAttr a) { return tag(a) == "range" ? "addi" : tag(a); }
inline int64_t number(ArrayAttr a, unsigned i = 1) {
  return cast<IntegerAttr>(a[i]).getInt();
}
inline ArrayAttr input(ArrayAttr a, unsigned i = 0) {
  unsigned first = isa<IntegerAttr>(a[1]) ? 2 : 1;
  return cast<ArrayAttr>(a[first + i]);
}
inline ArrayAttr leaf(MLIRContext *ctx, StringRef name, int64_t id = 0,
                      unsigned bits = 0, int64_t extent = 0) {
  Builder b(ctx);
  SmallVector<Attribute, 4> fields{b.getStringAttr(name)};
  if (bits) {
    fields.push_back(b.getI64IntegerAttr(id));
    if (name == "coord" || name == "pid_div" || name == "pid_rem")
      fields.push_back(b.getI64IntegerAttr(extent));
    fields.push_back(b.getI64IntegerAttr(bits));
  }
  return b.getArrayAttr(fields);
}
inline ArrayAttr arithmetic(StringRef name, unsigned bits, ArrayAttr a,
                            ArrayAttr b) {
  if (!a || !b)
    return {};
  Builder builder(a.getContext());
  return builder.getArrayAttr(
      {builder.getStringAttr(name), builder.getI64IntegerAttr(bits), a, b});
}
inline ArrayAttr extend(StringRef name, unsigned bits, ArrayAttr arg,
                        unsigned before) {
  if (!arg)
    return {};
  Builder b(arg.getContext());
  return b.getArrayAttr({b.getStringAttr(name), b.getI64IntegerAttr(bits), arg,
                         b.getI64IntegerAttr(before)});
}
inline ArrayAttr wideArgument(MLIRContext *ctx, int64_t id, unsigned bits) {
  auto arg = leaf(ctx, "arg", id, bits);
  return bits == 64 ? arg : extend("extsi", 64, arg, bits);
}
inline ArrayAttr predicate(StringRef name, unsigned bits, ArrayAttr a,
                           ArrayAttr b) {
  if (!a || !b)
    return {};
  Builder builder(a.getContext());
  SmallVector<Attribute, 4> fields{builder.getStringAttr(name), a, b};
  if (name != "and")
    fields.push_back(builder.getI64IntegerAttr(bits));
  return builder.getArrayAttr(fields);
}
inline bool isLiteral(ArrayAttr a, int64_t value) {
  return a && tag(a) == "const" && number(a) == value;
}

template <class Fn> bool all(ArrayAttr a, Fn test) {
  return !a || !a.walk<WalkOrder::PreOrder>([&](ArrayAttr item) {
                   return test(item) ? WalkResult::advance()
                                     : WalkResult::interrupt();
                 }).wasInterrupted();
}
inline bool contains(ArrayAttr a, StringRef name, int64_t id = -1) {
  return !all(a, [&](ArrayAttr item) {
    return op(item) != name || (id >= 0 && number(item) != id);
  });
}
} // namespace mlir::triton::cfg::guard
#endif
