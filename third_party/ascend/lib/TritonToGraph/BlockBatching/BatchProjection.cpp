// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchProjection.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"

namespace mlir::triton::cfg {
void BatchUses::merge(const BatchUses &o) {
  programs |= o.programs;
  splits |= o.splits;
  coordinates |= o.coordinates;
  if (o.group)
    group = group && group != o.group ? 0 : *o.group;
  parameter |= o.parameter;
  induction |= o.induction;
  unknown |= o.unknown;
  booleanOp |= o.booleanOp;
  unsignedLessThan |= o.unsignedLessThan;
  zeroExtendOrTruncate |= o.zeroExtendOrTruncate;
}

Value BatchProjection::input(BatchInput::Kind kind, int64_t id, unsigned bits,
                             int64_t extent, Value original) {
  auto [it, fresh] =
      bindings.try_emplace(std::make_tuple(kind, id, bits, extent));
  if (!fresh)
    return it->second;
  Value v = original ? original
                     : block.addArgument(builder.getIntegerType(bits),
                                         builder.getUnknownLoc());
  inputs.try_emplace(v, BatchInput{kind, id, extent});
  auto &u = occurrences[v];
  using K = BatchInput;
  u.unknown = kind == K::Unknown;
  u.parameter = kind == K::Argument;
  u.induction = kind == K::Induction;
  assert(
      (kind == K::Argument || kind == K::Induction || (id >= 0 && id < 32)) &&
      "invalid projected axis");
  if (kind == K::Program)
    u.programs = 1u << id;
  if (kind == K::Quotient || kind == K::Remainder)
    u.splits = 1u << id;
  if (kind == K::Coordinate) {
    u.coordinates = 1u << id;
    u.group = 0;
  }
  return it->second = v;
}

Value BatchProjection::observe(Value result) {
  auto *op = result.getDefiningOp();
  auto [it, fresh] = occurrences.try_emplace(result);
  if (!fresh)
    return result;
  auto &use = it->second;
  for (Value operand : op->getOperands())
    use.merge(uses(operand));
  if (op->hasAttr("batch.range"))
    use.group = use.coordinates;
  if (isa<arith::ExtUIOp, arith::TruncIOp>(op) &&
      !op->hasAttr("batch.implicit"))
    use.zeroExtendOrTruncate = true;
  if (auto cmp = dyn_cast<arith::CmpIOp>(op))
    use.unsignedLessThan |= cmp.getPredicate() == arith::CmpIPredicate::ult;
  use.booleanOp |= result.getType().isInteger(1);
  return result;
}

Value BatchProjection::binary(StringRef name, Value a, Value b, unsigned bits,
                              Value original) {
  if (!a || !b)
    return {};
  if (auto *op = original ? original.getDefiningOp() : nullptr) {
    auto flags = dyn_cast<arith::ArithIntegerOverflowFlagsInterface>(op);
    if (op->getOperand(0) == a && op->getOperand(1) == b &&
        (!flags || (!flags.hasNoSignedWrap() && !flags.hasNoUnsignedWrap())))
      return observe(original);
  }
  // Rebuild only prevalidated arithmetic, omitting tensor metadata and flags.
  OperationState state(builder.getUnknownLoc(), name);
  state.addOperands(
      {castWidth(a, bits, true, true), castWidth(b, bits, true, true)});
  state.addTypes(builder.getIntegerType(bits));
  return record(builder.create(state));
}

Value BatchProjection::castWidth(Value v, unsigned width, bool sign,
                                 bool implicit) {
  if (!v || scalarBits(v) == width)
    return v;
  auto *op = convertScalarToDtype(builder, builder.getUnknownLoc(), v,
                                  builder.getIntegerType(width), !sign)
                 .getDefiningOp();
  if (implicit)
    op->setAttr("batch.implicit", builder.getUnitAttr());
  return record(op);
}

Value BatchProjection::range(int64_t start, Value coordinate) {
  auto add = builder.create<arith::AddIOp>(
      builder.getUnknownLoc(), constant(start, 32),
      castWidth(coordinate, 32, true, true));
  add->setAttr("batch.range", builder.getUnitAttr());
  return record(add);
}

Value BatchProjection::remap(Value v, IRMapping &mapping) {
  if (!v || mapping.contains(v) || !uses(v).induction)
    return v ? mapping.lookupOrDefault(v) : Value{};
  Operation *op = v.getDefiningOp();
  if (!op)
    return v;
  for (Value operand : op->getOperands())
    if (!remap(operand, mapping))
      return {};
  Value value = record(builder.cloneWithoutRegions(*op, mapping));
  // Interning may have erased the clone. Only the value binding survives.
  mapping.erase(op);
  mapping.map(v, value);
  return value;
}
} // namespace mlir::triton::cfg
