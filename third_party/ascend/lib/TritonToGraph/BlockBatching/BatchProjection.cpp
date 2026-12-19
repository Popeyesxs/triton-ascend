// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchProjection.h"

namespace mlir::triton::cfg {
StringRef BatchInput::name() const {
  static constexpr StringLiteral names[] = {
      "pid", "pid_div", "pid_rem", "grid", "coord", "iv", "arg", "unknown"};
  return names[kind];
}

void BatchUses::merge(const BatchUses &o) {
  programs |= o.programs;
  splits |= o.splits;
  coordinates |= o.coordinates;
  bare |= o.bare;
  if (o.group)
    group = group && group != o.group ? 0 : *o.group;
  parameter |= o.parameter;
  induction |= o.induction;
  unknown |= o.unknown;
  upper &= o.upper;
  predicate &= o.predicate;
}

Value BatchProjection::input(BatchInput::Kind kind, int64_t id, unsigned bits,
                             int64_t extent) {
  auto [it, fresh] =
      bindings.try_emplace(std::make_tuple(unsigned(kind), id, bits, extent));
  if (!fresh)
    return it->second;
  Value v =
      block.addArgument(builder.getIntegerType(bits), builder.getUnknownLoc());
  inputs.push_back({kind, id, extent});
  auto &u = occurrences[v];
  using K = BatchInput;
  u.upper = kind == K::Argument || kind == K::Grid;
  u.unknown = kind == K::Unknown;
  u.parameter = kind == K::Argument;
  u.induction = kind == K::Induction;
  u.predicate = !u.unknown && !u.induction;
  assert(
      (kind == K::Argument || kind == K::Induction || (id >= 0 && id < 32)) &&
      "invalid projected axis");
  if (kind == K::Program)
    u.programs = 1u << id;
  if (kind == K::Quotient || kind == K::Remainder)
    u.splits = 1u << id;
  if (kind == K::Coordinate)
    u.bare = u.coordinates = 1u << id;
  return it->second = v;
}

Value BatchProjection::record(Operation *op) {
  using Eq = OperationEquivalence;
  auto &bucket = operations[Eq::computeHash(
      op, Eq::directHashValue, Eq::ignoreHashValue, Eq::IgnoreLocations)];
  for (auto *prior : bucket)
    if (Eq::isEquivalentTo(prior, op, Eq::exactValueMatch, nullptr,
                           Eq::IgnoreLocations)) {
      op->erase();
      return prior->getResult(0);
    }
  bucket.push_back(op);
  Value result = op->getResult(0);
  auto &use = occurrences[result];
  for (Value operand : op->getOperands())
    use.merge(uses(operand));
  if (op->hasAttr("batch.range")) {
    use.group = use.coordinates;
    use.bare = 0;
  }
  if (isa<arith::ExtUIOp, arith::TruncIOp>(op) &&
      !op->hasAttr("batch.implicit"))
    use.upper = use.predicate = false;
  if (auto cmp = dyn_cast<arith::CmpIOp>(op))
    use.predicate &= cmp.getPredicate() != arith::CmpIPredicate::ult;
  use.upper &= !result.getType().isInteger(1);
  return result;
}

Value BatchProjection::castWidth(Value v, unsigned width, bool sign,
                                 bool implicit) {
  if (!v || scalarBits(v) == width)
    return v;
  auto type = builder.getIntegerType(width);
  auto loc = builder.getUnknownLoc();
  Operation *op;
  if (width < scalarBits(v))
    op = builder.create<arith::TruncIOp>(loc, type, v);
  else if (sign)
    op = builder.create<arith::ExtSIOp>(loc, type, v);
  else
    op = builder.create<arith::ExtUIOp>(loc, type, v);
  if (implicit)
    op->setAttr("batch.implicit", builder.getUnitAttr());
  return record(op);
}

Value BatchProjection::binary(Operation *source, unsigned width, Value x,
                              Value y) {
  if (!x || !y)
    return {};
  // The source integer operation may carry tensor-specific metadata or
  // no-wrap flags. Only the opcode applies to the checked, widened lowering.
  OperationState state(builder.getUnknownLoc(), source->getName());
  state.addOperands({x, y});
  state.addTypes(builder.getIntegerType(width));
  return record(builder.create(state));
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
