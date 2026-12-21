// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_PROJECTION_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_PROJECTION_H
#include "TritonToGraph/Transforms/BlockValueBuilder.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include <memory>
#include <optional>
namespace mlir::triton::cfg {
// A projected scalar is an ordinary MLIR SSA value. Only block arguments
// need a binding. The same coordinate in different shapes is a distinct input.
struct BatchInput {
  // DenseMapInfo uses the two highest underlying values for spare keys.
  // A fixed underlying type makes both representable enum values.
  enum Kind : unsigned {
    Program,
    Quotient,
    Remainder,
    Grid,
    Coordinate,
    Induction,
    Argument,
    Unknown
  };
  Kind kind;
  int64_t id, extent;
};

// Syntactic occurrences, before algebraic cancellation. One bit per axis.
// A range group is valid only when every contributing make_range covers
// precisely the same coordinates, with no bare coordinates outside it.
struct BatchUses {
  unsigned programs = 0, splits = 0, coordinates = 0;
  // Empty means no range. Zero means mixed groups or a bare coordinate.
  std::optional<unsigned> group;
  bool parameter = false, induction = false, unknown = false;
  // Record syntax, never a decision about a particular layout strategy.
  bool booleanOp = false, unsignedLessThan = false,
       zeroExtendOrTruncate = false;
  bool usesProgram(unsigned axis) const {
    return (programs | splits) & (1u << axis);
  }
  void merge(const BatchUses &other);
};

// A singleton coordinate is not a literal. Checked bounds can also be
// unknown when a constant cast wraps. Retain both facts for each value.
struct BatchIntegerFacts {
  std::optional<std::pair<int64_t, int64_t>> range;
  std::optional<int64_t> constant;
  int64_t divisor = 1;
};

// The transaction owns immutable scalar sources. Only transformed arithmetic
// and synthetic inputs live in this block. Standalone queries own all inputs.
class BatchProjection {
  Block block;
  graph::BlockValueBuilder builder;
  using InputKey = std::tuple<BatchInput::Kind, int64_t, unsigned, int64_t>;
  DenseMap<InputKey, Value> bindings;
  DenseMap<Value, BatchInput> inputs;
  // MLIR uniques the typed attribute, including its bit width.
  DenseMap<IntegerAttr, Value> constants;
  DenseMap<Value, BatchUses> occurrences;
  mutable DenseMap<Value, BatchIntegerFacts> integers;
  Value record(Operation *op) { return observe(builder.reuse(op)); }

public:
  explicit BatchProjection(MLIRContext *ctx) : builder(ctx) {
    ctx->getOrLoadDialect<arith::ArithDialect>();
    builder.setInsertionPointToEnd(&block);
  }
  Value input(BatchInput::Kind kind, int64_t id, unsigned bits = 32,
              int64_t extent = 0, Value original = {});
  Value observe(Value value);
  Operation *definition(Value v) const {
    auto *op = v.getDefiningOp();
    return op && !op->getNumOperands() && inputs.contains(v) ? nullptr : op;
  }
  // An absent optional operand carries no reference to another generation.
  bool owns(ArrayRef<Value> values) const {
    return llvm::all_of(values,
                        [&](Value v) { return !v || occurrences.contains(v); });
  }
  BatchInput binding(Value value) const {
    assert(inputs.contains(value));
    return inputs.lookup(value);
  }
  BatchIntegerFacts integerFacts(Value v) const;
  bool isLaneUniform(Value v, unsigned axis) const;
  BatchUses uses(Value v) const {
    return v ? occurrences.lookup(v) : BatchUses{};
  }
  template <class Op, class... Args> Value make(Args &&...args) {
    return record(builder.create<Op>(builder.getUnknownLoc(),
                                     std::forward<Args>(args)...));
  }
  Value constant(int64_t n, unsigned bits = 64, Value original = {}) {
    auto attr = builder.getIntegerAttr(builder.getIntegerType(bits), n);
    Value &v = constants[attr];
    if (!v)
      v = original ? observe(original) : make<arith::ConstantOp>(attr);
    return v;
  }
  Value castWidth(Value v, unsigned width, bool sign = true,
                  bool implicit = false);
  Value range(int64_t start, Value coordinate);
  // Only for prevalidated two-input integer operations. Do not inherit
  // tensor metadata or overflow flags from the source operation.
  Value binary(OperationName name, Value a, Value b, unsigned bits) {
    OperationState state(builder.getUnknownLoc(), name);
    state.addOperands(
        {castWidth(a, bits, true, true), castWidth(b, bits, true, true)});
    state.addTypes(builder.getIntegerType(bits));
    return record(builder.create(state));
  }
  Value remap(Value v, IRMapping &mapping);
  template <class Op> Value combine(Value a, Value b, unsigned bits = 64) {
    if (!a || !b)
      return {};
    return make<Op>(castWidth(a, bits, true, true),
                    castWidth(b, bits, true, true));
  }
};
inline unsigned scalarBits(Value v) {
  return v.getType().getIntOrFloatBitWidth();
}
inline Value sourceOperand(Value v) {
  auto *op = v.getDefiningOp();
  return op && op->hasAttr("batch.implicit") ? op->getOperand(0) : v;
}
inline std::optional<int64_t> literal(Value v) {
  APInt n;
  return v && matchPattern(v, m_ConstantInt(&n)) ? n.trySExtValue()
                                                 : std::nullopt;
}
} // namespace mlir::triton::cfg
#endif
