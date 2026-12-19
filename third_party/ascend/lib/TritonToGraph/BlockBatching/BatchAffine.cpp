// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include "TritonToGraph/Analysis/AffineCoefficient.h"
namespace mlir::triton::cfg {
std::optional<BatchCoefficient> BatchCoefficient::divide(int64_t d) const {
  if (d <= 0 || constant % d)
    return {};
  BatchCoefficient result{constant / d, {}};
  for (auto [arg, value] : parameters) {
    if (value % d)
      return {};
    result.parameters.emplace(arg, value / d);
  }
  return result;
}

std::optional<BatchAffineForm>
BatchAffineForm::fromExpr(const BatchProjection &ir, Value e, unsigned &budget,
                          ArrayRef<StringLiteral> leaves, Profile profile,
                          unsigned rank) {
  const bool coordinates = profile == Profile::Coordinates;
  bool parameter = profile == Profile::Parameter;
  SmallVector<Key> dims;
  SmallVector<std::pair<int64_t, unsigned>> symbols;
  auto intern = [](auto &slots, auto key) -> unsigned {
    auto it = llvm::find(slots, key);
    if (it != slots.end())
      return it - slots.begin();
    slots.push_back(key);
    return slots.size() - 1;
  };
  auto project = [&](AffineExpr value) -> std::optional<BatchAffineForm> {
    BatchAffineForm result;
    auto emit = [&](unsigned index, int64_t constant,
                    ArrayRef<int64_t> coefficients) {
      Coefficient c{constant, {}};
      for (auto [pos, weight] : llvm::enumerate(coefficients))
        if (weight)
          c.parameters.emplace(symbols[pos], weight);
      if (!index)
        result.offset = std::move(c);
      else if (profile == Profile::Integer || !c.is(0))
        result.terms.emplace(dims[index - 1], std::move(c));
    };
    if (failed(graph::extractLinearCoefficients(value, dims.size(),
                                                symbols.size(), emit)) ||
        (parameter &&
         (result.terms.size() > 32 || result.offset.parameters.size() > 32 ||
          llvm::any_of(result.terms, [](const auto &t) {
            return t.second.parameters.size() > 32;
          }))))
      return {};
    return result;
  };
  // Bound the absolute sum before MLIR reassociates any coefficients.
  struct Term {
    AffineExpr value;
    __int128 bound;
    bool dimension, symbol;
  };
  auto read = [&](auto &self, Value a) -> std::optional<Term> {
    if (!a || !budget)
      return {};
    --budget;
    auto *ctx = a.getContext();
    StringRef name = guard::op(ir, a);
    auto literal = [&](int64_t n) {
      return Term{getAffineConstantExpr(n, ctx), n < 0 ? -__int128(n) : n,
                  false, false};
    };
    if (name == "const")
      return literal(coordinates ? 0 : *cfg::literal(a));
    if (llvm::is_contained(leaves, name)) {
      int64_t id = ir.binding(a).id;
      if (coordinates && (name != "coord" || id < 0 || id >= rank))
        return literal(0);
      if (parameter && name == "arg") {
        unsigned bits = scalarBits(a);
        if (bits != 32 && bits != 64)
          return {};
        unsigned pos = intern(symbols, std::make_pair(id, bits));
        return Term{getAffineSymbolExpr(pos, ctx), 1, false, true};
      }
      int64_t divisor = 0;
      if (parameter && (name == "pid_div" || name == "pid_rem")) {
        divisor = ir.binding(a).extent;
        if (divisor <= 0)
          return {};
      }
      unsigned pos = intern(dims, Key{name, id, divisor});
      return Term{getAffineDimExpr(pos, ctx), 1, true, false};
    }
    if (name == "extsi")
      return self(self, guard::input(a));
    if (name != "addi" && name != "subi" && name != "muli")
      return {};
    auto x = self(self, guard::input(a));
    auto y = self(self, guard::input(a, 1));
    if (!x || !y)
      return {};
    bool mul = name == "muli";
    // A coordinate derivative may ignore an arbitrary uniform product, but
    // only an original literal may scale a varying coordinate.
    if (coordinates && mul) {
      if (!x->dimension && !y->dimension)
        return literal(0);
      unsigned scale = x->dimension ? 1 : 0;
      auto operand = guard::input(a, scale);
      if (!cfg::literal(operand))
        return {};
      (scale ? y : x) = literal(*cfg::literal(operand));
    }
    auto conflict = [&] {
      return (x->dimension && y->dimension) || (x->symbol && y->symbol);
    };
    if (parameter && mul && conflict()) {
      // A mixed operand can lose just its symbols or just its dimensions.
      // Project only on a degree conflict, then erase proven-zero dependence
      // before asking MLIR to construct the product.
      auto zero = getAffineConstantExpr(0, ctx);
      for (Term *t : {&*x, &*y}) {
        auto form = project(t->value);
        if (!form)
          return {};
        if (t->dimension && form->terms.empty()) {
          t->value =
              t->value.replaceDims(SmallVector<AffineExpr>(dims.size(), zero));
          t->dimension = false;
        }
        if (t->symbol && !form->symbolic()) {
          t->value = t->value.replaceSymbols(
              SmallVector<AffineExpr>(symbols.size(), zero));
          t->symbol = false;
        }
      }
    }
    __int128 bound = mul ? x->bound * y->bound : x->bound + y->bound;
    if (mul && conflict())
      return {};
    if (bound > INT64_MAX) {
      // Cancellation can make the sum of absolute weights pessimistic.
      // Flatten the separately bounded children before any reassociation.
      SmallVector<int64_t> lhs, rhs;
      auto flatten = [&](const Term &t, SmallVector<int64_t> &row) {
        return t.bound <= INT64_MAX && t.value.isPureAffine() &&
               succeeded(getFlattenedAffineExpr(t.value, dims.size(),
                                                symbols.size(), &row)) &&
               row.size() == dims.size() + symbols.size() + 1;
      };
      if (!parameter || !flatten(*x, lhs) || !flatten(*y, rhs))
        return {};
      auto compact = [&](Term &t, ArrayRef<int64_t> row) {
        t.bound = 0;
        for (int64_t v : row)
          t.bound += v < 0 ? -__int128(v) : v;
        if (t.bound > INT64_MAX)
          return false;
        t.value = getAffineExprFromFlatForm(row, dims.size(), symbols.size(),
                                            {}, ctx);
        return true;
      };
      if (!mul) {
        for (auto [a, b] : llvm::zip_equal(lhs, rhs))
          if (name == "subi" ? llvm::SubOverflow(a, b, a)
                             : llvm::AddOverflow(a, b, a))
            return {};
        if (!compact(*x, lhs))
          return {};
        x->dimension |= y->dimension;
        x->symbol |= y->symbol;
        *y = literal(0);
      } else if (!compact(*x, lhs) || !compact(*y, rhs))
        return {};
      bound = mul ? x->bound * y->bound : x->bound;
      if (bound > INT64_MAX)
        return {};
    }
    AffineExpr v = mul              ? x->value * y->value
                   : name == "subi" ? x->value - y->value
                                    : x->value + y->value;
    if (coordinates && !mul)
      v = simplifyAffineExpr(v, dims.size(), 0);
    // Respect the live-term budget even if a later operation cancels a key.
    if (parameter && (dims.size() > 32 || symbols.size() > 32) && !project(v))
      return {};
    bool cancelled = profile != Profile::Integer && isa<AffineConstantExpr>(v);
    return Term{v, bound, !cancelled && (x->dimension || y->dimension),
                !cancelled && (x->symbol || y->symbol)};
  };
  auto term = read(read, e);
  if (!term)
    return {};
  return project(term->value);
}
} // namespace mlir::triton::cfg
