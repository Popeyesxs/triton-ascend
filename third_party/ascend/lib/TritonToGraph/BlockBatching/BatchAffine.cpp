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
BatchAffineForm::fromExpr(ArrayAttr e, unsigned &budget,
                          ArrayRef<StringLiteral> leaves, Profile profile) {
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
  // Bound the absolute sum before MLIR reassociates any coefficients.
  struct Term {
    AffineExpr value;
    __int128 bound;
    bool dimension, symbol;
  };
  auto read = [&](auto &self, ArrayAttr a) -> std::optional<Term> {
    if (!a || !budget)
      return {};
    --budget;
    auto *ctx = a.getContext();
    StringRef name = guard::op(a);
    if (name == "const") {
      int64_t n = guard::number(a);
      return Term{getAffineConstantExpr(n, ctx), n < 0 ? -__int128(n) : n,
                  false, false};
    }
    if (llvm::is_contained(leaves, name)) {
      int64_t id = guard::number(a);
      if (parameter && name == "arg") {
        unsigned bits = guard::number(a, 2);
        if (bits != 32 && bits != 64)
          return {};
        unsigned pos = intern(symbols, std::make_pair(id, bits));
        return Term{getAffineSymbolExpr(pos, ctx), 1, false, true};
      }
      int64_t divisor = 0;
      if (parameter && (name == "pid_div" || name == "pid_rem")) {
        divisor = guard::number(a, 2);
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
    __int128 bound = mul ? x->bound * y->bound : x->bound + y->bound;
    if (bound > INT64_MAX ||
        (mul && ((x->dimension && y->dimension) || (x->symbol && y->symbol))))
      return {};
    AffineExpr v = mul              ? x->value * y->value
                   : name == "subi" ? x->value - y->value
                                    : x->value + y->value;
    bool cancelled = parameter && isa<AffineConstantExpr>(v);
    return Term{v, bound, !cancelled && (x->dimension || y->dimension),
                !cancelled && (x->symbol || y->symbol)};
  };
  auto term = read(read, e);
  if (!term)
    return {};
  BatchAffineForm result;
  auto emit = [&](unsigned index, int64_t constant,
                  ArrayRef<int64_t> coefficients) {
    Coefficient c{constant, {}};
    for (auto [pos, weight] : llvm::enumerate(coefficients))
      if (weight)
        c.parameters.emplace(symbols[pos], weight);
    if (!index)
      result.offset = std::move(c);
    else if (!parameter || !c.isZero())
      result.terms.emplace(dims[index - 1], std::move(c));
  };
  if (failed(graph::extractLinearCoefficients(term->value, dims.size(),
                                              symbols.size(), emit)) ||
      (parameter &&
       (result.terms.size() > 32 || result.offset.parameters.size() > 32 ||
        llvm::any_of(result.terms, [](const auto &t) {
          return t.second.parameters.size() > 32;
        }))))
    return {};
  return result;
}
} // namespace mlir::triton::cfg
