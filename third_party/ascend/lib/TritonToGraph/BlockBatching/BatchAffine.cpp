// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include "TritonToGraph/Analysis/AffineCoefficient.h"
#include "llvm/ADT/MapVector.h"
namespace mlir::triton::cfg {
Value BatchAffineForm::emit(BatchProjection &ir, const Coefficient &row) const {
  if (row.parameters.empty())
    return ir.constant(row.constant);
  Value result = row.constant ? ir.constant(row.constant) : Value{};
  for (auto [index, arg] : columns) {
    int64_t weight = row.parameters[index];
    if (!weight)
      continue;
    Value v = ir.castWidth(arg, 64);
    if (weight != 1)
      v = ir.combine<arith::MulIOp>(v, ir.constant(weight));
    result = result ? ir.combine<arith::AddIOp>(result, v) : v;
  }
  return result;
}
std::optional<BatchCoefficient> BatchCoefficient::divide(int64_t d) const {
  if (d <= 0 || constant % d)
    return {};
  BatchCoefficient result{constant / d, parameters};
  for (int64_t &value : result.parameters) {
    if (value % d)
      return {};
    value /= d;
  }
  return result;
}

std::optional<BatchAffineForm>
BatchAffineForm::project(const BatchProjection &ir, Value e, unsigned &budget,
                         ArrayRef<BatchInput::Kind> leaves, Profile profile,
                         unsigned rank,
                         const DenseMap<Value, int64_t> *origins) {
  using K = BatchInput;
  const bool coordinates = profile == Profile::Coordinates;
  const bool parameter = profile == Profile::Parameter;
  // Keep the exact scalar SSA binding alongside its affine column. Profile
  // keys deliberately coalesce the split divisor outside address analysis.
  llvm::SmallMapVector<Key, Value, 8> dims;
  llvm::SmallMapVector<Value, unsigned, 4> symbols;
  auto flattenForm = [&](AffineExpr value) -> std::optional<BatchAffineForm> {
    BatchAffineForm result;
    bool valid = true;
    auto emit = [&](unsigned index, int64_t constant, ArrayRef<int64_t> row) {
      Coefficient c{constant, {}};
      auto live = row.size() - llvm::count(row, 0);
      valid &= live <= 32;
      if (live)
        c.parameters.assign(row.begin(), row.end());
      if (!index)
        result.offset = std::move(c);
      else if (profile == Profile::Integer || !c.is(0)) {
        auto [key, input] = dims.begin()[index - 1];
        result.terms.push_back({key, input, std::move(c)});
      }
    };
    if (failed(graph::extractLinearCoefficients(value, dims.size(),
                                                symbols.size(), emit)) ||
        !valid || (parameter && result.terms.size() > 32))
      return {};
    llvm::sort(result.terms,
               [](const auto &a, const auto &b) { return a.key < b.key; });
    return result;
  };
  // Bound the absolute sum before MLIR reassociates any coefficients.
  struct Term {
    AffineExpr value;
    __int128 bound;
    bool dimension, symbol;
  };
  auto projectNode = [&](auto &self, Value a) -> std::optional<Term> {
    if (!a || !budget)
      return {};
    --budget;
    auto *ctx = a.getContext();
    auto literal = [&](int64_t n) {
      return Term{getAffineConstantExpr(n, ctx), n < 0 ? -__int128(n) : n,
                  false, false};
    };
    if (a.getType().isInteger(1))
      return {};
    if (auto n = cfg::literal(a))
      return literal(coordinates ? 0 : *n);
    auto *op = a.getDefiningOp();
    if (!op) {
      auto [kind, id, extent] = ir.binding(a);
      if (!llvm::is_contained(leaves, kind))
        return {};
      if (coordinates && (kind != K::Coordinate || id < 0 || id >= rank))
        return literal(0);
      if (parameter && kind == K::Argument) {
        if (scalarBits(a) != 32 && scalarBits(a) != 64)
          return {};
        auto it = symbols.try_emplace(a, symbols.size()).first;
        return Term{getAffineSymbolExpr(it->second, ctx), 1, false, true};
      }
      bool split = parameter && (kind == K::Quotient || kind == K::Remainder);
      if (split && extent <= 0)
        return {};
      auto it = dims.try_emplace(Key{kind, id, split ? extent : 0}, a).first;
      AffineExpr dim = getAffineDimExpr(it - dims.begin(), ctx);
      if (origins && kind == K::Induction && origins->contains(a)) {
        // Substitute lower + IV at this leaf. Charge the same addition and
        // literal as the explicit remap, including a zero lower bound.
        if (budget < 2)
          return {};
        budget -= 2;
        auto lower = literal(origins->lookup(a));
        if (lower.bound >= INT64_MAX)
          return {};
        return Term{dim + lower.value, 1 + lower.bound, true, false};
      }
      return Term{dim, 1, true, false};
    }
    auto operand = [&](unsigned i) { return sourceOperand(op->getOperand(i)); };
    if (isa<arith::ExtSIOp>(op))
      return self(self, operand(0));
    if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op))
      return {};
    auto x = self(self, operand(0));
    auto y = self(self, operand(1));
    if (!x || !y)
      return {};
    bool mul = isa<arith::MulIOp>(op), sub = isa<arith::SubIOp>(op);
    // A coordinate derivative may ignore an arbitrary uniform product, but
    // only an original literal may scale a varying coordinate.
    if (coordinates && mul) {
      if (!x->dimension && !y->dimension)
        return literal(0);
      unsigned scale = x->dimension ? 1 : 0;
      auto weight = cfg::literal(operand(scale));
      if (!weight)
        return {};
      (scale ? y : x) = literal(*weight);
    }
    auto conflict = [&] {
      return (x->dimension && y->dimension) || (x->symbol && y->symbol);
    };
    __int128 bound = mul ? x->bound * y->bound : x->bound + y->bound;
    if (parameter && mul && conflict() &&
        (!x->value.isPureAffine() || !y->value.isPureAffine())) {
      // A mixed pitch can lose only its symbols or only its dimensions.
      auto zero = getAffineConstantExpr(0, ctx);
      for (Term *t : {&*x, &*y}) {
        auto form = flattenForm(t->value);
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
    // Flatten the two bounded factors together. The same rows decide degree
    // conflicts and recover a tight bound after cancellation.
    if ((mul && conflict()) || bound > INT64_MAX) {
      if (!parameter || x->bound > INT64_MAX || y->bound > INT64_MAX ||
          !x->value.isPureAffine() || !y->value.isPureAffine())
        return {};
      auto map = AffineMap::get(dims.size(), symbols.size(),
                                {x->value, y->value}, ctx);
      std::vector<SmallVector<int64_t, 8>> rows;
      if (failed(getFlattenedAffineExprs(map, &rows)))
        return {};
      if (!mul) {
        for (auto [a, b] : llvm::zip_equal(rows.front(), rows.back()))
          if (sub ? llvm::SubOverflow(a, b, a) : llvm::AddOverflow(a, b, a))
            return {};
        rows.pop_back();
        y->value = getAffineConstantExpr(0, ctx);
      }
      bool reduceDegree = mul && conflict();
      bool recoverBound = bound > INT64_MAX;
      __int128 product = 1;
      for (auto [i, row] : llvm::enumerate(rows)) {
        __int128 norm = 0;
        for (int64_t value : row)
          norm += value < 0 ? -__int128(value) : value;
        if (norm > INT64_MAX)
          return {};
        product *= norm;
        if (product > INT64_MAX)
          return {};
        Term &t = i ? *y : *x;
        t.value = getAffineExprFromFlatForm(row, dims.size(), symbols.size(),
                                            {}, ctx);
        if (reduceDegree) {
          t.dimension = !t.value.isSymbolicOrConstant();
          t.symbol = llvm::any_of(
              ArrayRef<int64_t>(row).slice(dims.size(), symbols.size()),
              [](int64_t c) { return c != 0; });
        }
      }
      if (mul && conflict())
        return {};
      if (recoverBound)
        bound = product;
    }
    AffineExpr v = mul   ? x->value * y->value
                   : sub ? x->value - y->value
                         : x->value + y->value;
    if (coordinates && !mul)
      v = simplifyAffineExpr(v, dims.size(), 0);
    // Respect the live-term budget even if a later operation cancels a key.
    if (parameter && (dims.size() > 32 || symbols.size() > 32) &&
        !flattenForm(v))
      return {};
    bool cancelled = profile != Profile::Integer && isa<AffineConstantExpr>(v);
    return Term{v, bound, !cancelled && (x->dimension || y->dimension),
                !cancelled && (x->symbol || y->symbol)};
  };
  // Terms borrow this projection's dimension and symbol numbering. Share
  // them only within this call, charging the original expanded occurrences.
  DenseMap<Value, std::pair<Term, unsigned>> shared;
  auto read = [&](auto &self, Value a) -> std::optional<Term> {
    if (!a || !a.getDefiningOp() || a.hasOneUse())
      return projectNode(self, a);
    if (auto it = shared.find(a);
        it != shared.end() && budget >= it->second.second) {
      budget -= it->second.second;
      return it->second.first;
    }
    unsigned before = budget;
    auto result = projectNode(self, a);
    if (result)
      shared.try_emplace(a, *result, before - budget);
    return result;
  };
  auto term = read(read, e);
  if (!term)
    return {};
  auto form = flattenForm(term->value);
  if (form && form->symbolic()) {
    for (auto [symbol, i] : symbols)
      form->columns.emplace_back(i, symbol);
    auto key = [&](Value v) {
      return std::pair{ir.binding(v).id, scalarBits(v)};
    };
    llvm::sort(form->columns,
               [&](auto a, auto b) { return key(a.second) < key(b.second); });
  }
  return form;
}
} // namespace mlir::triton::cfg
