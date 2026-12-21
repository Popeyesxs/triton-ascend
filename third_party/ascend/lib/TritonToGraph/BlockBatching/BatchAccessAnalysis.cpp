// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchLoopForm.h"
#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "TritonToGraph/BlockBatching/BatchRewriteWorkspace.h"
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/SaveAndRestore.h"
#include <algorithm>
#include <optional>

namespace mlir::triton::cfg {
namespace {
using E = Value;
using Axes = SmallVector<E>;
using K = BatchInput;
E scale(BatchProjection &ir, E value, int64_t factor) {
  return ir.combine<arith::MulIOp>(value, ir.constant(factor));
}

// One convex hull per scalar column falsely aliases interleaved row fields.
// Group only unconditional, adjacent fields of the same scalar SSA pointer.
// The IR and layout access IDs remain unchanged; only the proof is normalized.
void jointScalarStoreEffects(triton::FuncOp function, BatchProjection &ir,
                             MutableArrayRef<BatchFacts::Access> accesses,
                             ArrayRef<Operation *> sources) {
  llvm::DenseMap<Value, SmallVector<std::pair<int64_t, unsigned>>> groups;
  for (auto [id, fact] : llvm::enumerate(accesses)) {
    auto store = dyn_cast<triton::StoreOp>(sources[id]);
    if (!store || store->getParentOp() != function || store.getMask() ||
        !fact.shape.empty())
      continue;
    Value base = store.getPtr();
    auto add = base.getDefiningOp<triton::AddPtrOp>();
    auto column = add ? literal(add.getOffset()) : std::nullopt;
    groups[column ? add.getPtr() : base].emplace_back(column.value_or(0), id);
  }
  for (auto &entry : groups) {
    auto &members = entry.second;
    if (members.size() < 2 || members.size() > 64)
      continue;
    llvm::sort(members);
    auto &leader = accesses[members.front().second];
    if (!llvm::all_of(llvm::enumerate(members), [&](auto item) {
          auto [column, id] = item.value();
          return column == static_cast<int64_t>(item.index()) &&
                 accesses[id].root == leader.root &&
                 accesses[id].bytes == leader.bytes;
        }))
      continue;
    // Existing ByteDomain joint injectivity still rejects short row strides,
    // repeated grid axes and aliases with all other read/write effects.
    int64_t count = members.size();
    leader.joint.width = count;
    leader.joint.offset = ir.combine<arith::AddIOp>(
        leader.byteOffset,
        scale(ir, ir.input(K::Coordinate, 0, 32, count), leader.bytes));
    // Keep member slots and original address/pointer checks. False suppresses
    // only redundant alias hulls, after the guard checks their arithmetic.
    for (auto member : llvm::drop_begin(members))
      accesses[member.second].joint.mask = ir.constant(0, 1);
  }
}

// All caches are private to one source generation and one set of index rules.
struct AccessAnalysis {
  struct Pointer {
    int root = -1;
    E offset;
    SmallVector<E> checks;
    void shift(BatchProjection &ir, E change, bool subtract = false) {
      offset = subtract ? ir.combine<arith::SubIOp>(offset, change)
                        : ir.combine<arith::AddIOp>(offset, change);
      checks.push_back(offset);
    }
    explicit operator bool() const { return root >= 0; }
  };
  triton::FuncOp function;
  unsigned indexBits;
  BatchRewriteWorkspace &workspace;
  bool pointerRecurrences;
  std::shared_ptr<BatchProjection> storage =
      std::make_shared<BatchProjection>(function.getContext());
  BatchProjection &ir = *storage;
  static constexpr unsigned kBudget = 1024;
  unsigned budget = kBudget;
  bool scalarBounds = false, allowDeviceAddress = false,
       normalizedPointer = false;
  // A short budget must replay in source order to name the failing op.
  bool charge(unsigned cost) {
    if (budget < cost)
      return false;
    budget -= cost;
    return true;
  }
  Operation *missingLoop = nullptr;
  struct Summary {
    Axes axes;
    std::optional<unsigned> maskDepth;
    bool scalarBounds, deviceAddress;
    unsigned cost;
    E result;
  };
  llvm::DenseMap<Value, SmallVector<Summary, 0>> summaries{};
  // Positive cost proves this source subtree cannot carry a pointer root.
  // It charges occurrences, even when two operands are the same SSA value.
  struct ByteSummary {
    unsigned cost = 0, zeros = 0;
  };
  DenseMap<std::pair<Value, unsigned>, ByteSummary> byteSummaries{};
  llvm::StringRef reason{};
  Operation *operation = nullptr;

  bool spend(Value value) {
    if (!reason.empty())
      return false;
    if (charge(1))
      return true;
    fail(value, "ANALYSIS_BUDGET_EXCEEDED");
    return false;
  }
  Value fail(Value value, llvm::StringLiteral why) {
    if (reason.empty()) {
      reason = why;
      operation = value.getDefiningOp() ? value.getDefiningOp()
                                        : function.getOperation();
    }
    return {};
  }
  std::optional<unsigned> sourceLoopID(Operation *loop) {
    auto id = workspace.loopID(loop);
    if (!id && !missingLoop)
      missingLoop = loop;
    return id;
  }
  unsigned bits(Value value) {
    Type type = getElementTypeOrSelf(value);
    if (auto integer = dyn_cast<IntegerType>(type))
      return integer.getWidth();
    return type.isIndex() ? indexBits : 0;
  }
  std::optional<Axes> sourceAxes(Operation *op, const Axes &axes) {
    if (isa<triton::SplatOp>(op))
      return Axes{};
    if (!isa<triton::ExpandDimsOp, triton::BroadcastOp, triton::TransOp,
             triton::ReshapeOp, triton::UnsplatOp>(op))
      return std::nullopt;
    auto source = cast<RankedTensorType>(op->getOperand(0).getType());
    if (isa<triton::UnsplatOp>(op))
      return Axes(source.getRank(), ir.constant(0));
    auto result = cast<RankedTensorType>(op->getResult(0).getType());
    if (static_cast<int64_t>(axes.size()) != result.getRank()) {
      fail(op->getResult(0), "INVALID_INDEX_AXIS_MAP");
      return Axes{};
    }
    Axes mapped = axes;
    if (auto expand = dyn_cast<triton::ExpandDimsOp>(op)) {
      mapped.erase(mapped.begin() + expand.getAxis());
    } else if (isa<triton::BroadcastOp>(op)) {
      for (auto [axis, extent] : llvm::enumerate(source.getShape()))
        if (extent == 1)
          mapped[axis] = ir.constant(0);
    } else if (auto trans = dyn_cast<triton::TransOp>(op)) {
      return triton::applyPermutation(
          axes, triton::inversePermutation(trans.getOrder()));
    } else if (source.getShape() != result.getShape()) {
      if (source.getNumElements() == 1)
        return Axes(source.getRank(), ir.constant(0));
      if (source.getRank() != 1 || op->hasAttr("allow_reorder")) {
        fail(op->getResult(0), "UNSUPPORTED_INDEX_RESHAPE");
        return Axes{};
      }
      E linear = ir.constant(0);
      for (auto [axis, extent] : llvm::enumerate(result.getShape()))
        linear =
            ir.combine<arith::AddIOp>(scale(ir, linear, extent), axes[axis]);
      return Axes{std::move(linear)};
    }
    return mapped;
  }
  // Value fixes the type and data layout in this source. Projections and the
  // evaluation mode can differ, even for two uses in the same access.
  E evaluate(Value value, const Axes &axes,
             std::optional<unsigned> maskDepth = {}) {
    if (!value || !reason.empty())
      return {};
    auto project = [&] {
      return spend(value) ? read(value, axes, maskDepth) : Value{};
    };
    if (value.hasOneUse())
      return project();
    for (const Summary &s : summaries[value]) {
      // Device reads permit unknown addresses. A known numeric result is
      // identical under either policy, including its expanded source cost.
      if (s.maskDepth == maskDepth && s.scalarBounds == scalarBounds &&
          axes == s.axes &&
          (s.deviceAddress == allowDeviceAddress ||
           (!maskDepth && !ir.uses(s.result).unknown)) &&
          charge(s.cost))
        return s.result;
    }
    // Replay a short budget to preserve the first failing operand. Recursive
    // evaluation may grow the table, so reacquire the bucket afterwards.
    unsigned before = budget;
    E result = project();
    if (result && reason.empty() && !missingLoop)
      summaries[value].push_back({axes, maskDepth, scalarBounds,
                                  allowDeviceAddress, before - budget, result});
    return result;
  }

  E read(Value value, const Axes &axes, std::optional<unsigned> depth) {
    if (depth && *depth >= 256)
      return fail(value, "ANALYSIS_BUDGET_EXCEEDED");
    unsigned bitWidth = depth ? 1 : bits(value);
    if (!bitWidth)
      return fail(value, "NON_INTEGER_ADDRESS");
    Value raw = workspace.scalars.lookupOrNull(value);
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      if (depth)
        return ir.input(K::Unknown, 0, 1);
      if (arg.getOwner() == &function.getBody().front())
        return ir.input(K::Argument, arg.getArgNumber(), bitWidth, 0, raw);
      if (auto loop = scf::getForInductionVarOwner(arg)) {
        auto id = sourceLoopID(loop);
        return id ? ir.input(K::Induction, *id, bitWidth) : Value{};
      }
      return fail(value, "UNSUPPORTED_INDEX_CAPTURE");
    }
    Operation *op = value.getDefiningOp();
    // A normalization can replace a sandbox value. Only borrow equivalent
    // scalar definitions, with no attributes that can change replay.
    if (raw && (!raw.getDefiningOp() || raw.getType() != value.getType() ||
                !raw.getDefiningOp()->getRawDictionaryAttrs().empty() ||
                !OperationEquivalence::isEquivalentTo(
                    raw.getDefiningOp(), op,
                    OperationEquivalence::ignoreValueEquivalence, nullptr,
                    OperationEquivalence::IgnoreLocations)))
      raw = {};
    if (auto n = literal(value))
      return ir.constant(*n, bitWidth,
                         raw && scalarBits(raw) == bitWidth ? raw : Value{});
    if (op->getNumOperands() == 1)
      if (auto mapped = sourceAxes(op, axes)) {
        if (depth)
          ++*depth;
        return evaluate(op->getOperand(0), *mapped, depth);
      }
    if (depth)
      return readMask(op, axes, *depth);
    if (auto pid = dyn_cast<triton::GetProgramIdOp>(op)) {
      return ir.input(K::Program, static_cast<int64_t>(pid.getAxis()), 32, 0,
                      raw);
    } else if (auto grid = dyn_cast<triton::GetNumProgramsOp>(op)) {
      return ir.input(K::Grid, static_cast<int64_t>(grid.getAxis()), 32, 0,
                      raw);
    } else if (auto range = dyn_cast<triton::MakeRangeOp>(op)) {
      if (axes.size() != 1)
        return fail(value, "INVALID_INDEX_AXIS_MAP");
      return ir.range(range.getStart(), axes[0]);
    }
    // Program IDs are nonnegative. The runtime checks the original grid
    // is a complete rectangle before using quotient and remainder axes.
    if (auto split = workspace.programSplits.lookup(op);
        split.period > 0 && bitWidth == 32)
      return ir.input(isa<arith::DivSIOp>(op) ? K::Quotient : K::Remainder,
                      split.axis, 32, split.period);
    if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp, arith::IndexCastOp,
            arith::IndexCastUIOp>(op)) {
      Value input = op->getOperand(0);
      if (!bits(input))
        return fail(value, "INDEX_LAYOUT_NOT_PROVEN");
      return ir.castWidth(evaluate(input, axes), bitWidth,
                          !isa<arith::ExtUIOp, arith::IndexCastUIOp>(op));
    }
    auto unsupported = [&] {
      return allowDeviceAddress ? ir.input(K::Unknown, 0, bitWidth)
                                : fail(value, "UNSUPPORTED_ADDRESS_EXPRESSION");
    };
    // Rebuild only the typed arithmetic, dropping tensor metadata and flags.
    // Preserve the source width, operand order and each no-wrap obligation.
    return llvm::TypeSwitch<Operation *, Value>(op)
        .Case<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::MinSIOp,
              arith::MaxSIOp>([&](auto binary) {
          if (isa<arith::MinSIOp, arith::MaxSIOp>(op) &&
              (!scalarBounds || isa<RankedTensorType>(value.getType())))
            return unsupported();
          Value lhs = evaluate(binary.getLhs(), axes);
          Value rhs = evaluate(binary.getRhs(), axes);
          if (raw && raw.getDefiningOp()->getOperand(0) == lhs &&
              raw.getDefiningOp()->getOperand(1) == rhs) {
            auto flags = dyn_cast<arith::ArithIntegerOverflowFlagsInterface>(
                raw.getDefiningOp());
            if (!flags ||
                (!flags.hasNoSignedWrap() && !flags.hasNoUnsignedWrap()))
              return ir.observe(raw);
          }
          return ir.combine<decltype(binary)>(lhs, rhs, bitWidth);
        })
        .Default([&](Operation *) { return unsupported(); });
  }
  // Root provenance does not depend on an integer/coordinate summary.
  // Keep pointer normalization on its separately proved path.
  Pointer pointerRecurrence(BlockArgument arg, const Axes &axes,
                            bool normalizedBool, unsigned depth) {
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    // A unit step makes the iteration count exactly iv - lower.
    if (!pointerRecurrences || !loop || arg == loop.getInductionVar() ||
        !matchPattern(loop.getStep(), m_One()))
      return {};
    // Both tied-operand queries scan iter_args. Use the verified SCF slot
    // directly, also when the same initial value appears in several slots.
    unsigned slot = arg.getArgNumber() - loop.getNumInductionVars();
    Value next = loop.getYieldedValues()[slot];
    auto advance = next.getDefiningOp<triton::AddPtrOp>();
    if (next != arg && (!advance || advance.getPtr() != arg ||
                        !loop.isDefinedOutsideOfLoop(advance.getOffset())))
      return {};
    Pointer base =
        pointer(loop.getInitArgs()[slot], axes, normalizedBool, depth + 1);
    if (!base.offset || !reason.empty() || !advance)
      return base;
    unsigned bytes = batchElementBytes(arg, normalizedBool);
    if (!bytes)
      return allowDeviceAddress ? Pointer{base.root, {}, {}} : Pointer{};
    auto id = sourceLoopID(loop);
    if (!id)
      return {};
    E iteration = ir.combine<arith::SubIOp>(
        ir.input(K::Induction, *id, bits(loop.getInductionVar())),
        evaluate(loop.getLowerBound(), {}));
    // Pointer arithmetic is summarized, not rewritten. The byte-domain
    // guard checks the complete original loop range and every pointer
    // intermediate for overflow, allocation bounds and noninterference.
    base.shift(ir, scale(ir,
                         ir.combine<arith::MulIOp>(
                             iteration, evaluate(advance.getOffset(), axes)),
                         bytes));
    return base;
  }

  Pointer pointer(Value value, const Axes &axes, bool normalizedBool = false,
                  unsigned depth = 0) {
    // A shape failure loses the offset, not the root. Continue on the same
    // pointer chain for eligible reads. This suffix consumes only the root
    // depth limit, never the remaining mask or loop arithmetic budget.
    if (!reason.empty()) {
      if (!allowDeviceAddress || depth >= kBudget)
        return {};
    } else if (!spend(value))
      return {};
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      if (arg.getOwner() == &function.getBody().front() &&
          isa<triton::PointerType>(arg.getType()))
        return {static_cast<int>(arg.getArgNumber()), ir.constant(0), {}};
      return pointerRecurrence(arg, axes, normalizedBool, depth);
    }
    Operation *op = value.getDefiningOp();
    if (auto mapped = sourceAxes(op, axes))
      return pointer(op->getOperand(0), *mapped, normalizedBool, depth + 1);
    if (auto offset = dyn_cast<triton::AddPtrOp>(op)) {
      Pointer base = pointer(offset.getPtr(), axes, normalizedBool, depth + 1);
      if (!base.offset || !reason.empty())
        return base;
      unsigned bytes = batchElementBytes(offset.getPtr(), normalizedBool);
      if (!bytes) {
        fail(value, "UNSUPPORTED_POINTER_TYPE");
        return {};
      }
      base.shift(ir, scale(ir, evaluate(offset.getOffset(), axes), bytes));
      return base;
    }
    if (isa<triton::BitcastOp>(op) &&
        isa<triton::PointerType>(getElementTypeOrSelf(op->getOperand(0))))
      return pointer(op->getOperand(0), axes,
                     normalizedBool || isBatchBoolToByteCast(op), depth + 1);
    if (isa<triton::IntToPtrOp>(op) && reason.empty()) {
      normalizedPointer = true;
      llvm::SaveAndRestore guard(allowDeviceAddress, false);
      return addressInteger(op->getOperand(0), &axes);
    }
    return {};
  }
  // Root search descends through add/sub and splat only on these numeric
  // paths. Multiplication and extension affect divisibility but cost one search
  // visit. Unknown paths, shape transforms and truncated proofs stay on the
  // ordered visitor so their original projection and first failure are
  // preserved.
  ByteSummary byteSummary(Value v, unsigned depth) {
    if (depth > 32)
      return {};
    auto key = std::make_pair(v, depth);
    if (auto it = byteSummaries.find(key); it != byteSummaries.end())
      return it->second;
    auto *op = v.getDefiningOp();
    auto child = [&](unsigned i) {
      return byteSummary(op->getOperand(i), depth + 1);
    };
    ByteSummary s;
    if (!op || !op->getNumOperands()) {
      s.cost = 1;
      APInt n;
      if (matchPattern(v, m_ConstantInt(&n)))
        s.zeros = n.countTrailingZeros();
    } else if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op)) {
      auto x = child(0), y = child(1);
      bool product = isa<arith::MulIOp>(op);
      s.zeros = product ? std::min(64u, x.zeros + y.zeros)
                        : std::min(x.zeros, y.zeros);
      if (x.cost && y.cost)
        s.cost = product ? 1 : std::min(kBudget + 1, 1 + x.cost + y.cost);
    } else if (isa<triton::SplatOp, arith::ExtSIOp, arith::ExtUIOp,
                   arith::TruncIOp>(op)) {
      s = child(0);
      if (s.cost)
        s.cost = isa<triton::SplatOp>(op) ? s.cost + 1 : 1;
      s.zeros = std::min(bits(v), s.zeros);
    }
    return byteSummaries.try_emplace(key, s).first->second;
  }

  // A memory use needs both its projected proof and the unprojected SSA
  // path. Other uses of int_to_ptr only need the latter.
  Pointer addressInteger(Value address, const Axes *axes) {
    struct Match : BatchPointerPlan {
      Pointer proof;
    };
    llvm::DenseMap<std::pair<Value, unsigned>, Match> memo;
    auto visit = [&](auto &&self, Value v, const Axes &projection,
                     unsigned depth) -> Match {
      if (axes ? (!spend(v) || bits(v) != 64) : depth > 32)
        return {};
      Operation *op = v.getDefiningOp();
      if (!op)
        return {};
      if (auto ptr = dyn_cast<triton::PtrToIntOp>(op)) {
        Pointer proof = axes ? pointer(ptr.getSrc(), projection) : Pointer{};
        if (axes && !proof)
          return {};
        unsigned bytes = depth <= 32 ? batchElementBytes(ptr.getSrc()) : 0;
        return {{ptr.getSrc(), {}, bytes >= 2 ? bytes : 0}, std::move(proof)};
      }
      if (axes || isa<triton::SplatOp>(op)) {
        auto mapped = sourceAxes(op, projection);
        if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(op) &&
            bits(op->getOperand(0)) == 64)
          mapped = projection;
        if (mapped) {
          auto path = self(self, op->getOperand(0), *mapped, depth + 1);
          if (!isa<triton::SplatOp>(op))
            path.bytes = 0;
          return path;
        }
      }
      if (!isa<arith::AddIOp, arith::SubIOp>(op))
        return {};
      // Keep the original SSA summary for the selected byte step. A short
      // provenance walk may still need a full, step-relative alignment proof.
      ByteSummary steps[2];
      auto child = [&](unsigned i) {
        Value operand = op->getOperand(i);
        auto &summary = steps[i];
        summary = byteSummary(operand, depth + 1);
        if (summary.cost && (!axes || charge(summary.cost)))
          return Match{};
        if (axes || operand.hasOneUse())
          return self(self, operand, projection, depth + 1);
        auto key = std::make_pair(operand, depth);
        if (auto it = memo.find(key); it != memo.end())
          return it->second;
        return memo.try_emplace(key, self(self, operand, {}, depth + 1))
            .first->second;
      };
      auto lhs = child(0);
      auto rhs = child(1);
      if (axes && lhs.base && rhs.base)
        fail(v, "MERGED_POINTER_ROOTS");
      bool subtract = isa<arith::SubIOp>(op);
      if (bool(lhs.base) == bool(rhs.base) || (rhs.base && subtract))
        return {};
      unsigned index = lhs.base ? 1 : 0;
      Value delta = op->getOperand(index);
      auto &path = lhs.base ? lhs : rhs;
      if (axes)
        path.proof.shift(ir, evaluate(delta, projection), subtract);
      if (path.bytes) {
        auto step = steps[index].cost ? steps[index] : byteSummary(delta, 0);
        if (step.zeros < llvm::Log2_32(path.bytes))
          path.bytes = 0;
      }
      path.byteOffsets.emplace_back(delta, subtract);
      return std::move(path);
    };
    auto path = visit(visit, address, axes ? *axes : Axes{}, 0);
    Pointer result = std::move(path.proof);
    workspace.integerAddresses[address] = std::move(path);
    return result;
  }
  E readMask(Operation *op, const Axes &axes, unsigned depth) {
    if (auto both = dyn_cast<arith::AndIOp>(op)) {
      E lhs = evaluate(both.getLhs(), axes, depth + 1);
      E rhs = evaluate(both.getRhs(), axes, depth + 1);
      return ir.combine<arith::AndIOp>(lhs, rhs, 1);
    }
    auto cmp = dyn_cast<arith::CmpIOp>(op);
    if (!cmp)
      return ir.input(K::Unknown, 0, 1);
    using P = arith::CmpIPredicate;
    auto pred = cmp.getPredicate();
    if (pred != P::slt && pred != P::ult && pred != P::eq && pred != P::sge)
      return ir.input(K::Unknown, 0, 1);
    // A data-dependent mask may use a full-box proof. An exhausted analysis
    // must decline at the original failing operation.
    E lhs = evaluate(cmp.getLhs(), axes);
    scalarBounds = true;
    E rhs = evaluate(cmp.getRhs(), axes);
    scalarBounds = false;
    if (reason == "ANALYSIS_BUDGET_EXCEEDED")
      return {};
    if (!reason.empty()) {
      reason = {};
      operation = nullptr;
      return ir.input(K::Unknown, 0, 1);
    }
    unsigned width = bits(cmp.getLhs());
    if (pred == P::sge) {
      // Canonical block-pointer lower bound x >= 0 is exactly -1 < x.
      // Keep the original device predicate; this only exposes its meaning
      // to the byte-domain proof. Never subtract one from an arbitrary bound.
      if (literal(rhs) != 0)
        return ir.input(K::Unknown, 0, 1);
      return ir.make<arith::CmpIOp>(P::slt, ir.constant(-1, width), lhs);
    }
    return ir.make<arith::CmpIOp>(pred, lhs, rhs);
  }

  BatchResult<std::shared_ptr<const BatchFacts>>
  collect(Operation *fallbackLocation) {
    using Result = BatchResult<std::shared_ptr<const BatchFacts>>;
    SmallVector<BatchFacts::Access, 0> accesses;
    SmallVector<BatchLoopFact, 0> table;
    DenseMap<unsigned, unsigned> loopCosts;
    for (Operation *op : workspace.sourceAccesses()) {
      auto load = dyn_cast<triton::LoadOp>(op);
      auto store = dyn_cast<triton::StoreOp>(op);
      if (load ? !load.getBoundaryCheck().empty() || load.getPadding()
               : !store.getBoundaryCheck().empty()) {
        reason = "UNNORMALIZED_BOUNDARY_CHECK";
        operation = op;
        break;
      }
      if (load && load.getMask() && !load.getOther()) {
        reason = "MASKED_LOAD_REQUIRES_OTHER";
        operation = op;
        break;
      }
      Value ptr = load ? load.getPtr() : store.getPtr();
      Value predicate = load ? load.getMask() : store.getMask();
      bool write = !!store, isVolatile = load && load.getIsVolatile();
      budget = kBudget;
      Axes axes;
      SmallVector<int64_t> shape;
      if (auto type = dyn_cast<RankedTensorType>(ptr.getType())) {
        if (type.getRank() > 8) {
          fail(ptr, "ANALYSIS_BUDGET_EXCEEDED");
          break;
        }
        shape = llvm::to_vector(type.getShape());
        for (auto [axis, extent] : llvm::enumerate(shape))
          axes.push_back(ir.input(K::Coordinate, axis, 32, extent));
      }
      normalizedPointer = false;
      allowDeviceAddress = !write && !isVolatile;
      Pointer base = pointer(ptr, axes);
      bool deviceAddress = ir.uses(base.offset).unknown;
      if (base && allowDeviceAddress && !normalizedPointer &&
          (!base.offset || !reason.empty()) &&
          reason != "ANALYSIS_BUDGET_EXCEEDED" &&
          reason != "UNSUPPORTED_POINTER_TYPE" &&
          reason != "INDEX_LAYOUT_NOT_PROVEN") {
        reason = {};
        operation = nullptr;
        deviceAddress = true;
      }
      allowDeviceAddress = false;
      if (deviceAddress)
        base = {base.root, {}, {}};
      if (!base)
        fail(ptr, "UNKNOWN_POINTER_ROOT");
      unsigned bytes = batchElementBytes(ptr);
      if (!bytes)
        fail(ptr, "UNSUPPORTED_POINTER_TYPE");
      if (!reason.empty())
        break;
      SmallVector<unsigned, 0> loops;
      // Preserve innermost-first IDs and charge the same budget per access.
      for (auto loop = op->getParentOfType<scf::ForOp>(); loop;
           loop = loop->getParentOfType<scf::ForOp>()) {
        auto id = sourceLoopID(loop);
        if (!id)
          break;
        loops.push_back(*id);
        auto [entry, fresh] = loopCosts.try_emplace(*id);
        if (!fresh && charge(entry->second))
          continue;
        unsigned before = budget;
        BatchLoopFact fact{*id,
                           bits(loop.getInductionVar()),
                           evaluate(loop.getLowerBound(), {}),
                           evaluate(loop.getUpperBound(), {}),
                           evaluate(loop.getStep(), {}),
                           batchLoopCarriesValues(loop),
                           storage};
        if (fresh) {
          entry->second = before - budget;
          table.push_back(std::move(fact));
        }
      }
      if (missingLoop)
        break;
      E predicateMask = evaluate(predicate, axes, 0);
      if (!reason.empty())
        break;
      accesses.push_back(
          {base.root, bytes, write, std::move(shape), std::move(base.offset),
           std::move(predicateMask), std::move(base.checks), std::move(loops),
           isVolatile, deviceAddress, normalizedPointer,
           static_cast<int64_t>(load ? load.getCache() : store.getCache()),
           static_cast<int64_t>(load ? load.getEvict() : store.getEvict())});
    }
    if (missingLoop)
      return Result::error(snapshotBatchDiagnostic(
          missingLoop, "source", "MISSING_BATCH_SOURCE_LOOP"));
    if (!reason.empty())
      return Result::decline(snapshotBatchDiagnostic(
          operation ? operation : fallbackLocation, "source", reason));
    if (!workspace.validSourceMapping(accesses.size()))
      return Result::error(snapshotBatchDiagnostic(
          fallbackLocation, "source", "INVALID_BATCH_SOURCE_MAPPING"));
    if (accesses.empty())
      return Result::decline(snapshotBatchDiagnostic(fallbackLocation, "source",
                                                     "NO_MEMORY_ACCESSES"));
    // Complete casts that no memory operation consumed.
    for (auto &entry : workspace.integerAddresses)
      if (!entry.second.base)
        addressInteger(entry.first, nullptr);
    jointScalarStoreEffects(function, ir, accesses, workspace.sourceAccesses());
    auto frozen = BatchFacts::createChecked(std::move(accesses),
                                            std::move(table), storage);
    if (!frozen)
      return Result::error(
          {"INVALID_BATCH_FACT_INDEX", "source", {}, {}, {}, {}});
    return Result::success(
        std::make_shared<const BatchFacts>(std::move(*frozen)));
  }
};
} // namespace

// Most TTIR uses no index values. Parse the device layout on the first
// scalar index and keep only the validated width for this source generation.
bool BatchRewriteWorkspace::proveIndexLayout(ModuleOp module) {
  if (indexBits)
    return true;
  auto attr = module->getAttrOfType<StringAttr>("llvm.data_layout");
  if (!attr)
    return false;
  auto layout =
      llvm::expectedToOptional(llvm::DataLayout::parse(attr.getValue()));
  if (layout && layout->getIndexSizeInBits(0) == 64)
    indexBits = 64;
  return indexBits == 64;
}

void BatchRewriteWorkspace::recordSource(Operation *op) {
  if (isa<triton::ReduceOp, triton::ScanOp>(op))
    aggregations.push_back(op);
  else if (isa<scf::ForOp>(op))
    recordLoop(op, loopIDs.size());
  else if (isa<triton::LoadOp, triton::StoreOp>(op))
    recordAccess(op);
  else if (auto cast = dyn_cast<triton::IntToPtrOp>(op))
    integerAddresses.try_emplace(cast.getSrc());
}

BatchResult<std::shared_ptr<const BatchFacts>>
BatchRewriteWorkspace::collectBatchFacts(triton::FuncOp function,
                                         bool pointerRecurrences,
                                         Operation *fallbackLocation) {
  return AccessAnalysis{function, indexBits, *this, pointerRecurrences}.collect(
      fallbackLocation);
}
} // namespace mlir::triton::cfg
