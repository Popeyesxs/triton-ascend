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

// Only adjacent unconditional scalar stores may share an alias hull.
// Keep each member's original pointer checks and effect identity.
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
  for (auto &[base, members] : groups) {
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
    int64_t count = members.size();
    leader.joint.width = count;
    leader.joint.offset = ir.combine<arith::AddIOp>(
        leader.byteOffset,
        scale(ir, ir.input(K::Coordinate, 0, 32, count), leader.bytes));
    // False suppresses only redundant alias hulls after arithmetic validation.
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
  DenseMap<Value, SmallVector<Summary, 0>> summaries{};
  DenseMap<std::pair<Value, unsigned>, unsigned> alignment{};
  llvm::StringRef reason{};
  Operation *operation = nullptr;

  bool spend(Value value) {
    if (reason.empty() && !charge(1))
      fail(value, "ANALYSIS_BUDGET_EXCEEDED");
    return reason.empty();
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
    return isa<IntegerType>(type) ? type.getIntOrFloatBitWidth()
           : type.isIndex()       ? indexBits
                                  : 0;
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
    if (axes.size() != result.getShape().size()) {
      fail(op->getResult(0), "INVALID_INDEX_AXIS_MAP");
      return Axes{};
    }
    if (auto trans = dyn_cast<triton::TransOp>(op))
      return triton::applyPermutation(
          axes, triton::inversePermutation(trans.getOrder()));
    Axes mapped = axes;
    if (auto expand = dyn_cast<triton::ExpandDimsOp>(op))
      mapped.erase(mapped.begin() + expand.getAxis());
    else if (isa<triton::BroadcastOp>(op)) {
      for (auto [coordinate, extent] :
           llvm::zip_equal(mapped, source.getShape()))
        if (extent == 1)
          coordinate = ir.constant(0);
    } else if (source.getShape() != result.getShape()) {
      if (source.getNumElements() == 1)
        return Axes(source.getRank(), ir.constant(0));
      if (source.getRank() != 1 || op->hasAttr("allow_reorder")) {
        fail(op->getResult(0), "UNSUPPORTED_INDEX_RESHAPE");
        return Axes{};
      }
      E linear = ir.constant(0);
      for (auto [extent, axis] : llvm::zip_equal(result.getShape(), axes))
        linear = ir.combine<arith::AddIOp>(scale(ir, linear, extent), axis);
      return Axes{linear};
    }
    return mapped;
  }
  E evaluate(Value value, const Axes &axes,
             std::optional<unsigned> depth = {}) {
    if (!value || !reason.empty())
      return {};
    // Only known numeric values cross the device-address policy. Charging
    // expanded occurrences preserves the first failure on a short budget.
    bool shared = !value.hasOneUse();
    if (shared)
      for (const auto &s : summaries[value])
        if (s.maskDepth == depth && s.scalarBounds == scalarBounds &&
            axes == s.axes &&
            (s.deviceAddress == allowDeviceAddress ||
             (!depth && !ir.uses(s.result).unknown)) &&
            charge(s.cost))
          return s.result;
    unsigned before = budget;
    Value result = spend(value) ? read(value, axes, depth) : Value{};
    if (shared && result && reason.empty() && !missingLoop)
      summaries[value].push_back({axes, depth, scalarBounds, allowDeviceAddress,
                                  before - budget, result});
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
    auto *source = raw ? raw.getDefiningOp() : nullptr;
    using Eq = OperationEquivalence;
    if (!source || !source->getRawDictionaryAttrs().empty() ||
        !Eq::isEquivalentTo(source, op, Eq::ignoreValueEquivalence, nullptr,
                            Eq::IgnoreLocations))
      raw = {};
    if (auto n = literal(value))
      return ir.constant(*n, bitWidth,
                         raw && scalarBits(raw) == bitWidth ? raw : Value{});
    if (auto mapped = sourceAxes(op, axes)) {
      if (depth)
        ++*depth;
      return evaluate(op->getOperand(0), *mapped, depth);
    }
    if (depth)
      return readMask(op, axes, *depth);
    if (auto pid = dyn_cast<triton::GetProgramIdOp>(op))
      return ir.input(K::Program, pid.getAxisAsInt(), 32, 0, raw);
    if (auto grid = dyn_cast<triton::GetNumProgramsOp>(op))
      return ir.input(K::Grid, grid.getAxisAsInt(), 32, 0, raw);
    if (auto range = dyn_cast<triton::MakeRangeOp>(op)) {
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
    bool limit = scalarBounds && !isa<RankedTensorType>(value.getType()) &&
                 isa<arith::MinSIOp, arith::MaxSIOp>(op);
    if (!limit && !isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op))
      return allowDeviceAddress ? ir.input(K::Unknown, 0, bitWidth)
                                : fail(value, "UNSUPPORTED_ADDRESS_EXPRESSION");
    // Read both operands in source order, even for commutative operations.
    Value lhs = evaluate(op->getOperand(0), axes);
    Value rhs = evaluate(op->getOperand(1), axes);
    return ir.binary(op->getName().getStringRef(), lhs, rhs, bitWidth, raw);
  }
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
    // The guard checks every pointer intermediate over the full loop.
    Value step = evaluate(advance.getOffset(), axes);
    base.shift(ir,
               scale(ir, ir.combine<arith::MulIOp>(iteration, step), bytes));
    return base;
  }

  Pointer pointer(Value value, const Axes &axes, bool normalizedBool = false,
                  unsigned depth = 0) {
    // After a shape failure, eligible reads may still recover the root.
    // This suffix consumes only the root depth limit.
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
  // Alignment starts at each selected byte step, never at the pointer root.
  // Narrowing and multiplication affect alignment but hide pointer provenance.
  unsigned byteZeros(Value v, unsigned depth = 0) {
    if (depth > 32)
      return 0;
    auto key = std::make_pair(v, depth);
    if (auto it = alignment.find(key); it != alignment.end())
      return it->second;
    auto *op = v.getDefiningOp();
    APInt n;
    if (!op || !op->getNumOperands())
      return matchPattern(v, m_ConstantInt(&n)) ? n.countTrailingZeros() : 0;
    auto child = [&](unsigned i) {
      return byteZeros(op->getOperand(i), depth + 1);
    };
    unsigned zeros = 0;
    if (isa<arith::MulIOp>(op))
      zeros = std::min(64u, child(0) + child(1));
    else if (isa<arith::AddIOp, arith::SubIOp>(op)) {
      zeros = child(0);
      if (zeros)
        zeros = std::min(zeros, child(1));
    } else if (isa<triton::SplatOp, arith::ExtSIOp, arith::ExtUIOp,
                   arith::TruncIOp>(op))
      zeros = std::min(bits(v), child(0));
    return alignment.try_emplace(key, zeros).first->second;
  }

  // A memory use needs both its projected proof and the unprojected SSA
  // path. Other uses of int_to_ptr only need the latter.
  Pointer addressInteger(Value address, const Axes *axes) {
    struct Match : BatchPointerPlan {
      Pointer proof;
    };
    struct Entry {
      Match path;
      Axes axes;
      unsigned cost;
    };
    DenseMap<std::pair<Value, unsigned>, Entry> memo;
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
      // Only splat preserves the original byte steps. Other shape
      // changes may still have a legal projected address for the guard.
      if (auto splat = dyn_cast<triton::SplatOp>(op))
        return self(self, splat.getSrc(), {}, depth + 1);
      if (axes) {
        auto mapped = isa<arith::IndexCastOp, arith::IndexCastUIOp>(op) &&
                              bits(op->getOperand(0)) == 64
                          ? std::optional<Axes>(projection)
                          : sourceAxes(op, projection);
        if (mapped) {
          auto path = self(self, op->getOperand(0), *mapped, depth + 1);
          path.bytes = 0;
          return path;
        }
      }
      if (!isa<arith::AddIOp, arith::SubIOp>(op))
        return {};
      // A short budget must visit the failing operand in source order.
      auto child = [&](unsigned i) -> Match {
        Value operand = op->getOperand(i);
        if (operand.hasOneUse())
          return self(self, operand, projection, depth + 1);
        auto key = std::make_pair(operand, depth);
        if (auto it = memo.find(key); it != memo.end() &&
                                      it->second.axes == projection &&
                                      charge(it->second.cost))
          return it->second.path;
        unsigned before = budget;
        auto path = self(self, operand, projection, depth + 1);
        if (reason.empty())
          memo.try_emplace(key, Entry{path, projection, before - budget});
        return path;
      };
      auto lhs = child(0);
      auto rhs = child(1);
      if (axes && lhs.base && rhs.base)
        fail(v, "MERGED_POINTER_ROOTS");
      bool subtract = isa<arith::SubIOp>(op);
      if (bool(lhs.base) == bool(rhs.base) || (rhs.base && subtract))
        return {};
      Value delta = op->getOperand(lhs.base ? 1 : 0);
      auto &path = lhs.base ? lhs : rhs;
      if (axes)
        path.proof.shift(ir, evaluate(delta, projection), subtract);
      path.byteOffsets.emplace_back(delta, subtract);
      return std::move(path);
    };
    auto path = visit(visit, address, axes ? *axes : Axes{}, 0);
    Pointer result = std::move(path.proof);
    auto &original = workspace.integerAddresses[address];
    if (!original.base && path.base && reason.empty()) {
      if (path.bytes && llvm::any_of(path.byteOffsets, [&](const auto &step) {
            return byteZeros(step.first) < llvm::Log2_32(path.bytes);
          }))
        path.bytes = 0;
      original = std::move(path);
    }
    return result;
  }
  E readMask(Operation *op, const Axes &axes, unsigned depth) {
    if (auto both = dyn_cast<arith::AndIOp>(op)) {
      E lhs = evaluate(both.getLhs(), axes, depth + 1);
      E rhs = evaluate(both.getRhs(), axes, depth + 1);
      return ir.combine<arith::AndIOp>(lhs, rhs, 1);
    }
    auto cmp = dyn_cast<arith::CmpIOp>(op);
    using P = arith::CmpIPredicate;
    constexpr P supported[] = {P::slt, P::ult, P::eq, P::sge};
    if (!cmp || !llvm::is_contained(supported, cmp.getPredicate()))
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
    if (cmp.getPredicate() == P::sge) {
      // Canonical block-pointer lower bound x >= 0 is exactly -1 < x.
      // Keep the original device predicate; this only exposes its meaning
      // to the byte-domain proof. Never subtract one from an arbitrary bound.
      if (literal(rhs) != 0)
        return ir.input(K::Unknown, 0, 1);
      return ir.make<arith::CmpIOp>(P::slt, ir.constant(-1, bits(cmp.getLhs())),
                                    lhs);
    }
    return ir.make<arith::CmpIOp>(cmp.getPredicate(), lhs, rhs);
  }

  BatchResult<std::shared_ptr<const BatchFacts>>
  collect(Operation *fallbackLocation) {
    using Result = BatchResult<std::shared_ptr<const BatchFacts>>;
    SmallVector<BatchFacts::Access, 0> accesses;
    SmallVector<BatchLoopFact, 0> table;
    DenseMap<unsigned, unsigned> loopCosts;
    for (Operation *op : workspace.sourceAccesses()) {
      const auto memory = batchMemoryAccess(op);
      if (memory.hasBoundary ||
          (!memory.write && memory.mask && !memory.other)) {
        reason = memory.hasBoundary ? "UNNORMALIZED_BOUNDARY_CHECK"
                                    : "MASKED_LOAD_REQUIRES_OTHER";
        operation = op;
        break;
      }
      Value ptr = memory.ptr;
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
      allowDeviceAddress = !memory.write && !memory.isVolatile;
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
        auto lower = evaluate(loop.getLowerBound(), {});
        auto upper = evaluate(loop.getUpperBound(), {});
        auto step = evaluate(loop.getStep(), {});
        if (fresh) {
          entry->second = before - budget;
          table.push_back({*id, bits(loop.getInductionVar()), lower, upper,
                           step, batchLoopCarriesValues(loop), storage});
        }
      }
      if (missingLoop)
        break;
      E predicateMask = evaluate(memory.mask, axes, 0);
      if (!reason.empty())
        break;
      accesses.push_back({base.root, bytes, memory.write, std::move(shape),
                          base.offset, predicateMask, std::move(base.checks),
                          std::move(loops), memory.isVolatile, deviceAddress,
                          normalizedPointer, memory.cache, memory.evict});
    }
    auto diagnostic = [&](Operation *op, StringRef why) {
      return snapshotBatchDiagnostic(op ? op : fallbackLocation, "source", why);
    };
    if (missingLoop)
      return Result::error(
          diagnostic(missingLoop, "MISSING_BATCH_SOURCE_LOOP"));
    if (!reason.empty())
      return Result::decline(diagnostic(operation, reason));
    if (!workspace.validSourceMapping(accesses.size()))
      return Result::error(diagnostic(nullptr, "INVALID_BATCH_SOURCE_MAPPING"));
    if (accesses.empty())
      return Result::decline(diagnostic(nullptr, "NO_MEMORY_ACCESSES"));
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
  if (isa<scf::ForOp>(op))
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
