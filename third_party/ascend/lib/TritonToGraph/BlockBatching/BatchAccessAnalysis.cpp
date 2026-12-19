// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchAnalyzer.h"
#include "TritonToGraph/BlockBatching/BatchLoopForm.h"
#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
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

// Keep scalar-only checks distinct from the splat-aware address matcher.
IntegerAttr scalarConstant(Value value) {
  auto c = value.getDefiningOp<arith::ConstantOp>();
  return c ? dyn_cast<IntegerAttr>(c.getValue()) : IntegerAttr{};
}

// One convex hull per scalar column falsely aliases interleaved row fields.
// Group only unconditional, adjacent fields of the same scalar SSA pointer.
// The IR and layout access IDs remain unchanged; only the proof is normalized.
SmallVector<BatchFacts::EffectSlot, 0>
jointScalarStoreEffects(triton::FuncOp function, BatchProjection &ir,
                        ArrayRef<BatchFacts::Access> accesses,
                        ArrayRef<Operation *> sources) {
  SmallVector<BatchFacts::EffectSlot, 0> effects(accesses.size());
  llvm::DenseMap<Value, SmallVector<std::pair<int64_t, unsigned>>> groups;
  for (auto [id, fact] : llvm::enumerate(accesses)) {
    auto store = dyn_cast<triton::StoreOp>(sources[id]);
    if (!store || store->getParentOp() != function.getOperation() ||
        store.getMask() || !fact.shape.empty() || !fact.loopIDs.empty() ||
        fact.isVolatile)
      continue;
    Value base = store.getPtr();
    int64_t column = 0;
    if (auto addptr = base.getDefiningOp<triton::AddPtrOp>()) {
      if (auto attr = scalarConstant(addptr.getOffset())) {
        column = attr.getInt();
        base = addptr.getPtr();
      }
    }
    groups[base].push_back({column, static_cast<unsigned>(id)});
  }
  for (auto &entry : groups) {
    auto &members = entry.second;
    if (members.size() < 2 || members.size() > 64)
      continue;
    llvm::sort(members);
    unsigned first = members.front().second;
    const auto &leader = accesses[first];
    bool contiguous = true;
    for (auto [column, member] : llvm::enumerate(members)) {
      const auto &fact = accesses[member.second];
      contiguous &= member.first == static_cast<int64_t>(column) &&
                    fact.root == leader.root && fact.bytes == leader.bytes;
    }
    if (!contiguous)
      continue;
    // Existing ByteDomain joint injectivity still rejects short row strides,
    // repeated grid axes and aliases with all other read/write effects.
    auto &joint = effects[first];
    int64_t count = members.size();
    joint.jointWidth = count;
    joint.offset = ir.combine<arith::AddIOp>(
        leader.byteOffset,
        scale(ir, ir.input(K::Coordinate, 0, 32, count), leader.bytes));
    // Keep member slots and original address/pointer checks. False suppresses
    // only redundant alias hulls, after the guard checks their arithmetic.
    for (auto member : llvm::drop_begin(members))
      effects[member.second].mask = ir.constant(0, 1);
  }
  return effects;
}
} // namespace

bool BatchAnalyzer::spend(Value value) {
  if (!reason.empty())
    return false;
  if (budget) {
    --budget;
    return true;
  }
  fail(value, "ANALYSIS_BUDGET_EXCEEDED");
  return false;
}
void BatchAnalyzer::fail(Value value, llvm::StringRef why) {
  if (!reason.empty())
    return;
  reason = why.str();
  operation =
      value.getDefiningOp() ? value.getDefiningOp() : function.getOperation();
}
std::optional<unsigned> BatchAnalyzer::sourceLoopID(Operation *loop) {
  auto id = workspace.loopID(loop);
  if (!id && !missingLoop)
    missingLoop = loop;
  return id;
}
unsigned BatchAnalyzer::bits(Value value) {
  Type type = getElementTypeOrSelf(value);
  if (auto integer = dyn_cast<IntegerType>(type))
    return integer.getWidth();
  return type.isIndex() ? indexBits : 0;
}
std::optional<Axes> BatchAnalyzer::sourceAxes(Operation *op, const Axes &axes) {
  if (isa<triton::SplatOp>(op))
    return Axes{};
  if (!isa<triton::ExpandDimsOp, triton::BroadcastOp, triton::TransOp,
           triton::ReshapeOp, triton::UnsplatOp>(op))
    return std::nullopt;
  auto source = cast<RankedTensorType>(op->getOperand(0).getType());
  if (isa<triton::UnsplatOp>(op))
    return Axes(source.getRank(), constant(0));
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
        mapped[axis] = constant(0);
  } else if (auto trans = dyn_cast<triton::TransOp>(op)) {
    return triton::applyPermutation(
        axes, triton::inversePermutation(trans.getOrder()));
  } else if (source.getShape() != result.getShape()) {
    if (source.getNumElements() == 1)
      return Axes(source.getRank(), constant(0));
    if (source.getRank() != 1 || op->hasAttr("allow_reorder")) {
      fail(op->getResult(0), "UNSUPPORTED_INDEX_RESHAPE");
      return Axes{};
    }
    E linear = constant(0);
    for (auto [axis, extent] : llvm::enumerate(result.getShape()))
      linear = ir.combine<arith::AddIOp>(scale(ir, linear, extent), axes[axis]);
    return Axes{std::move(linear)};
  }
  return mapped;
}
// Value fixes the type and data layout in this source. Projections and the
// evaluation mode can differ, even for two uses in the same access.
E BatchAnalyzer::evaluate(Value value, const Axes &axes,
                          std::optional<unsigned> maskDepth) {
  if (!value || !reason.empty())
    return {};
  auto read = [&] {
    return maskDepth ? readMask(value, axes, *maskDepth)
                     : readInteger(value, axes);
  };
  if (value.hasOneUse())
    return read();
  for (const Summary &s : summaries[value]) {
    if (s.maskDepth == maskDepth && s.scalarBounds == scalarBounds &&
        s.deviceAddress == allowDeviceAddress && budget >= s.cost &&
        axes == s.axes) {
      budget -= s.cost;
      return s.result;
    }
  }
  // Replay a short budget to preserve the first failing operand. Recursive
  // evaluation may grow the table, so reacquire the bucket afterwards.
  unsigned before = budget;
  E result = read();
  if (result && reason.empty() && !missingLoop)
    summaries[value].push_back({axes, maskDepth, scalarBounds,
                                allowDeviceAddress, before - budget, result});
  return result;
}

E BatchAnalyzer::readInteger(Value value, const Axes &axes) {
  if (!spend(value))
    return {};
  unsigned bitWidth = bits(value);
  if (!bitWidth) {
    fail(value, "NON_INTEGER_ADDRESS");
    return {};
  }
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (arg.getOwner() == &function.getBody().front())
      return ir.input(K::Argument, arg.getArgNumber(), bitWidth);
    if (auto loop = scf::getForInductionVarOwner(arg)) {
      auto id = sourceLoopID(loop);
      return id ? ir.input(K::Induction, *id, bitWidth) : Value{};
    }
    fail(value, "UNSUPPORTED_INDEX_CAPTURE");
    return {};
  }
  Operation *op = value.getDefiningOp();
  if (auto c = dyn_cast<arith::ConstantOp>(op)) {
    APInt n;
    if (matchPattern(c.getValue(), m_ConstantInt(&n)))
      return constant(n.getSExtValue(), bitWidth);
  } else if (auto pid = dyn_cast<triton::GetProgramIdOp>(op)) {
    return ir.input(K::Program, static_cast<int64_t>(pid.getAxis()), 32);
  } else if (auto grid = dyn_cast<triton::GetNumProgramsOp>(op)) {
    return ir.input(K::Grid, static_cast<int64_t>(grid.getAxis()), 32);
  } else if (auto range = dyn_cast<triton::MakeRangeOp>(op)) {
    if (axes.size() != 1) {
      fail(value, "INVALID_INDEX_AXIS_MAP");
      return {};
    }
    return ir.range(range.getStart(), axes[0]);
  } else if (auto mapped = sourceAxes(op, axes)) {
    return integer(op->getOperand(0), *mapped);
  } else {
    if (isa<arith::DivSIOp, arith::RemSIOp>(op)) {
      auto pid = op->getOperand(0).getDefiningOp<triton::GetProgramIdOp>();
      auto amount = scalarConstant(op->getOperand(1));
      // Original program IDs are nonnegative. The runtime proof splits
      // p = quotient * divisor + remainder only for complete rectangles.
      // General signed division, nested quotients and tensor divisors stay
      // outside the affine access model.
      if (pid && amount && amount.getInt() > 0 && bitWidth == 32)
        return ir.input(isa<arith::DivSIOp>(op) ? K::Quotient : K::Remainder,
                        static_cast<int64_t>(pid.getAxis()), 32,
                        amount.getInt());
    }
    if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op) ||
        (scalarBounds && !isa<RankedTensorType>(value.getType()) &&
         isa<arith::MinSIOp, arith::MaxSIOp>(op))) {
      // Freeze the original width and operand order before affine folding.
      E lhs = integer(op->getOperand(0), axes);
      E rhs = integer(op->getOperand(1), axes);
      return ir.binary(op, bitWidth, lhs, rhs);
    }
    if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp, arith::IndexCastOp,
            arith::IndexCastUIOp>(op)) {
      Value input = op->getOperand(0);
      unsigned before = bits(input);
      if (!before) {
        fail(value, "INDEX_LAYOUT_NOT_PROVEN");
        return {};
      }
      return ir.castWidth(integer(input, axes), bitWidth,
                          !isa<arith::ExtUIOp, arith::IndexCastUIOp>(op));
    }
  }
  if (allowDeviceAddress)
    return ir.input(K::Unknown, 0, bitWidth);
  fail(value, "UNSUPPORTED_ADDRESS_EXPRESSION");
  return {};
}
// Root provenance does not depend on an integer/coordinate summary.
// Keep pointer normalization on its separately proved path.
std::optional<std::pair<Value, Value>>
BatchAnalyzer::pointerRecurrence(BlockArgument arg) {
  if (!pointerRecurrences)
    return std::nullopt;
  auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
  if (!loop || arg == loop.getInductionVar())
    return std::nullopt;
  // A unit step makes the iteration count exactly iv - lower.
  auto step = scalarConstant(loop.getStep());
  if (!step || step.getInt() != 1)
    return std::nullopt;
  // Both tied-operand queries scan iter_args. Use the verified SCF slot
  // directly, also when the same initial value appears in several slots.
  unsigned slot = arg.getArgNumber() - loop.getNumInductionVars();
  Value initial = loop.getInitArgs()[slot];
  Value next = loop.getYieldedValues()[slot];
  if (next == arg)
    return std::make_pair(initial, Value{});
  auto advance = next.getDefiningOp<triton::AddPtrOp>();
  if (!advance || advance.getPtr() != arg ||
      !loop.isDefinedOutsideOfLoop(advance.getOffset()))
    return std::nullopt;
  return std::make_pair(initial, advance.getOffset());
}

int BatchAnalyzer::rootOnly(Value value, unsigned &remaining) {
  if (!remaining)
    return -1;
  --remaining;
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (arg.getOwner() == &function.getBody().front() &&
        isa<triton::PointerType>(arg.getType()))
      return static_cast<int>(arg.getArgNumber());
    if (auto recurrence = pointerRecurrence(arg))
      return rootOnly(recurrence->first, remaining);
    return -1;
  }
  auto *op = value.getDefiningOp();
  if (!op)
    return -1;
  if (isa<triton::AddPtrOp, triton::SplatOp, triton::ExpandDimsOp,
          triton::BroadcastOp, triton::ReshapeOp, triton::TransOp,
          triton::UnsplatOp, triton::BitcastOp>(op))
    return rootOnly(op->getOperand(0), remaining);
  return -1;
}
void BatchAnalyzer::Pointer::shift(BatchProjection &ir, E change,
                                   bool subtract) {
  offset = subtract ? ir.combine<arith::SubIOp>(offset, change)
                    : ir.combine<arith::AddIOp>(offset, change);
  checks.push_back(offset);
}

BatchAnalyzer::Pointer BatchAnalyzer::pointer(Value value, const Axes &axes,
                                              bool normalizedBool) {
  if (!spend(value))
    return {};
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (arg.getOwner() == &function.getBody().front() &&
        isa<triton::PointerType>(arg.getType()))
      return {static_cast<int>(arg.getArgNumber()), constant(0), {}};
    if (auto recurrence = pointerRecurrence(arg)) {
      Pointer base = pointer(recurrence->first, axes, normalizedBool);
      if (!base || !recurrence->second)
        return base;
      auto loop = cast<scf::ForOp>(arg.getOwner()->getParentOp());
      unsigned bytes = batchElementBytes(arg, normalizedBool);
      if (!bytes)
        return {};
      auto id = sourceLoopID(loop);
      if (!id)
        return {};
      E iteration = ir.combine<arith::SubIOp>(
          ir.input(K::Induction, *id, bits(loop.getInductionVar())),
          integer(loop.getLowerBound(), {}));
      // Pointer arithmetic is summarized, not rewritten. The byte-domain
      // guard checks the complete original loop range and every pointer
      // intermediate for overflow, allocation bounds and noninterference.
      base.shift(ir, scale(ir,
                           ir.combine<arith::MulIOp>(
                               iteration, integer(recurrence->second, axes)),
                           bytes));
      return base;
    }
  }
  Operation *op = value.getDefiningOp();
  if (!op)
    return {};
  if (auto mapped = sourceAxes(op, axes))
    return pointer(op->getOperand(0), *mapped, normalizedBool);
  if (auto offset = dyn_cast<triton::AddPtrOp>(op)) {
    Pointer base = pointer(offset.getPtr(), axes, normalizedBool);
    if (!base)
      return {};
    unsigned bytes = batchElementBytes(offset.getPtr(), normalizedBool);
    if (!bytes) {
      fail(value, "UNSUPPORTED_POINTER_TYPE");
      return {};
    }
    base.shift(ir, scale(ir, integer(offset.getOffset(), axes), bytes));
    return base;
  }
  if (isa<triton::BitcastOp>(op) &&
      isa<triton::PointerType>(getElementTypeOrSelf(op->getOperand(0))))
    return pointer(op->getOperand(0), axes,
                   normalizedBool || isBatchBoolToByteCast(op));
  if (isa<triton::IntToPtrOp>(op)) {
    normalizedPointer = true;
    llvm::SaveAndRestore guard(allowDeviceAddress, false);
    return addressInteger(op->getOperand(0), &axes);
  }
  return {};
}
// Root search descends through add/sub and splat only on these numeric
// paths. Multiplication and extension affect divisibility but cost one search
// visit. Unknown paths, shape transforms and truncated proofs stay on the
// ordered visitor so their original projection and first failure are preserved.
BatchAnalyzer::ByteSummary BatchAnalyzer::byteSummary(Value v, unsigned depth) {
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
  APInt n;
  if (!op || !op->getNumOperands()) {
    s.cost = 1;
    if (matchPattern(v, m_ConstantInt(&n)))
      s.zeros = n.countTrailingZeros();
  } else if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op)) {
    auto x = child(0), y = child(1);
    bool product = isa<arith::MulIOp>(op);
    s.zeros =
        product ? std::min(64u, x.zeros + y.zeros) : std::min(x.zeros, y.zeros);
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
BatchAnalyzer::Pointer BatchAnalyzer::addressInteger(Value address,
                                                     const Axes *axes) {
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
    auto child = [&](Value operand) {
      auto summary = byteSummary(operand, depth + 1);
      // Replay short budgets in source order instead of rejecting at a
      // cached parent, which would change the diagnostic operation.
      if (summary.cost && (!axes || budget >= summary.cost)) {
        if (axes)
          budget -= summary.cost;
        return Match{};
      }
      if (axes || operand.hasOneUse())
        return self(self, operand, projection, depth + 1);
      auto key = std::make_pair(operand, depth);
      if (auto it = memo.find(key); it != memo.end())
        return it->second;
      return memo.try_emplace(key, self(self, operand, {}, depth + 1))
          .first->second;
    };
    auto lhs = child(op->getOperand(0));
    auto rhs = child(op->getOperand(1));
    if (axes && lhs.base && rhs.base)
      fail(v, "MERGED_POINTER_ROOTS");
    bool subtract = isa<arith::SubIOp>(op);
    if (bool(lhs.base) == bool(rhs.base) || (rhs.base && subtract))
      return {};
    Value delta = op->getOperand(lhs.base ? 1 : 0);
    auto &path = lhs.base ? lhs : rhs;
    if (axes)
      path.proof.shift(ir, integer(delta, projection), subtract);
    if (path.bytes) {
      auto summary = byteSummary(delta, depth + 1);
      // The alignment depth limit is relative to each byte step.
      if (!summary.cost)
        summary = byteSummary(delta, 0);
      if (summary.zeros < llvm::Log2_32(path.bytes))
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
E BatchAnalyzer::readMask(Value value, const Axes &axes, unsigned depth) {
  if (!spend(value))
    return {};
  if (depth >= 256) {
    fail(value, "ANALYSIS_BUDGET_EXCEEDED");
    return {};
  }
  Operation *op = value.getDefiningOp();
  if (!op)
    return ir.input(K::Unknown, 0, 1);
  APInt n;
  if (isa<arith::ConstantOp>(op) && matchPattern(op, m_ConstantInt(&n)))
    return ir.constant(!n.isZero(), 1);
  if (auto mapped = sourceAxes(op, axes))
    return mask(op->getOperand(0), *mapped, depth + 1);
  if (auto both = dyn_cast<arith::AndIOp>(op)) {
    E lhs = mask(both.getLhs(), axes, depth + 1);
    E rhs = mask(both.getRhs(), axes, depth + 1);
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
  E lhs = integer(cmp.getLhs(), axes);
  scalarBounds = true;
  E rhs = integer(cmp.getRhs(), axes);
  scalarBounds = false;
  if (reason == "ANALYSIS_BUDGET_EXCEEDED")
    return {};
  if (!reason.empty()) {
    reason.clear();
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
    return ir.make<arith::CmpIOp>(P::slt, constant(-1, width), lhs);
  }
  return ir.make<arith::CmpIOp>(pred, lhs, rhs);
}

unsigned getBatchIndexBitWidth(ModuleOp module) {
  auto attr = module->getAttrOfType<StringAttr>("llvm.data_layout");
  if (!attr)
    return 0;
  auto layout = llvm::DataLayout::parse(attr.getValue());
  if (!layout) {
    llvm::consumeError(layout.takeError());
    return 0;
  }
  // Scalar index support is restricted to the explicitly declared, validated
  // 64-bit device layout; no host-size or missing-layout default is inferred.
  return layout->getIndexSizeInBits(0) == 64 ? 64 : 0;
}

// The rewriter can validate in preorder during the same walk. Standalone
// analyzers request just the postorder IDs, including for empty functions.
void BatchRewriteWorkspace::indexSource(
    Operation *function,
    llvm::function_ref<void(Operation *, const WalkStage &)> visit) {
  if (indexedRoot) {
    assert(indexedRoot == function && !visit && "stale batch source index");
    return;
  }
  facts.reset(); // A new index may also have no accesses.
  function->walk([&](Operation *op, const WalkStage &stage) {
    if (op == function)
      return;
    if (visit)
      visit(op, stage);
    if (!stage.isAfterAllRegions())
      return;
    if (isa<triton::ReduceOp, triton::ScanOp>(op))
      aggregations.push_back(op);
    else if (isa<scf::ForOp>(op))
      recordLoop(op, loopIDs.size());
    else if (isa<triton::LoadOp, triton::StoreOp>(op))
      recordAccess(op);
    else if (auto cast = dyn_cast<triton::IntToPtrOp>(op))
      integerAddresses.try_emplace(cast.getSrc());
  });
  indexedRoot = function;
}

BatchResult<std::shared_ptr<const BatchFacts>>
BatchAnalyzer::collect(bool recurrences, Operation *fallbackLocation) {
  using Result = BatchResult<std::shared_ptr<const BatchFacts>>;
  pointerRecurrences = recurrences;
  SmallVector<BatchFacts::Access, 0> accesses;
  struct LoopSummary {
    BatchLoopFact fact;
    unsigned cost;
  };
  llvm::DenseMap<unsigned, LoopSummary> loopsByID;
  workspace.indexSource(function);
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
      for (auto [axis, extent] : llvm::enumerate(type.getShape())) {
        axes.push_back(ir.input(K::Coordinate, axis, 32, extent));
        shape.push_back(extent);
      }
    }
    normalizedPointer = false;
    allowDeviceAddress = !write && !isVolatile;
    Pointer base = pointer(ptr, axes);
    allowDeviceAddress = false;
    bool summaryUnavailable = false;
    if (!write && !isVolatile && !normalizedPointer &&
        (!base || !reason.empty()) && reason != "ANALYSIS_BUDGET_EXCEEDED" &&
        reason != "UNSUPPORTED_POINTER_TYPE" &&
        reason != "INDEX_LAYOUT_NOT_PROVEN") {
      unsigned remaining = kBudget;
      // A failed delta can still have a proven root. Only a shape failure
      // before the root was reached needs a separate provenance query.
      int root = base ? base.root : rootOnly(ptr, remaining);
      if (root >= 0) {
        base = {root, {}, {}};
        reason.clear();
        operation = nullptr;
        summaryUnavailable = true;
      }
    }
    bool deviceAddress = summaryUnavailable || ir.uses(base.offset).unknown;
    if (deviceAddress) {
      base.offset = {};
      base.checks.clear();
    }
    if (!base && reason.empty())
      fail(ptr, "UNKNOWN_POINTER_ROOT");
    unsigned bytes = batchElementBytes(ptr);
    if (!bytes && reason.empty())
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
      auto found = loopsByID.find(*id);
      if (found != loopsByID.end() && budget >= found->second.cost) {
        budget -= found->second.cost;
        continue;
      }
      // Replay a short budget to preserve the exact failing operand.
      unsigned before = budget;
      BatchLoopFact fact{*id,
                         bits(loop.getInductionVar()),
                         integer(loop.getLowerBound(), {}),
                         integer(loop.getUpperBound(), {}),
                         integer(loop.getStep(), {}),
                         batchLoopCarriesValues(loop),
                         storage};
      loopsByID.try_emplace(*id, LoopSummary{std::move(fact), before - budget});
    }
    if (missingLoop)
      break;
    E predicateMask = mask(predicate, axes);
    if (!reason.empty())
      break;
    accesses.push_back(
        {base.root, bytes, write, std::move(shape), std::move(base.offset),
         std::move(predicateMask), std::move(base.checks), std::move(loops),
         isVolatile, deviceAddress, normalizedPointer,
         static_cast<int64_t>(load ? load.getCache() : store.getCache()),
         static_cast<int64_t>(load ? load.getEvict() : store.getEvict())});
  }
  if (missingLoop ||
      (reason.empty() && !workspace.validSourceMapping(accesses.size()))) {
    auto first = snapshotBatchDiagnostic(
        missingLoop ? missingLoop : fallbackLocation, "source",
        missingLoop ? "MISSING_BATCH_SOURCE_LOOP"
                    : "INVALID_BATCH_SOURCE_MAPPING");
    workspace.invalidateSource();
    return Result::error(std::move(first));
  }
  if (reason.empty() && accesses.empty())
    reason = "NO_MEMORY_ACCESSES";
  if (!reason.empty()) {
    auto first = snapshotBatchDiagnostic(
        operation ? operation : fallbackLocation, "source", reason);
    workspace.invalidateSource();
    return Result::decline(std::move(first));
  }
  // Complete casts that no memory operation consumed.
  for (auto &entry : workspace.integerAddresses)
    if (!entry.second.base)
      addressInteger(entry.first, nullptr);
  auto slots = jointScalarStoreEffects(function, ir, accesses,
                                       workspace.sourceAccesses());
  SmallVector<BatchLoopFact, 0> table;
  for (auto &entry : loopsByID)
    table.push_back(std::move(entry.second.fact));
  auto frozen = BatchFacts::createChecked(std::move(accesses), std::move(slots),
                                          std::move(table), storage);
  if (!frozen) {
    workspace.invalidateSource();
    return Result::error(
        {"INVALID_BATCH_FACT_INDEX", "source", {}, {}, {}, {}});
  }
  return Result::success(
      std::make_shared<const BatchFacts>(std::move(*frozen)));
}
} // namespace mlir::triton::cfg
