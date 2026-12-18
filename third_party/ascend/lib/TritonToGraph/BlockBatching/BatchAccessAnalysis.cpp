// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchAffine.h"
#include "TritonToGraph/BlockBatching/BatchAnalyzer.h"
#include "TritonToGraph/BlockBatching/BatchLoopForm.h"
#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/Support/Error.h"
#include <algorithm>
#include <optional>

namespace mlir::triton::cfg {
namespace {
using E = BatchExprRef;
using K = BatchExpr;
using Axes = SmallVector<E>;
E constant(int64_t value, unsigned bits = 64) {
  return K::leaf(K::Constant, value, bits);
}
E add(E lhs, E rhs) {
  return K::node(K::Add, 64, std::move(lhs), std::move(rhs));
}
E scale(E value, int64_t factor) {
  return K::node(K::Mul, 64, std::move(value), constant(factor));
}

// One convex hull per scalar column falsely aliases interleaved row fields.
// Group only unconditional, adjacent fields of the same scalar SSA pointer.
// The IR and layout access IDs remain unchanged; only the proof is normalized.
SmallVector<BatchFacts::EffectSlot, 0>
jointScalarStoreEffects(triton::FuncOp function,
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
      auto op = addptr.getOffset().getDefiningOp<arith::ConstantOp>();
      auto attr = op ? dyn_cast<IntegerAttr>(op.getValue()) : IntegerAttr{};
      if (attr) {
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
    joint.offset =
        add(leader.byteOffset,
            scale(K::leaf(K::Coordinate, 0, 32, count), leader.bytes));
    // Keep member slots and original address/pointer checks. False suppresses
    // only redundant alias hulls, after the guard checks their arithmetic.
    for (auto member : llvm::drop_begin(members))
      effects[member.second].mask = K::leaf(K::False);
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
unsigned BatchAnalyzer::bits(Type type) {
  type = getElementTypeOrSelf(type);
  if (auto integer = dyn_cast<IntegerType>(type))
    return integer.getWidth();
  return type.isIndex() ? indexBits : 0;
}
unsigned BatchAnalyzer::width(Value pointer, bool normalizedBool) {
  auto type =
      dyn_cast<triton::PointerType>(getElementTypeOrSelf(pointer.getType()));
  if (!type || !type.getPointeeType().isIntOrFloat())
    return 0;
  unsigned n = type.getPointeeType().getIntOrFloatBitWidth();
  if (n == 1 && normalizedBool)
    return 1;
  return n == 8 || n == 16 || n == 32 || n == 64 ? n / 8 : 0;
}
std::optional<Axes> BatchAnalyzer::sourceAxes(Operation *op, const Axes &axes) {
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
    mapped.assign(source.getRank(), constant(0));
    for (auto [axis, original] : llvm::enumerate(trans.getOrder()))
      mapped[original] = axes[axis];
  } else if (source.getShape() != result.getShape()) {
    if (source.getNumElements() == 1)
      return Axes(source.getRank(), constant(0));
    if (source.getRank() != 1 || op->hasAttr("allow_reorder")) {
      fail(op->getResult(0), "UNSUPPORTED_INDEX_RESHAPE");
      return Axes{};
    }
    E linear = constant(0);
    for (auto [axis, extent] : llvm::enumerate(result.getShape()))
      linear = add(scale(std::move(linear), extent), axes[axis]);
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
        std::equal(axes.begin(), axes.end(), s.axes.begin(), s.axes.end(),
                   batchExprEquivalent)) {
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
    return nullptr;
  unsigned bitWidth = bits(value.getType());
  if (!bitWidth) {
    fail(value, "NON_INTEGER_ADDRESS");
    return nullptr;
  }
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (arg.getOwner() != &function.getBody().front()) {
      auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
      if (loop && arg == loop.getInductionVar()) {
        auto id = sourceLoopID(loop);
        return id ? K::leaf(K::Induction, *id, bitWidth) : nullptr;
      }
      fail(value, "UNSUPPORTED_INDEX_CAPTURE");
      return nullptr;
    }
    return K::leaf(K::Argument, arg.getArgNumber(), bitWidth);
  }
  Operation *op = value.getDefiningOp();
  if (auto c = dyn_cast<arith::ConstantOp>(op)) {
    APInt n;
    if (matchPattern(c.getValue(), m_ConstantInt(&n)))
      return constant(n.getSExtValue(), bitWidth);
  } else if (auto pid = dyn_cast<triton::GetProgramIdOp>(op)) {
    return K::leaf(K::Program, static_cast<int64_t>(pid.getAxis()), 32);
  } else if (auto grid = dyn_cast<triton::GetNumProgramsOp>(op)) {
    return K::leaf(K::Grid, static_cast<int64_t>(grid.getAxis()), 32);
  } else if (auto range = dyn_cast<triton::MakeRangeOp>(op)) {
    if (axes.size() != 1) {
      fail(value, "INVALID_INDEX_AXIS_MAP");
      return nullptr;
    }
    return K::range(constant(range.getStart(), 32), axes[0]);
  } else if (auto splat = dyn_cast<triton::SplatOp>(op)) {
    return integer(splat.getSrc(), {});
  } else if (auto mapped = sourceAxes(op, axes)) {
    return integer(op->getOperand(0), *mapped);
  } else {
    if (isa<arith::DivSIOp, arith::RemSIOp>(op)) {
      auto pid = op->getOperand(0).getDefiningOp<triton::GetProgramIdOp>();
      auto divisor = op->getOperand(1).getDefiningOp<arith::ConstantOp>();
      auto amount =
          divisor ? dyn_cast<IntegerAttr>(divisor.getValue()) : IntegerAttr{};
      // Original program IDs are nonnegative. The runtime proof splits
      // p = quotient * divisor + remainder only for complete rectangles.
      // General signed division, nested quotients and tensor divisors stay
      // outside the affine access model.
      if (pid && amount && amount.getInt() > 0 && bitWidth == 32)
        return K::leaf(
            isa<arith::DivSIOp>(op) ? K::ProgramQuotient : K::ProgramRemainder,
            static_cast<int64_t>(pid.getAxis()), 32, amount.getInt());
    }
    if (scalarBounds && !isa<RankedTensorType>(value.getType()) &&
        isa<arith::MinSIOp, arith::MaxSIOp>(op))
      return K::node(isa<arith::MinSIOp>(op) ? K::MinSI : K::MaxSI, bitWidth,
                     integer(op->getOperand(0), {}),
                     integer(op->getOperand(1), {}));
    if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op))
      return K::node(isa<arith::AddIOp>(op)   ? K::Add
                     : isa<arith::SubIOp>(op) ? K::Sub
                                              : K::Mul,
                     bitWidth, integer(op->getOperand(0), axes),
                     integer(op->getOperand(1), axes));
    if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(op))
      return K::node(isa<arith::ExtSIOp>(op)   ? K::ExtSI
                     : isa<arith::ExtUIOp>(op) ? K::ExtUI
                                               : K::Trunc,
                     bitWidth, integer(op->getOperand(0), axes), {},
                     bits(op->getOperand(0).getType()));
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(op)) {
      unsigned before = bits(op->getOperand(0).getType());
      if (!before) {
        fail(value, "INDEX_LAYOUT_NOT_PROVEN");
        return nullptr;
      }
      if (before == bitWidth)
        return integer(op->getOperand(0), axes);
      auto cast = before > bitWidth
                      ? K::Trunc
                      : (isa<arith::IndexCastUIOp>(op) ? K::ExtUI : K::ExtSI);
      return K::node(cast, bitWidth, integer(op->getOperand(0), axes), {},
                     before);
    }
  }
  if (allowDeviceAddress)
    return K::leaf(K::Unknown);
  fail(value, "UNSUPPORTED_ADDRESS_EXPRESSION");
  return nullptr;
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
  auto step = loop.getConstantStep();
  if (!step || step->getSExtValue() != 1 ||
      !loop.getStep().getDefiningOp<arith::ConstantOp>())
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
      unsigned bytes = width(arg, normalizedBool);
      if (!bytes)
        return {};
      auto id = sourceLoopID(loop);
      if (!id)
        return {};
      E iteration = K::node(
          K::Sub, 64,
          K::leaf(K::Induction, *id, bits(loop.getInductionVar().getType())),
          integer(loop.getLowerBound(), {}));
      // Pointer arithmetic is summarized, not rewritten. The byte-domain
      // guard checks the complete original loop range and every pointer
      // intermediate for overflow, allocation bounds and noninterference.
      base.offset = add(std::move(base.offset),
                        scale(K::node(K::Mul, 64, std::move(iteration),
                                      integer(recurrence->second, axes)),
                              bytes));
      base.checks.push_back(base.offset);
      return base;
    }
  }
  Operation *op = value.getDefiningOp();
  if (!op)
    return {};
  if (auto splat = dyn_cast<triton::SplatOp>(op))
    return pointer(splat.getSrc(), {}, normalizedBool);
  if (auto mapped = sourceAxes(op, axes))
    return pointer(op->getOperand(0), *mapped, normalizedBool);
  if (auto offset = dyn_cast<triton::AddPtrOp>(op)) {
    Pointer base = pointer(offset.getPtr(), axes, normalizedBool);
    if (!base)
      return {};
    unsigned bytes = width(offset.getPtr(), normalizedBool);
    if (!bytes) {
      fail(value, "UNSUPPORTED_POINTER_TYPE");
      return {};
    }
    base.offset = add(std::move(base.offset),
                      scale(integer(offset.getOffset(), axes), bytes));
    base.checks.push_back(base.offset);
    return base;
  }
  if (isa<triton::BitcastOp>(op) &&
      isa<triton::PointerType>(
          getElementTypeOrSelf(op->getOperand(0).getType())))
    return pointer(op->getOperand(0), axes,
                   normalizedBool || isBatchBoolToByteCast(op));
  if (isa<triton::IntToPtrOp>(op)) {
    normalizedPointer = true;
    bool previous = allowDeviceAddress;
    allowDeviceAddress = false;
    auto result = addressInteger(op->getOperand(0), axes);
    allowDeviceAddress = previous;
    return result;
  }
  return {};
}
BatchAnalyzer::Pointer BatchAnalyzer::addressInteger(Value value,
                                                     const Axes &axes) {
  if (!spend(value))
    return {};
  Operation *op = value.getDefiningOp();
  if (!op || bits(value.getType()) != 64)
    return {};
  if (isa<triton::PtrToIntOp>(op))
    return pointer(op->getOperand(0), axes);
  if (auto splat = dyn_cast<triton::SplatOp>(op))
    return addressInteger(splat.getSrc(), {});
  if (auto mapped = sourceAxes(op, axes))
    return addressInteger(op->getOperand(0), *mapped);
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(op)) {
    if (bits(op->getOperand(0).getType()) == 64)
      return addressInteger(op->getOperand(0), axes);
    return {};
  }
  if (!isa<arith::AddIOp, arith::SubIOp>(op))
    return {};
  Pointer lhs = addressInteger(op->getOperand(0), axes);
  Pointer rhs = addressInteger(op->getOperand(1), axes);
  if (lhs && rhs) {
    fail(value, "MERGED_POINTER_ROOTS");
    return {};
  }
  if (!lhs && !rhs)
    return {};
  if (!lhs && isa<arith::SubIOp>(op))
    return {};
  bool hasLeftRoot = static_cast<bool>(lhs);
  Pointer base = hasLeftRoot ? std::move(lhs) : std::move(rhs);
  Value delta = op->getOperand(hasLeftRoot ? 1 : 0);
  E change = integer(delta, axes);
  base.offset =
      isa<arith::AddIOp>(op)
          ? add(std::move(base.offset), std::move(change))
          : K::node(K::Sub, 64, std::move(base.offset), std::move(change));
  base.checks.push_back(base.offset);
  return base;
}
E BatchAnalyzer::readMask(Value value, const Axes &axes, unsigned depth) {
  if (!spend(value))
    return nullptr;
  if (depth >= 256) {
    fail(value, "ANALYSIS_BUDGET_EXCEEDED");
    return nullptr;
  }
  Operation *op = value.getDefiningOp();
  if (!op)
    return K::leaf(K::Unknown);
  APInt n;
  if (isa<arith::ConstantOp>(op) && matchPattern(op, m_ConstantInt(&n)))
    return K::leaf(n.isZero() ? K::False : K::True);
  if (auto mapped = sourceAxes(op, axes))
    return mask(op->getOperand(0), *mapped, depth + 1);
  if (auto splat = dyn_cast<triton::SplatOp>(op))
    return mask(splat.getSrc(), {}, depth + 1);
  if (auto both = dyn_cast<arith::AndIOp>(op)) {
    E lhs = mask(both.getLhs(), axes, depth + 1);
    E rhs = mask(both.getRhs(), axes, depth + 1);
    return lhs && rhs ? K::node(K::And, 1, std::move(lhs), std::move(rhs))
                      : nullptr;
  }
  auto cmp = dyn_cast<arith::CmpIOp>(op);
  if (!cmp)
    return K::leaf(K::Unknown);
  K::Kind kind;
  bool nonnegative = false;
  switch (cmp.getPredicate()) {
  case arith::CmpIPredicate::slt:
    kind = K::SLT;
    break;
  case arith::CmpIPredicate::ult:
    kind = K::ULT;
    break;
  case arith::CmpIPredicate::eq:
    kind = K::EQ;
    break;
  case arith::CmpIPredicate::sge:
    // Canonical block-pointer lower bound x >= 0 is exactly -1 < x.
    // Keep the original device predicate; this only exposes its meaning
    // to the byte-domain proof. Never subtract one from an arbitrary bound.
    kind = K::SLT;
    nonnegative = true;
    break;
  default:
    return K::leaf(K::Unknown);
  }
  // A data-dependent mask may use a full-box proof. An exhausted analysis
  // must decline at the original failing operation.
  E lhs = integer(cmp.getLhs(), axes);
  scalarBounds = true;
  E rhs = integer(cmp.getRhs(), axes);
  scalarBounds = false;
  if (reason == "ANALYSIS_BUDGET_EXCEEDED")
    return nullptr;
  if (!reason.empty()) {
    reason.clear();
    operation = nullptr;
    return K::leaf(K::Unknown);
  }
  if (nonnegative) {
    if (!rhs || rhs->kind != K::Constant || rhs->value != 0)
      return K::leaf(K::Unknown);
    return K::node(K::SLT, bits(cmp.getLhs().getType()),
                   constant(-1, bits(cmp.getLhs().getType())), std::move(lhs));
  }
  return K::node(kind, bits(cmp.getLhs().getType()), std::move(lhs),
                 std::move(rhs));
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
    budget = 1024;
    Axes axes;
    SmallVector<int64_t> shape;
    if (auto type = dyn_cast<RankedTensorType>(ptr.getType())) {
      if (type.getRank() > 8) {
        fail(ptr, "ANALYSIS_BUDGET_EXCEEDED");
        break;
      }
      for (auto [axis, extent] : llvm::enumerate(type.getShape())) {
        axes.push_back(K::leaf(K::Coordinate, axis, 32, extent));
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
      unsigned remaining = 1024;
      int root = rootOnly(ptr, remaining);
      if (root >= 0) {
        base = {root, nullptr, {}};
        reason.clear();
        operation = nullptr;
        summaryUnavailable = true;
      }
    }
    bool deviceAddress =
        summaryUnavailable || K::contains(base.offset, K::Unknown);
    if (deviceAddress) {
      base.offset = nullptr;
      base.checks.clear();
    }
    if (!base && reason.empty())
      fail(ptr, "UNKNOWN_POINTER_ROOT");
    unsigned bytes = width(ptr);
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
                         bits(loop.getInductionVar().getType()),
                         integer(loop.getLowerBound(), {}),
                         integer(loop.getUpperBound(), {}),
                         integer(loop.getStep(), {}),
                         batchLoopCarriesValues(loop)};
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
  auto slots =
      jointScalarStoreEffects(function, accesses, workspace.sourceAccesses());
  SmallVector<BatchLoopFact, 0> table;
  for (auto &entry : loopsByID)
    table.push_back(std::move(entry.second.fact));
  auto frozen = BatchFacts::createChecked(std::move(accesses), std::move(slots),
                                          std::move(table));
  if (!frozen) {
    workspace.invalidateSource();
    return Result::error(
        {"INVALID_BATCH_FACT_INDEX", "source", {}, {}, {}, {}});
  }
  return Result::success(
      std::make_shared<const BatchFacts>(std::move(*frozen)));
}
} // namespace mlir::triton::cfg
