// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "BatchRewrite.h"
#include "TritonToGraph/BlockBatching/BatchLoopTransform.h"
#include "TritonToGraph/BlockBatching/BatchOpRegistry.h"
#include "TritonToGraph/BlockBatching/ControlFlowModels.h"
#include "TritonToGraph/BlockBatching/ElementwiseModels.h"
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "TritonToGraph/BlockBatching/ReductionModels.h"
#include "TritonToGraph/BlockBatching/ShapeModels.h"
#include "TritonToGraph/ProgramGridTransform.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/SaveAndRestore.h"

namespace mlir::triton::cfg {
namespace {
// Emit the plan into its private function. Traversal and bindings live here;
// the emitter never selects an axis, a schedule, or a fallback strategy.
class LaneEmitter {
  triton::FuncOp function;
  BatchRewriteWorkspace &workspace;
  const BatchPlan &plan;
  Operation *pidSource;
  scf::ForOp programLoopOp;
  unsigned originalArgCount;
  bool cv;
  const MatrixLanes *matrix;
  int axis;
  int64_t lanes;
  IRRewriter rewriter;
  Location loc;
  IntegerType i32, i64;
  RankedTensorType lane32;
  Value folded, lane, live, pid;
  Operation *current = nullptr;
  std::optional<BatchDiagnostic> rejection;
  // Reuse only within the current insertion block. A value materialized in
  // one if arm must never be reused in its sibling or after the join.
  llvm::DenseMap<Block *, llvm::DenseMap<std::pair<Value, Type>, Value>>
      liftedValues;
  llvm::DenseMap<Block *, llvm::DenseMap<Type, Value>> liveMasks;

public:
  LaneEmitter(triton::FuncOp function, BatchRewriteWorkspace &workspace,
              const BatchPlan &plan, Operation *pidSource,
              scf::ForOp programLoopOp, unsigned originalArgCount,
              const MatrixLanes *matrix)
      : function(function), workspace(workspace), plan(plan),
        pidSource(pidSource), programLoopOp(programLoopOp),
        originalArgCount(originalArgCount),
        cv(plan.strategy() == BatchStrategy::MatrixBatch), matrix(matrix),
        axis(plan.axis()), lanes(plan.factor()),
        rewriter(function.getContext()), loc(function.getLoc()),
        i32(rewriter.getI32Type()), i64(rewriter.getI64Type()),
        lane32(RankedTensorType::get({lanes}, i32)) {}

  BatchResult<Value> emit(ArrayRef<Operation *> originals) {
    workspace.semanticAccesses.resize(plan.facts().accesses().size(), nullptr);
    Value group = emitGrid();
    for (Operation *op : originals) {
      rewriter.setInsertionPoint(op);
      if (failed(emitOp(op, {})))
        return rejection ? BatchResult<Value>::decline(std::move(*rejection))
                         : BatchResult<Value>::error({});
    }
    if (failed(verifyEffects()))
      return BatchResult<Value>::error({});
    workspace.invalidateSource();
    for (Operation *op : llvm::reverse(originals))
      rewriter.eraseOp(op);
    return BatchResult<Value>::success(group);
  }

private:
  LogicalResult reject(StringRef reason) {
    rejection = snapshotBatchDiagnostic(current, "analysis", reason);
    return failure();
  }
  LogicalResult bindingError(StringRef reason = "VALUE_MAPPING_MISSING") {
    return current->emitError(reason);
  }

  Value constant(Type t, int64_t n) {
    TypedAttr attr = rewriter.getIntegerAttr(getElementTypeOrSelf(t), n);
    if (auto tensor = dyn_cast<RankedTensorType>(t))
      attr = DenseElementsAttr::get(tensor, attr);
    return rewriter.create<arith::ConstantOp>(loc, t, attr);
  }

  Value emitGrid() {
    rewriter.setInsertionPointToStart(&function.getBody().front());
    auto lane64 = RankedTensorType::get({lanes}, i64);
    Value group = rewriter.clone(*pidSource)->getResult(0);
    // First original program ID covered by the folded group. Program-axis
    // loop bounds substitute this shared scalar for pid; the layout bridge
    // reconstructs the lane-specific program terms.
    folded = rewriter.create<arith::MulIOp>(loc, group, constant(i32, lanes));
    Value group64 = rewriter.create<arith::ExtSIOp>(loc, i64, group);
    lane = rewriter.create<triton::MakeRangeOp>(loc, lane32, 0, lanes);
    Value laneExt = rewriter.create<arith::ExtSIOp>(loc, lane64, lane);
    Value base64 =
        rewriter.create<arith::MulIOp>(loc, group64, constant(i64, lanes));
    Value baseVec = rewriter.create<triton::SplatOp>(loc, lane64, base64);
    Value p64 = rewriter.create<arith::AddIOp>(loc, baseVec, laneExt);
    Value g64 = rewriter.create<arith::ExtSIOp>(
        loc, i64, function.getArgument(originalArgCount + axis));
    Value gVec = rewriter.create<triton::SplatOp>(loc, lane64, g64);
    // Lane storage is exactly F, including non-power-of-two factors. Only the
    // final original-grid group has newly inactive lanes.
    live = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, p64,
                                          gVec);
    // A nonempty launch guarantees group*F <= G-1 <= INT32_MAX.
    // Keep the lane range affine so normal strided memory lowering can recover
    // contiguous columns. Inactive lanes may wrap in ordinary integer ops (no
    // poison flags are admitted), but every varying memory effect is
    // live-masked.
    Value base32 = rewriter.create<arith::TruncIOp>(loc, i32, base64);
    Value base32Vec = rewriter.create<triton::SplatOp>(loc, lane32, base32);
    pid = rewriter.create<arith::AddIOp>(loc, base32Vec, lane);
    for (Value arg : function.getArguments())
      workspace.bindGenerated(arg, arg, false);

    return group;
  }

  RankedTensorType liftedType(Type t) {
    SmallVector<int64_t> shape{lanes};
    if (auto tensor = dyn_cast<RankedTensorType>(t))
      llvm::append_range(shape, tensor.getShape());
    return RankedTensorType::get(shape, getElementTypeOrSelf(t));
  }

  Value broadcast(Value value, RankedTensorType target, bool varying) {
    auto tensor = dyn_cast<RankedTensorType>(value.getType());
    if (!tensor)
      return rewriter.create<triton::SplatOp>(loc, target, value);
    for (int rank = tensor.getRank(); rank < target.getRank(); ++rank)
      value =
          rewriter.create<triton::ExpandDimsOp>(loc, value, varying ? rank : 0);
    if (value.getType() != target)
      value = rewriter.create<triton::BroadcastOp>(loc, target, value);
    return value;
  }

  Value lift(Value old, Type target) {
    auto binding = workspace.generatedBinding(old);
    auto type = dyn_cast<RankedTensorType>(target);
    if (!binding.value || !type || binding.value.getType() == target)
      return binding.value;
    auto &result = liftedValues[rewriter.getInsertionBlock()][{old, target}];
    if (!result)
      result = broadcast(binding.value, type, binding.varying);
    return result;
  }

  Value liftLike(Value operand, RankedTensorType type) {
    return lift(operand, type.clone(getElementTypeOrSelf(operand.getType())));
  }

  Value liveFor(RankedTensorType target) {
    auto maskType = target.clone(rewriter.getI1Type());
    if (cv)
      return rewriter.create<arith::ConstantOp>(
          loc, maskType, DenseElementsAttr::get(maskType, true));
    auto &mask = liveMasks[rewriter.getInsertionBlock()][maskType];
    if (!mask)
      mask = broadcast(live, maskType, true);
    return mask;
  }

  Value memoryMask(Value source, RankedTensorType type) {
    Value mask = cv ? Value{} : liveFor(type);
    if (!source)
      return mask;
    Value original = lift(source, type.clone(rewriter.getI1Type()));
    return mask ? rewriter.create<arith::AndIOp>(loc, mask, original)
                : original;
  }

  LogicalResult emitBody(Block &source, Block *target, TypeRange yieldTypes) {
    for (Operation &op : source) {
      rewriter.setInsertionPointToEnd(target);
      if (failed(emitOp(&op, yieldTypes)))
        return failure();
    }
    return success();
  }

  LogicalResult emitOp(Operation *op, TypeRange yieldTypes) {
    current = op;
    loc = op->getLoc();
    if (auto oldPid = dyn_cast<triton::GetProgramIdOp>(op);
        oldPid && static_cast<int>(oldPid.getAxis()) == axis) {
      workspace.bindGenerated(op->getResult(0), pid, true);
      return success();
    }
    if (auto programs = dyn_cast<triton::GetNumProgramsOp>(op)) {
      workspace.bindGenerated(
          op->getResult(0),
          function.getArgument(originalArgCount +
                               static_cast<unsigned>(programs.getAxis())),
          false);
      return success();
    }
    if (!isa<scf::YieldOp, scf::IfOp, scf::ForOp>(op))
      return emitLeaf(op);
    for (Value operand : op->getOperands())
      if (!workspace.lookupGenerated(operand))
        return bindingError();

    if (auto yield = dyn_cast<scf::YieldOp>(op)) {
      if (yield.getNumOperands() != yieldTypes.size())
        return reject("REGION_YIELD_TYPE_MISMATCH");
      SmallVector<Value> yielded;
      for (auto [old, type] : llvm::zip(yield.getOperands(), yieldTypes)) {
        Value value = lift(old, type);
        if (value.getType() != type)
          return reject("REGION_YIELD_TYPE_MISMATCH");
        if (workspace.iterationLanes && yield->getParentOp() == programLoopOp) {
          auto arg = programLoopOp.getRegionIterArg(yielded.size());
          value = rewriter.create<arith::SelectOp>(
              loc, liveFor(cast<RankedTensorType>(type)), value,
              workspace.lookupGenerated(arg));
        }
        yielded.push_back(value);
      }
      rewriter.create<scf::YieldOp>(loc, yielded);
      return success();
    }
    auto resultTypes =
        llvm::map_to_vector(op->getResults(), [&](Value v) -> Type {
          return workspace.isVarying(v) ? Type(liftedType(v.getType()))
                                        : v.getType();
        });
    Operation *replacement = nullptr;
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      auto created = rewriter.create<scf::IfOp>(
          loc, resultTypes, workspace.lookupGenerated(branch.getCondition()),
          !branch.getElseRegion().empty());
      created->setAttrs(op->getAttrs());
      for (auto [from, to] :
           llvm::zip(op->getRegions(), created->getRegions())) {
        if (from.empty())
          continue;
        clearBlock(to.front());
        if (failed(emitBody(from.front(), &to.front(), resultTypes)))
          return failure();
      }
      replacement = created;
    } else if (failed(emitLoop(cast<scf::ForOp>(op), resultTypes, replacement)))
      return failure();
    for (auto [old, result] :
         llvm::zip(op->getResults(), replacement->getResults()))
      workspace.bindGenerated(old, result, workspace.isVarying(old));
    return success();
  }

  // Remove implicit yields inserted by SCF builders before emitting the source
  // body.
  void clearBlock(Block &block) {
    while (!block.empty())
      rewriter.eraseOp(&block.back());
  }

  auto retile(scf::ForOp loop, Value program, bool &missing) {
    return retileBatchLoopBounds(rewriter, loop, *plan.logicalAxis(),
                                 pidSource->getResult(0), program,
                                 [&](Value old) {
                                   Value value = workspace.lookupGenerated(old);
                                   missing |= !value;
                                   return value;
                                 });
  }

  LogicalResult emitLoop(scf::ForOp loop, ArrayRef<Type> resultTypes,
                         Operation *&replacement) {
    // scf.for needs scalar bounds even when the body uses per-lane program IDs.
    Value lower, upper, stride;
    if (loop == programLoopOp) {
      bool missing = false;
      auto retiled = retile(loop, folded, missing);
      if (missing)
        return bindingError();
      if (!retiled.hasValue())
        return reject(retiled.diagnostic().reason);
      auto bounds = std::move(retiled).takeValue();
      lower = bounds[0];
      upper = bounds[1];
      stride = bounds[2];
    } else {
      lower = workspace.lookupGenerated(loop.getLowerBound());
      upper = workspace.lookupGenerated(loop.getUpperBound());
      stride = workspace.lookupGenerated(loop.getStep());
    }
    SmallVector<Value> init;
    for (auto [value, type] : llvm::zip(loop.getInitArgs(), resultTypes))
      init.push_back(lift(value, type));
    // A backend loop-invariant-yield fold can replace a tensor result
    // even on a zero-trip loop. Express the original zero-trip result
    // explicitly, while leaving the positive iteration sequence intact.
    scf::IfOp gate;
    if (!cv || cvLoopNeedsZeroTripGuard(loop)) {
      Value nonempty = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::slt, lower, upper);
      gate = rewriter.create<scf::IfOp>(loc, resultTypes, nonempty, true);
      for (Region &region : gate->getRegions())
        clearBlock(region.front());
      rewriter.setInsertionPointToEnd(&gate.getThenRegion().front());
    }
    auto created = rewriter.create<scf::ForOp>(loc, lower, upper, stride, init);
    created->setAttrs(loop->getAttrs());

    clearBlock(*created.getBody());
    llvm::SaveAndRestore<Value> restoreLive(live);
    if (failed(bindInduction(loop, created)))
      return failure();
    for (auto [from, to, initial, yielded] :
         llvm::zip(loop.getRegionIterArgs(), created.getRegionIterArgs(), init,
                   loop.getYieldedValues())) {
      Value mapped = to;
      if (matrix)
        if (Value affine = matrix->pointerRecurrence(from, initial, yielded,
                                                     created, rewriter))
          mapped = affine;
      workspace.bindGenerated(from, mapped, workspace.isVarying(from));
    }
    if (failed(emitBody(*loop.getBody(), created.getBody(), resultTypes)))
      return failure();
    replacement = created;
    if (gate) {
      rewriter.setInsertionPointToEnd(&gate.getThenRegion().front());
      rewriter.create<scf::YieldOp>(loop.getLoc(), created.getResults());
      rewriter.setInsertionPointToEnd(&gate.getElseRegion().front());
      rewriter.create<scf::YieldOp>(loop.getLoc(), init);
      replacement = gate;
    }
    return success();
  }

  LogicalResult bindInduction(scf::ForOp loop, scf::ForOp created) {
    if (loop != programLoopOp) {
      workspace.bindGenerated(loop.getInductionVar(), created.getInductionVar(),
                              false);
      return success();
    }
    // Lane u uses iv + u*R. For both distributions the proved row spacing
    // R = lower(1) - lower(0) may differ from the schedule's chunk size.
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(created);
    bool missing = false;
    auto at = [&](int64_t p) {
      auto bounds = retile(loop, constant(i32, p), missing);
      return bounds.hasValue() ? std::move(bounds).takeValue()[0] : Value{};
    };
    Value atZero = at(0), atOne = at(1);
    if (missing)
      return bindingError();
    if (!atZero || !atOne)
      return reject("LOOP_RETILING_FAILED");
    Value rows = rewriter.create<arith::SubIOp>(loc, atOne, atZero);
    rewriter.setInsertionPointToStart(created.getBody());
    // The induction variable may be i64 after
    // tl.program_id(0).cast(tl.int64), while tt.make_range produces i32
    // lane IDs. Match their widths before forming iv + u*R, or the
    // rewritten IR will fail verification.
    Type rowType = created.getInductionVar().getType();
    auto rowInt = dyn_cast<IntegerType>(rowType);
    if (!rowInt || rowInt.getWidth() < 32)
      return reject("LOOP_RETILING_FAILED");
    auto rowVec = RankedTensorType::get({lanes}, rowType);
    if (plan.logicalAxis()->distribution == BatchLogicalAxis::Cyclic) {
      // Inside this loop 0 <= iv < upper. Lane u runs iff u*R < upper-iv.
      // Clamp before projecting to a tile, independently of the source mask.
      Value remaining = rewriter.create<arith::SubIOp>(
          loc, created.getUpperBound(), created.getInductionVar());
      Value count = rewriter.create<arith::CeilDivSIOp>(
          loc, remaining, constant(rowType, plan.logicalAxis()->chunk));
      count =
          rewriter.create<arith::MinSIOp>(loc, count, constant(rowType, lanes));
      workspace.iterationLanes = count;
      if (rowInt.getWidth() != 32)
        count = rewriter.create<arith::TruncIOp>(loc, i32, count);
      Value active = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::slt, lane,
          rewriter.create<triton::SplatOp>(loc, lane32, count));
      live = rewriter.create<arith::AndIOp>(loc, live, active);
    }
    Value laneIndex =
        rowInt.getWidth() == 32
            ? lane
            : rewriter.create<arith::ExtSIOp>(loc, rowVec, lane).getResult();
    Value laneRows = rewriter.create<arith::MulIOp>(
        loc, laneIndex, rewriter.create<triton::SplatOp>(loc, rowVec, rows));
    Value base = rewriter.create<triton::SplatOp>(loc, rowVec,
                                                  created.getInductionVar());
    workspace.bindGenerated(loop.getInductionVar(),
                            rewriter.create<arith::AddIOp>(loc, base, laneRows),
                            true);

    return success();
  }

  LogicalResult emitLeaf(Operation *op) {
    bool var = op->getNumResults()
                   ? workspace.isVarying(op->getResult(0))
                   : llvm::any_of(op->getOperands(), [&](Value value) {
                       return workspace.isVarying(value);
                     });
    // Only validated operations reach emission. Keep mapping local to each
    // clone, since clone also records results and nested block arguments.
    const auto *descriptor =
        var ? lookupBatchOp(op->getName().getStringRef()) : nullptr;
    std::optional<IRMapping> inputs;
    if (!var) {
      inputs = workspace.cloneOperands(op->getOperands());
      if (!inputs)
        return bindingError();
    } else if ((descriptor && descriptor->model == BatchModel::Shape &&
                !isa<triton::SplatOp>(op)) ||
               isa<triton::ReduceOp, triton::ScanOp, triton::DotOp>(op)) {
      // Preserve each operand's domain, including MxK, KxN and MxN for dot.
      inputs.emplace();
      for (Value operand : op->getOperands()) {
        Value value = lift(operand, liftedType(operand.getType()));
        if (!value)
          return bindingError();
        inputs->map(operand, value);
      }
    } else if (isa<triton::LoadOp, triton::StoreOp, triton::IntToPtrOp>(op)) {
      for (Value operand : op->getOperands())
        if (!workspace.lookupGenerated(operand))
          return bindingError();
    }
    // Only validated reduce/scan leaves have regions. Their captures
    // stay scalar even when the explicit tensor operands are lifted.
    if (inputs && op->getNumRegions())
      for (Value capture : getBatchCombinerCaptures(op)) {
        auto binding = workspace.generatedBinding(capture);
        if (!binding.value)
          return bindingError();
        if (binding.varying)
          return reject("UNSUPPORTED_REGION_CAPTURE");
        inputs->map(capture, binding.value);
      }
    auto index = [](Type type) { return getElementTypeOrSelf(type).isIndex(); };
    if (var && (llvm::any_of(op->getOperandTypes(), index) ||
                llvm::any_of(op->getResultTypes(), index)))
      return reject("VARYING_INDEX_NOT_IMPLEMENTED");
    // Every store must be lane-exclusive. The original-domain host proof also
    // checks axes not batched by this request.
    if (isa<triton::StoreOp>(op) && !var)
      return reject("UNIFORM_STORE");

    if (var)
      if (auto splat = dyn_cast<triton::SplatOp>(op)) {
        Value value = lift(splat.getSrc(), liftedType(splat.getType()));
        if (!value)
          return bindingError();
        workspace.bindGenerated(splat.getResult(), value, true);
        return success();
      }
    Operation *replacement = nullptr;
    if (int64_t period = matrix ? matrix->periods.lookup(op) : 0)
      replacement = matrix->division(op, period, folded, lane, rewriter);
    else if (auto cast = dyn_cast<triton::IntToPtrOp>(op)) {
      if (failed(emitPointer(cast, var, replacement)))
        return failure();
    } else if (!var) {
      replacement = rewriter.clone(*op, *inputs);
    } else if (inputs) {
      auto results =
          llvm::map_to_vector(op->getResultTypes(), [&](Type type) -> Type {
            return liftedType(type);
          });
      replacement = cloneWithLaneAxis(op, results, *inputs, rewriter);
    } else if (auto load = dyn_cast<triton::LoadOp>(op)) {
      if (failed(emitLoad(load, replacement)))
        return failure();
    } else if (auto store = dyn_cast<triton::StoreOp>(op)) {
      auto type = liftedType(store.getValue().getType());
      Value ptr = liftLike(store.getPtr(), type);
      Value mask = memoryMask(store.getMask(), type);
      replacement = rewriter.create<triton::StoreOp>(
          loc, ptr, lift(store.getValue(), type), mask,
          store.getBoundaryCheck(), store.getCache(), store.getEvict());

    } else if (!descriptor)
      return reject("UNSUPPORTED_BATCH_OP");
    else if (failed(emitComputation(op, *descriptor, replacement)))
      return failure();

    const auto &ids = workspace.sourceIDsByOp();
    if (auto found = ids.find(op); found != ids.end()) {
      auto &effect = workspace.semanticAccesses[found->second];
      // A transposed CV load already recorded the underlying memory effect.
      if (!effect)
        effect = replacement;
    }
    for (auto [old, result] :
         llvm::zip(op->getResults(), replacement->getResults())) {
      Type expected = var ? Type(liftedType(old.getType())) : old.getType();
      if (result.getType() != expected)
        return bindingError("VALUE_MAPPING_TYPE_MISMATCH");
      workspace.bindGenerated(old, result, var);
    }

    return success();
  }

  LogicalResult emitPointer(triton::IntToPtrOp intToPtr, bool var,
                            Operation *&replacement) {
    auto pointer =
        dyn_cast<triton::PointerType>(getElementTypeOrSelf(intToPtr.getType()));
    unsigned bytes =
        pointer ? pointer.getPointeeType().getIntOrFloatBitWidth() / 8 : 0;
    auto pointerPlan = getBatchPointerPlan(intToPtr.getSrc(), bytes);
    if (!pointerPlan ||
        getElementTypeOrSelf(pointerPlan->base.getType()) != pointer)
      return reject("POINTER_ROUNDTRIP_NOT_LOWERABLE");
    Type resultType =
        var ? Type(liftedType(intToPtr.getType())) : intToPtr.getType();
    auto tensor = dyn_cast<RankedTensorType>(resultType);
    auto integerType = tensor
                           ? Type(RankedTensorType::get(tensor.getShape(), i64))
                           : Type(i64);
    Value base = lift(pointerPlan->base, resultType);
    if (!base)
      return bindingError();
    Value offset = constant(integerType, 0);
    for (auto [delta, subtract] : pointerPlan->byteOffsets) {
      Value value = lift(delta, integerType);
      if (!value)
        return bindingError();
      if (value.getType() != integerType)
        return reject("POINTER_ROUNDTRIP_NOT_LOWERABLE");
      // Divisibility is proven on the original expression. The runtime
      // guard proves its signed range and the complete byte-address
      // provenance.
      Value elements = rewriter.create<arith::DivSIOp>(
          loc, value, constant(integerType, bytes));
      if (subtract)
        offset = rewriter.create<arith::SubIOp>(loc, offset, elements);
      else
        offset = rewriter.create<arith::AddIOp>(loc, offset, elements);
    }
    replacement =
        rewriter.create<triton::AddPtrOp>(loc, resultType, base, offset);

    return success();
  }

  LogicalResult emitLoad(triton::LoadOp load, Operation *&replacement) {
    auto type = liftedType(load.getType());
    Value ptr = liftLike(load.getPtr(), type);
    if (matrix) {
      auto reason = matrix->transposeLoad(
          load, ptr, type, rewriter,
          [&](Value v, Type t) { return lift(v, t); }, replacement);
      if (!reason.empty())
        return reject(reason);
      if (replacement)
        return success();
    }
    Value mask = memoryMask(load.getMask(), type);
    Value other = load.getOther() ? lift(load.getOther(), type)
                                  : rewriter.create<arith::ConstantOp>(
                                        loc, rewriter.getZeroAttr(type));
    replacement = rewriter.create<triton::LoadOp>(
        loc, ptr, mask, mask ? other : Value{}, load.getBoundaryCheck(),
        load.getPadding(), load.getCache(), load.getEvict(),
        load.getIsVolatile());
    if (auto marker = load->getAttr("was_bool_to_int8"))
      replacement->setAttr("was_bool_to_int8", marker);

    return success();
  }

  LogicalResult emitComputation(Operation *op,
                                const BatchOpDescriptor &descriptor,
                                Operation *&replacement) {
    if (op->getNumResults() != 1)
      return reject("UNSUPPORTED_RESULT_SCHEMA");
    if (descriptor.model != BatchModel::Elementwise &&
        !isa<triton::AddPtrOp, triton::PtrToIntOp>(op))
      return reject("BASIC_OP_NOT_IMPLEMENTED");
    auto type = liftedType(op->getResult(0).getType());
    auto inputs = llvm::map_to_vector(
        op->getOperands(), [&](Value v) { return liftLike(v, type); });
    if (llvm::is_contained(inputs, Value{}))
      return bindingError();
    auto result = rewriteBatchElementwise(
        op, descriptor, inputs, type, [&] { return liveFor(type); }, rewriter);
    if (failed(result))
      return bindingError("missing active mask for an inactive lane");
    replacement = *result;
    return success();
  }

  // Verify one generated operation per source effect before erasing sources.
  LogicalResult verifyEffects() {
    auto module = function->getParentOfType<ModuleOp>();
    for (auto [source, generated] : llvm::zip_equal(
             workspace.sourceAccesses(), workspace.semanticAccesses)) {
      if (!generated || generated->getName() != source->getName())
        return module.emitError("missing or invalid planned memory effect");
      if (auto load = dyn_cast<triton::LoadOp>(generated)) {
        auto old = cast<triton::LoadOp>(source);
        if (load.getCache() != old.getCache() ||
            load.getEvict() != old.getEvict() ||
            load.getIsVolatile() != old.getIsVolatile())
          return module.emitError("planned load policy changed");
      }
    }
    return success();
  }
};
} // namespace

BatchRewrite::Result BatchRewrite::lowerLanes(const MatrixLanes *matrix) {
  report.selectedAxis = axis;
  report.laneWidth = request.factor;
  if (failed(addProgramGridHiddenExtentArguments(function, 3)))
    return reject("HIDDEN_ARGUMENT_CONFLICT");

  auto group = LaneEmitter(function, workspace, *plan, pidSources[axis],
                           programLoopOp, originalArgCount, matrix)
                   .emit(originals);
  if (!group.hasValue()) {
    if (group.status() == decltype(group)::Status::InternalError)
      return failure();
    applyBatchDiagnostic(report, group.diagnostic());
    return std::move(report);
  }
  return finalizeLanes(std::move(group).takeValue(), matrix != nullptr);
}
} // namespace mlir::triton::cfg
