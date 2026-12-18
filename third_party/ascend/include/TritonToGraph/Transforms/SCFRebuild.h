// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_TRANSFORMS_SCF_REBUILD_H
#define TRITON_TO_GRAPH_TRANSFORMS_SCF_REBUILD_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <array>

namespace mlir::triton::graph {
/// Rebuild verified, single-block SCF regions. The emitter handles yields
/// and value mappings. On failure the caller discards the partial rewrite.
using EmitSCFOp = llvm::function_ref<LogicalResult(Operation *)>;

inline FailureOr<ResultRange> rebuildIf(OpBuilder &b, scf::IfOp source,
                                        Value condition, TypeRange types,
                                        EmitSCFOp emit) {
  OpBuilder::InsertionGuard guard(b);
  auto branch =
      b.create<scf::IfOp>(source.getLoc(), types, condition, false, false);
  branch->setAttrs(source->getAttrs());
  for (auto [from, to] :
       llvm::zip_equal(source->getRegions(), branch->getRegions())) {
    if (from.empty())
      continue;
    b.createBlock(&to);
    for (Operation &op : from.front())
      if (failed(emit(&op)))
        return failure();
  }
  return branch.getResults();
}

/// Optionally yield the initial values explicitly when the loop is empty.
inline FailureOr<ResultRange>
rebuildFor(OpBuilder &b, scf::ForOp source, std::array<Value, 3> bounds,
           ValueRange init, bool guardEmpty,
           llvm::function_ref<LogicalResult(scf::ForOp)> bind, EmitSCFOp emit) {
  OpBuilder::InsertionGuard guard(b);
  auto [lower, upper, step] = bounds;
  Location loc = source.getLoc();
  scf::IfOp gate;
  if (guardEmpty) {
    auto pred = source.getUnsignedCmp() ? arith::CmpIPredicate::ult
                                        : arith::CmpIPredicate::slt;
    Value enters = b.create<arith::CmpIOp>(loc, pred, lower, upper);
    gate = b.create<scf::IfOp>(loc, init.getTypes(), enters, false, false);
    b.createBlock(&gate.getThenRegion());
  }
  auto loop = b.create<scf::ForOp>(loc, lower, upper, step, init);
  loop->setAttrs(source->getAttrs());
  loop.getBody()->clear(); // Drop the implicit yield for a resultless loop.
  b.setInsertionPointToEnd(loop.getBody());
  if (failed(bind(loop)))
    return failure();
  for (Operation &op : *source.getBody())
    if (failed(emit(&op)))
      return failure();
  if (!gate)
    return loop.getResults();
  b.setInsertionPointAfter(loop);
  b.create<scf::YieldOp>(loc, loop.getResults());
  b.createBlock(&gate.getElseRegion());
  b.create<scf::YieldOp>(loc, init);
  return gate.getResults();
}
} // namespace mlir::triton::graph
#endif
