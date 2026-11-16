// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Analysis/ShapeOracle.h"
#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Transform/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/STLExtras.h"

namespace mlir::nv_tensor_ir {
#define GEN_PASS_DEF_RESOLVEDIMQUERIESPASS
#include "tensor_ir/Transform/Passes.h.inc"
} // namespace mlir::nv_tensor_ir

using namespace mlir;
using namespace mlir::nv_tensor_ir;

namespace {
struct ResolveDimQueriesPass
    : nv_tensor_ir::impl::ResolveDimQueriesPassBase<ResolveDimQueriesPass> {
  void runOnOperation() override;
};
} // namespace

void ResolveDimQueriesPass::runOnOperation() {
  GraphOp graph = getOperation();
  SmallVector<DimOp> queries;
  graph.walk([&](DimOp op) {
    auto argument = dyn_cast<BlockArgument>(op.getInput());
    if (!argument || argument.getOwner() != graph.getBody()) {
      queries.push_back(op);
    }
  });
  if (queries.empty()) {
    markAllAnalysesPreserved();
    return;
  }

  const ShapeOracle &oracle = getAnalysis<ShapeOracle>();
  if (failed(oracle.verify())) {
    return signalPassFailure();
  }
  SmallVector<PolyExpr> expressions;
  for (DimOp op : queries) {
    FailureOr<PolyExpr> extent =
        oracle.getExtent(op.getInput(), op.getDimension());
    if (failed(extent)) {
      op.emitOpError("cannot determine queried extent");
      return signalPassFailure();
    }
    expressions.push_back(*extent);
  }

  IRRewriter rewriter(&getContext());
  MaterializationCache cache;
  // Replacements in one isolated region are inserted, in order, before the
  // original first operation of its entry block, so each dominates the
  // queries of the region and the replacements built after it.
  DenseMap<Region *, Operation *> anchors;
  SmallVector<Value> replacements;
  for (auto [op, expression] : llvm::zip_equal(queries, expressions)) {
    Region *region = op->getParentRegion();
    while (!region->getParentOp()->hasTrait<OpTrait::IsIsolatedFromAbove>()) {
      region = region->getParentOp()->getParentRegion();
    }
    rewriter.setInsertionPoint(
        anchors.try_emplace(region, &region->front().front()).first->second);

    // Graph arguments are out of reach in a region isolated from the graph
    // body, so only constant extents can be materialized there.
    if (region != &graph.getGraphBody()) {
      std::optional<int64_t> constant = expression.getConstantInt64();
      if (!constant) {
        op.emitOpError() << "cannot express dimension " << op.getDimension()
                         << " as a constant in an isolated region";
        return signalPassFailure();
      }
      Value replacement =
          arith::ConstantIndexOp::create(rewriter, op.getLoc(), *constant);
      replacements.push_back(replacement);
      continue;
    }

    // Materialization only inserts computations of graph arguments. No
    // existing operation, use or type changes until every query is resolved,
    // so the oracle's captured facts and query handles remain valid.
    FailureOr<OpFoldResult> extent =
        oracle.materialize(rewriter, op.getLoc(), expression, cache);
    if (failed(extent)) {
      op.emitOpError() << "cannot express dimension " << op.getDimension()
                       << " using graph arguments";
      return signalPassFailure();
    }
    Value replacement =
        getValueOrCreateConstantIndexOp(rewriter, op.getLoc(), *extent);
    replacements.push_back(replacement);
  }

  // Replacements depend only on graph arguments, constants and the newly
  // emitted IR;
  // replacing one scalar query cannot invalidate another query or replacement.
  for (auto [op, replacement] : llvm::zip_equal(queries, replacements)) {
    rewriter.replaceOp(op, replacement);
  }
}
