// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Analysis/ComputeBoundary.h"
#include "tensor_ir/Analysis/GpuArchitecture.h"
#include "tensor_ir/Analysis/TileCandidateGenerator.h"
#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Transform/Passes.h"
#include "tensor_ir/Utils/Utils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"

#include <algorithm>

using namespace mlir;
using namespace mlir::nv_tensor_ir;

namespace mlir::nv_tensor_ir {
#define GEN_PASS_DEF_TILESELECTIONPASS
#include "tensor_ir/Transform/Passes.h.inc"
} // namespace mlir::nv_tensor_ir

namespace {
struct TileSelectionPass
    : public nv_tensor_ir::impl::TileSelectionPassBase<TileSelectionPass> {
  using TileSelectionPassBase::TileSelectionPassBase;
  void runOnOperation() override;
};
} // namespace

void TileSelectionPass::runOnOperation() {
  func::FuncOp function = getOperation();
  if (!function->hasAttr(TensorIRDialect::getBufferizedProgramAttrName())) {
    return;
  }
  SmallVector<ComputeOp> computes(
      function.getBody().front().getOps<ComputeOp>());
  if (computes.empty()) {
    function.emitError("expected a normalized computation");
    return signalPassFailure();
  }
  StringRef tileName = TensorIRDialect::getTileSizeAttrName();
  StringRef candidatesName = TensorIRDialect::getTileCandidatesAttrName();
  auto bestCandidate =
      [&](ArrayAttr candidates) -> FailureOr<DenseI32ArrayAttr> {
    if (!candidates) {
      return DenseI32ArrayAttr();
    }
    if (candidates.empty()) {
      return function.emitError(
          "tile_candidates is empty and no tile shape provided "
          "through tensor-ir or compilation options");
    }
    auto best = dyn_cast<DenseI32ArrayAttr>(candidates[0]);
    if (!best) {
      return function.emitError(
          "tile_candidates[0] is not a DenseI32ArrayAttr");
    }
    return best;
  };
  SmallVector<int32_t> globalTile;
  bool hasGlobalTile = false;
  if (!tile_size.empty()) {
    globalTile.assign(tile_size.begin(), tile_size.end());
    hasGlobalTile = true;
  } else {
    auto tileAttr = function->getAttrOfType<DenseI32ArrayAttr>(tileName);
    if (!tileAttr) {
      auto best =
          bestCandidate(function->getAttrOfType<ArrayAttr>(candidatesName));
      if (failed(best)) {
        return signalPassFailure();
      }
      tileAttr = *best;
    }
    if (tileAttr) {
      llvm::append_range(globalTile, tileAttr.asArrayRef());
      hasGlobalTile = true;
    }
  }
  size_t totalRank = 0;
  for (ComputeOp compute : computes) {
    totalRank += compute.getIterationShape().size();
  }
  if (hasGlobalTile && computes.size() > 1 && globalTile.size() != totalRank) {
    function.emitError() << "Selected tile " << vectorToString(globalTile)
                         << " does not match total iteration-space rank "
                         << totalRank;
    return signalPassFailure();
  }
  size_t tileOffset = 0;
  for (ComputeOp compute : computes) {
    SmallVector<int64_t> shape = compute.getIterationShape();
    SmallVector<int32_t> selected;
    if (hasGlobalTile) {
      auto values = ArrayRef(globalTile).drop_front(tileOffset);
      if (computes.size() > 1) {
        values = values.take_front(shape.size());
      }
      llvm::append_range(selected, values);
    } else {
      DenseI32ArrayAttr tileAttr = compute.getTileSizeAttr();
      if (!tileAttr) {
        auto best = bestCandidate(compute.getTileCandidatesAttr());
        if (failed(best)) {
          return signalPassFailure();
        }
        tileAttr = *best;
      }
      if (!tileAttr) {
        function.emitError(
            "No tile shape source available. Expected one of: "
            "tile_size pass option, \"tile_size\" or \"tile_candidates\" on "
            "the program, or \"tile_candidates\" from TileAnalyzerPass");
        return signalPassFailure();
      }
      llvm::append_range(selected, tileAttr.asArrayRef());
    }

    if (failed(
            compute.verifyTileShape(llvm::to_vector_of<int64_t>(selected)))) {
      return signalPassFailure();
    }
    SmallVector<int64_t> validationShape(shape);
    for (auto [dim, extent] : llvm::enumerate(validationShape)) {
      if (ShapedType::isDynamic(extent)) {
        validationShape[dim] = std::max<int64_t>(1, selected[dim]);
      }
    }
    GpuArchitecture gpu(/*warp_size=*/32, /*cache_line=*/128);
    TileCandidateGenerator generator(gpu, /*maxCandidates=*/1);
    if (!generator.isValidTile(selected, validationShape)) {
      function.emitError() << "Selected tile " << vectorToString(selected)
                           << " is not valid for iteration space "
                           << vectorToString(shape);
      return signalPassFailure();
    }
    tileOffset += shape.size();
    compute.removeTileCandidatesAttr();
    compute.setTileSizeAttr(
        DenseI32ArrayAttr::get(function.getContext(), selected));
  }
  function->removeAttr(candidatesName);
  function->removeAttr(tileName);
}
