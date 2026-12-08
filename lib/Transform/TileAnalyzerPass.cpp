// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Analysis/ComputeBoundary.h"
#include "tensor_ir/Analysis/GpuArchitecture.h"
#include "tensor_ir/Analysis/TileCandidateGenerator.h"
#include "tensor_ir/Analysis/Tiling/Evaluate.h"
#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Dialect/TensorIRAttrs.h"
#include "tensor_ir/Transform/Passes.h"
#include "tensor_ir/Utils/Utils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <climits>
#include <utility>

#define DEBUG_TYPE "tile-analyzer"

namespace mlir::nv_tensor_ir {

// Include the generated pass definitions
#define GEN_PASS_DEF_TILEANALYZERPASS
#include "tensor_ir/Transform/Passes.h.inc"

namespace {

/// The extent that candidate generation assumes for a dynamic dimension, and
/// the tile size of a dynamic dimension in the fallback tile.
constexpr int32_t kNominalDynamicExtent = 128;
/// Tile-size limit for the conservative fallback path used when the candidate
/// generator cannot produce any valid tile (e.g., small or awkwardly shaped
/// iteration spaces).
constexpr int32_t kMaxFallbackTileSize = 128;

/// Generate a conservative fallback tile from the iteration space shape, in
/// which dynamic dimensions have kNominalDynamicExtent. Dims get bit_floor
/// clamped to kMaxFallbackTileSize. Dims constrained to a fixed tile size
/// (a dimension that a result projects) override the result.
static SmallVector<int32_t>
generateFallbackTile(ArrayRef<DimSize> iterShape,
                     const llvm::DenseMap<size_t, DimSize> &fixedTileDims) {
  SmallVector<int32_t> tile(iterShape.size());
  for (size_t i = 0; i < iterShape.size(); ++i) {
    DimSize dim = iterShape[i];
    if (dim == 1) {
      tile[i] = 1;
    } else {
      uint64_t po2 = llvm::bit_floor(static_cast<uint64_t>(dim));
      tile[i] =
          static_cast<int32_t>(std::min<uint64_t>(po2, kMaxFallbackTileSize));
    }
  }
  for (auto [dim, size] : fixedTileDims) {
    tile[dim] = static_cast<int32_t>(size);
  }
  return tile;
}

/// Information about the iteration space of a normalized computation.
struct IterationSpaceInfo {
  /// Common iteration space shape (shared by all sources), with
  /// kNominalDynamicExtent for dynamic extents.
  SmallVector<DimSize> shape;
  /// Per-source strides (one per boundary buffer view)
  SmallVector<SmallVector<DimSize>> allStrides;
  /// Per-source element sizes in bytes
  SmallVector<DimSize> allElementSizeBytes;

  /// Dimensions along which the computation fixes the tile size.
  llvm::DenseMap<size_t, DimSize> fixedTileDims;
};

class SourceInfoCollector : public tiling_analysis::ProgramIterator {
public:
  SourceInfoCollector(ComputeOp compute, IterationSpaceInfo &info)
      : ProgramIterator(
            compute, llvm::to_vector(llvm::seq<int64_t>(0, info.shape.size()))),
        info(info) {}

  LogicalResult dispatch(Value value) override {
    if (value.getDefiningOp<ScanSliceOp>()) {
      return success();
    }
    auto &frames = visited[value];
    if (llvm::is_contained(frames, dimensions)) {
      return success();
    }
    frames.push_back(dimensions);
    return ProgramIterator::dispatch(value);
  }

  LogicalResult processTensor(TypedValue<MemRefType> buffer) override {
    if (!buffer) {
      return success();
    }
    MemRefType type = buffer.getType();
    auto [strides, offset] = type.getStridesAndOffset();
    recordStrides(type.getShape(), strides, type.getElementType());
    return success();
  }

  /// Records the strides of a buffer view along the root dimensions it
  /// enumerates. Root dimensions it does not enumerate keep stride zero.
  void recordStrides(ArrayRef<int64_t> shape, ArrayRef<int64_t> bufferStrides,
                     Type elementType) {
    SmallVector<DimSize> strides(info.shape.size(), 0);
    for (auto [axis, extent, stride] : llvm::enumerate(shape, bufferStrides)) {
      int64_t root = dimensions[axis];
      if (root >= 0 && (extent != 1 || info.shape[root] == 1)) {
        strides[root] = stride;
      }
    }
    unsigned bits = elementType.getIntOrFloatBitWidth();
    info.allStrides.push_back(std::move(strides));
    info.allElementSizeBytes.push_back(
        static_cast<DimSize>(std::max(1u, bits / CHAR_BIT)));
  }

  LogicalResult processReduction(Operation *) override { return success(); }
  LogicalResult processMatmul(ContractionOp) override { return success(); }

private:
  IterationSpaceInfo &info;
  DenseMap<Value, SmallVector<SmallVector<int64_t>>> visited;
};

/// Collect boundary strides in the normalized root coordinate system.
FailureOr<IterationSpaceInfo> extractIterationSpace(ComputeOp compute) {
  IterationSpaceInfo info;
  // Candidate generation reasons about concrete extents.
  info.shape = llvm::map_to_vector(
      compute.getIterationShape(), [](int64_t extent) -> DimSize {
        return ShapedType::isDynamic(extent) ? kNominalDynamicExtent : extent;
      });
  SourceInfoCollector collector(compute, info);
  if (failed(collector.processComposite(
          compute.getBody().front().getTerminator()->getOperands()))) {
    return failure();
  }
  // A streaming scan_slice result stores one slice per scan step.
  Operation *terminator = compute.getBody().front().getTerminator();
  for (auto [result, yielded] :
       llvm::zip_equal(compute->getResults(), terminator->getOperands())) {
    bufferization::MaterializeInDestinationOp destination =
        getResultDestination(cast<OpResult>(result));
    if (!destination) {
      return compute.emitOpError()
             << "expects result #" << cast<OpResult>(result).getResultNumber()
             << " to materialize into a buffer view";
    }
    auto type = cast<MemRefType>(destination.getDest().getType());
    auto [strides, offset] = type.getStridesAndOffset();
    SmallVector<int64_t> shape(type.getShape());
    if (std::optional<int64_t> dim = getStreamingDimension(yielded)) {
      shape.erase(shape.begin() + *dim);
      strides.erase(strides.begin() + *dim);
    }
    if (shape.size() != info.shape.size()) {
      return compute.emitOpError()
             << "expects each result to span the iteration space";
    }
    collector.recordStrides(shape, strides, type.getElementType());
  }
  MLIR_ASSIGN_OR_RETURN(SmallVector<int64_t> fixedTileSizes,
                        compute.getFixedTileSizes());
  for (auto [dim, size] : llvm::enumerate(fixedTileSizes)) {
    if (size != 0) {
      info.fixedTileDims[dim] = size;
    }
  }
  LLVM_DEBUG({
    llvm::dbgs() << "TileAnalyzerPass: extracted iteration space: shape="
                 << vectorToString(info.shape) << " (" << info.allStrides.size()
                 << " source(s))\n";
    for (size_t i = 0; i < info.allStrides.size(); ++i) {
      llvm::dbgs() << "  source[" << i
                   << "] strides=" << vectorToString(info.allStrides[i])
                   << " elemBytes=" << info.allElementSizeBytes[i] << "\n";
    }
  });

  return info;
}

} // namespace

struct TileAnalyzerPass : public impl::TileAnalyzerPassBase<TileAnalyzerPass> {

  using TileAnalyzerPassBase::TileAnalyzerPassBase;

  void runOnOperation() override {
    func::FuncOp function = getOperation();
    if (!function->hasAttr(TensorIRDialect::getBufferizedProgramAttrName())) {
      return;
    }

    // Validate pass options. max_candidates must be >= 1 — a value of 0 (or
    // negative) would silently produce zero candidates from the generator and
    // then mask the misconfiguration via the fallback path. Reject it up front
    // so users get a clear error instead of opaque downstream behavior.
    if (max_candidates <= 0) {
      function.emitError()
          << "Invalid pass option: max-candidates must be > 0, "
             "got "
          << max_candidates.getValue();
      return signalPassFailure();
    }

    // Step 1: Early exit — tile already provided.
    // Skip candidate generation when a tile or candidate list is already known
    // from tensor-ir attributes. TileSelectionPass will handle verification
    // and annotation.
    if (function->hasAttr(TensorIRDialect::getTileSizeAttrName())) {
      LLVM_DEBUG(llvm::dbgs()
                 << "TileAnalyzerPass: tile_size already set on "
                 << function.getSymName()
                 << " (from tensor-ir), skipping candidate generation\n");
      return;
    }
    if (function->hasAttr(TensorIRDialect::getTileCandidatesAttrName())) {
      LLVM_DEBUG(llvm::dbgs()
                 << "TileAnalyzerPass: tile_candidates already set on "
                 << function.getSymName()
                 << " (from tensor-ir), skipping candidate generation\n");
      return;
    }

    // Step 2: Extract the iteration space of each normalized computation.
    SmallVector<ComputeOp> computes(
        function.getBody().front().getOps<ComputeOp>());
    if (computes.empty()) {
      function.emitError("expected a normalized computation");
      return signalPassFailure();
    }
    for (ComputeOp compute : computes) {
      if (compute.getTileSizeAttr() || compute.getTileCandidatesAttr()) {
        continue;
      }
      auto iterSpaceInfo = extractIterationSpace(compute);
      if (failed(iterSpaceInfo)) {
        return signalPassFailure();
      }

      auto &info = *iterSpaceInfo;

      auto cc = symbolizeComputeCapability(computeCapability);
      if (!cc) {
        function.emitError("Invalid compute capability for tile analysis: ")
            << computeCapability;
        return signalPassFailure();
      }
      GpuArchitecture gpu(/*warpSize=*/32, /*l1CacheLineSize=*/128, *cc,
                          /*numSMs=*/sm_count);
      TileCandidateGenerator generator(gpu, max_candidates);

      // Step 3: Generate tile candidates using all operands' strides
      // for per-operand coalescing analysis.
      auto candidates = generator.generateCandidates(
          info.shape, info.allStrides, info.allElementSizeBytes,
          info.fixedTileDims);

      // When the byte-weighted/smem tracks produce no valid candidates (e.g.
      // small or awkwardly shaped iteration spaces), synthesize a single
      // conservative fallback tile derived from the iteration space shape.
      // This guarantees that TileAnalyzerPass always emits at least one
      // candidate when the graph carries no tile_size attribute, so downstream
      // passes (TileSelectionPass) and external consumers
      // (Compiler::analyzeGraph) never have to handle a missing
      // "tile_candidates" attribute.
      if (candidates.empty()) {
        auto fallback = generateFallbackTile(info.shape, info.fixedTileDims);
        LLVM_DEBUG(llvm::dbgs()
                   << "TileAnalyzerPass: no candidates from generator for "
                   << function.getSymName() << "; using fallback tile "
                   << vectorToString(fallback) << "\n");
        candidates.push_back({std::move(fallback), 0.0f, "Fallback"});
      }

      // Step 4: Annotate IR with results.
      MLIRContext *ctx = function.getContext();
      SmallVector<Attribute> candidateAttrs;
      for (const auto &c : candidates) {
        candidateAttrs.push_back(DenseI32ArrayAttr::get(ctx, c.tileShape));
      }
      ArrayAttr candidatesAttr = ArrayAttr::get(ctx, candidateAttrs);
      compute.setTileCandidatesAttr(candidatesAttr);

      LLVM_DEBUG({
        llvm::dbgs() << "TileAnalyzerPass: generated " << candidates.size()
                     << " candidates for " << function.getSymName() << ":\n";
        for (size_t i = 0; i < candidates.size(); ++i) {
          llvm::dbgs() << "  [" << i << "] "
                       << vectorToString(candidates[i].tileShape)
                       << " (score: " << candidates[i].score << ", "
                       << candidates[i].rationale << ")\n";
        }
      });
    }
  }
};

} // namespace mlir::nv_tensor_ir
