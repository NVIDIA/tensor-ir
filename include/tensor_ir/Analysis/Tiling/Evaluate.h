// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_ANALYSIS_TILING_EVALUATE_H_
#define TENSOR_IR_ANALYSIS_TILING_EVALUATE_H_

#include "tensor_ir/Analysis/Tiling/Arch.h"
#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/Support/LLVM.h"

#include <array>
#include <cstdint>
#include <utility>

/// Tiling evaluator: an analytical cost model for tiling a normalized TensorIR
/// computation.
///
/// A computation is executed as a grid of blocks, where each block computes one
/// tile of the main iteration space. The evaluator estimates the per-block costs of
/// a tiling configuration, so that configurations can be ranked without
/// generating code. It does not produce timings; the results are only
/// meaningful relative to other configurations.
///
/// The evaluator traverses an `nv_tensor_ir.compute`, using its explicit
/// operation domains and boundary buffer views to estimate computation and
/// memory accesses.
///
/// A tiling configuration consists of:
///
/// - The tile shape, with one power-of-two size per dimension of the main
///   iteration space. Reduced and contracting dimensions are not part of the
///   iteration space.
/// - The reduction tile size, the number of elements of the reduced (or
///   contracting) dimensions processed per loop iteration. It is distributed
///   between these dimensions.
///
/// The evaluation estimates:
///
/// - The number of blocks covering the iteration space.
/// - The register and shared memory storage, as the peak over the iteration
///   spaces. The register storage assumes that every live value of a tile is
///   kept in registers.
/// - The number of memory accesses and accessed sectors (loads and stores),
///   the number of loop iterations over the reduction tiles, and the number of
///   tensor core operations per MMA generation.
///
/// Typical use:
///
///   auto evaluator = TilingEvaluator::create(compute, archInfo);
///   if (failed(evaluator)) return failure();
///   for (const TilingConfig &config : candidates) {
///     if (auto eval = evaluator->evaluate(config); succeeded(eval)) { ... }
///   }
///
/// `create` fails with a diagnostic when the computation boundary is not made of
/// buffer views. `evaluate` fails silently for invalid configurations, and
/// with a diagnostic for layouts that cannot be evaluated with the given tile
/// shape.

namespace mlir::nv_tensor_ir {
namespace tiling_analysis {

/// Tiling configuration.
class TilingConfig {
public:
  /// Returns the tiling config, if the tile sizes are valid.
  static FailureOr<TilingConfig> get(SmallVector<int32_t> tileShape,
                                     int32_t reductionTileSize);

  ArrayRef<int32_t> getTileShape() const { return tileShape; }
  int32_t getReductionTileSize() const { return reductionTileSize; }

  friend llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                       const TilingConfig &config);

private:
  TilingConfig(SmallVector<int32_t> tileShape, int32_t reductionTileSize)
      : tileShape(std::move(tileShape)), reductionTileSize(reductionTileSize) {}

  /// Tile shape for the main iteration space, for example [16,32,64]
  SmallVector<int32_t> tileShape;
  /// Reduction tile size for reduction/matmul operations.
  int32_t reductionTileSize = 1;

  friend class EvaluationProgramIterator;
};

/// Tiling evaluation result.
struct TilingEvaluation {
  /// Number of execution blocks.
  int64_t blockCount = 1;

  /// Estimate register storage size for the tiles.
  int64_t registerStorageBytes = 0;

  /// Estimate shared memory storage size for the tiles.
  int64_t sharedStorageBytes = 0;

  /// Number of memory accesses (loads/stores).
  int64_t memoryAccessCount = 0;

  /// Estimate cost of memory accesses (~number of sectors).
  int64_t memoryAccessCost = 0;

  /// Number of loop iterations.
  int64_t loopIterationCount = 0;

  /// Number of TensorCore MMA operations (v2/v3/v5).
  std::array<int64_t, 3> mmaOperationCount = {0, 0, 0};

  /// Returns true if this tiling is expected to run faster than `other`.
  /// The total memory traffic is the main criterion, followed by the loop
  /// iterations, the number of blocks and the tensor core generation. Only
  /// evaluations of the same computation and architecture are comparable.
  bool operator<(const TilingEvaluation &other) const;

  friend llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                       const TilingEvaluation &eval);
};

/// Tiling evaluator implementation.
class TilingEvaluator {
public:
  /// Construct a new TilingEvaluator object.
  static FailureOr<TilingEvaluator> create(ComputeOp compute,
                                           const ArchInfo &archInfo);

  /// Evaluate the tiling configuration for the current computation.
  FailureOr<TilingEvaluation> evaluate(const TilingConfig &config);

  /// Basic getters.
  ComputeOp getCompute() const { return compute; }
  const ArchInfo &getArchInfo() const { return archInfo; }
  ArrayRef<int64_t> getIterationShape() const { return iterationShape; }
  ArrayRef<int64_t> getFixedTileSizes() const { return fixedTileSizes; }
  /// Destination buffer views of the non-streaming results, in result order.
  ArrayRef<Value> getResultBuffers() const { return resultBuffers; }

private:
  TilingEvaluator(ComputeOp compute, ArchInfo archInfo,
                  SmallVector<int64_t> iterationShape,
                  SmallVector<int64_t> fixedTileSizes,
                  SmallVector<Value> resultBuffers,
                  DenseMap<Operation *, SmallVector<int>> liveSizes)
      : compute(compute), archInfo(archInfo),
        iterationShape(std::move(iterationShape)),
        fixedTileSizes(std::move(fixedTileSizes)),
        resultBuffers(std::move(resultBuffers)),
        liveSizes(std::move(liveSizes)) {}

  ComputeOp compute;
  ArchInfo archInfo;
  SmallVector<int64_t> iterationShape;
  SmallVector<int64_t> fixedTileSizes;
  SmallVector<Value> resultBuffers;
  DenseMap<Operation *, SmallVector<int>> liveSizes;

  friend class EvaluationProgramIterator;
};

/// Traverse normalized SSA values while projecting dimension properties through
/// operation indexing maps. A property is a tile extent or a root-axis index.
class ProgramIterator {
public:
  ProgramIterator(ComputeOp compute, SmallVector<int64_t> dimensions)
      : compute(compute), dimensions(std::move(dimensions)) {
    for (size_t axis = 0; axis < this->dimensions.size(); ++axis) {
      dimensionIds.push_back(axis);
    }
  }
  virtual ~ProgramIterator() = default;
  virtual LogicalResult dispatch(Value value);
  /// Process a boundary buffer view, or a value without one (null).
  virtual LogicalResult processTensor(TypedValue<MemRefType> buffer) = 0;
  virtual LogicalResult processComposite(ValueRange values);
  virtual LogicalResult processReduction(Operation *op);
  virtual LogicalResult processMatmul(ContractionOp op);

protected:
  LogicalResult processOperands(Operation *op);
  virtual void startOperand(Operation *op) {}
  virtual SmallVector<int64_t> getReductionDimensions(Operation *op);
  ComputeOp compute;
  SmallVector<int64_t> dimensions;
  /// Coordinate axes distinguish equal-sized tiles reached through permutations.
  SmallVector<int64_t> dimensionIds;
  int64_t unitDimension = -1;
};

SmallVector<int64_t> getReductionShape(Operation *op);

} // namespace tiling_analysis
} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_ANALYSIS_TILING_EVALUATE_H_
