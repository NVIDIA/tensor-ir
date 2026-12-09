// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Analysis/Tiling/Evaluate.h"

#include "tensor_ir/Analysis/ComputeBoundary.h"
#include "tensor_ir/Utils/Utils.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <optional>
#include <utility>

#define DEBUG_TYPE "tiling-analysis-evaluate"

namespace mlir::nv_tensor_ir {
namespace tiling_analysis {

/// Size value used for dynamic dimensions.
constexpr int64_t kDynamicSizeValue = 128;

/// Overhead of load masking (bytes).
constexpr int kLoadMaskingOverhead = 2 * kRegisterSize;

/// ----- Liveness analysis ----------------------------------------------------
///
/// The register storage of a tile is estimated as the number of tile elements
/// times the peak number of bytes that are live per tile element. Each tile
/// element is computed independently, so it is enough to track the element
/// types of the live values, not their tensor shapes.
///
/// The analysis works on the block order of the computation, which is
/// used as the schedule; operations are never reordered to reduce the register
/// pressure. A value is live from its definition to its last use, and block
/// arguments are live from the start of the block. Operations are assumed to
/// update their operands in place: operands at their last use are released
/// before the results are allocated, so a chain of unary operations only needs
/// the larger of its input and output sizes. An operand used multiple times by
/// the same operation is released once.
///
/// The live values are restricted to a single iteration space. Starting from
/// the root values of the iteration space, the values are collected backwards
/// through their defining operations, stopping at reduction and matmul
/// operations. Their results belong to the outer iteration space, while their
/// operands are computed in nested iteration spaces with separate storage. The
/// evaluator calculates the live sizes of:
///
/// - the main iteration space, from the computation results;
/// - each matmul operand, as the operands are tiled independently;
/// - all operands of a reduction together (ReduceUD has one iteration space).

/// Liveness range for a value: [start, end)
using LivenessRange = std::pair<int, int>;
using LivenessRangeMap = DenseMap<Value, LivenessRange>;
using IterationSpaceValues = DenseSet<Value>;

/// Calculate the liveness ranges for the given block.
LivenessRangeMap getLivenessRangeMap(Block *block) {
  LivenessRangeMap livenessRanges;
  for (auto arg : block->getArguments()) {
    livenessRanges[arg] = {-1, -1};
  }
  for (auto [idx, op] : llvm::enumerate(block->getOperations())) {
    for (auto operand : op.getOperands()) {
      livenessRanges.try_emplace(operand, LivenessRange{-1, idx});
      livenessRanges[operand].second = idx;
    }
    for (auto result : op.getResults()) {
      livenessRanges[result] = {idx, idx};
    }
  }
  return livenessRanges;
}

/// Collect the values in the iteration space of the given inputs.
IterationSpaceValues getIterationSpaceValues(Block *block, ValueRange initial) {
  IterationSpaceValues result;
  SmallVector<Value> worklist(initial.begin(), initial.end());
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    if (isa<RankedTensorType>(current.getType()) &&
        result.insert(current).second) {
      if (Operation *op = current.getDefiningOp()) {
        // Stop at iteration space boundary.
        auto domain = dyn_cast<IterationDomainOpInterface>(op);
        if (op->getBlock() != block || (domain && domain.hasReductionLoops())) {
          continue;
        }
        // Index operands, such as dynamic extents, occupy no tile storage.
        for (auto operand : op->getOperands()) {
          if (!isa<IndexType>(operand.getType())) {
            worklist.push_back(operand);
          }
        }
      }
    }
  }
  return result;
}

/// Calculate the storage needed for the element type.
int getSizeBytes(Type type) {
  return llvm::divideCeil(
      mlir::getElementTypeOrSelf(type).getIntOrFloatBitWidth(), 8);
}

/// Calculate the storage needed for one tile element in the iteration space.
int calculateMaxLiveSize(Block *block, const LivenessRangeMap &livenessRanges,
                         const IterationSpaceValues &activeValues) {
  // Input tensors are live from the beginning of the normalized computation.
  int liveSize = 0;
  for (const auto &[value, range] : livenessRanges) {
    if (range.first < 0 && activeValues.contains(value)) {
      liveSize += getSizeBytes(value.getType());
    }
  }
  int maxLiveSize = liveSize;

  // Helper for getting the index of a value in a range.
  auto getIndex = [](ValueRange c, Value v) -> unsigned {
    return llvm::find(c, v) - c.begin();
  };

  // Process all operations in the block, while any values are live.
  // Assume the operations can update the values in-place.
  for (auto [idx, op] : llvm::enumerate(block->getOperations())) {
    // Remove values that are no longer live.
    // Make sure to process each value only once.
    for (auto [pos, operand] : llvm::enumerate(op.getOperands())) {
      if (auto it = livenessRanges.find(operand);
          it->second.second == static_cast<int>(idx) &&
          activeValues.contains(operand) &&
          getIndex(op.getOperands(), operand) == pos) {
        liveSize -= getSizeBytes(operand.getType());
      }
    }
    // Add values of the operation results.
    for (auto result : op.getResults()) {
      if (activeValues.contains(result)) {
        liveSize += getSizeBytes(result.getType());
      }
    }
    // Update the maximum live size.
    maxLiveSize = std::max(maxLiveSize, liveSize);
  }
  return maxLiveSize;
}

/// Calculate the reduction tile shape by distributing the reduction tile size
/// evenly between the contracting dimensions.
SmallVector<int32_t>
calculateReductionTileShape(ArrayRef<int64_t> reductionShape,
                            int32_t reductionTileSize) {
  SmallVector<int32_t> tileShape;
  int rest = llvm::Log2_64(reductionTileSize);
  int dist = reductionShape.size();

  for (int64_t size : reductionShape) {
    int bits = std::min(llvm::Log2_64_Ceil(uint64_t(size)),
                        llvm::divideCeil(rest, dist--));
    rest -= bits;
    tileShape.push_back(1ull << bits);
  }
  return tileShape;
}

/// ----- Matmul evaluation ----------------------------------------------------
///
/// A matmul tile is described by its batch, M, N and K sizes, where K is the
/// reduction tile over the contracting dimensions. The evaluation iterator
/// tries the tensor core generations from the newest to the oldest, and uses
/// the first one that supports the element types, the tile size and the
/// architecture. If none applies, only the register storage of a plain
/// register implementation is reported.
///
/// All generations require equal floating-point operand types. One MMA
/// instruction consumes 32 bytes of K per row, so K must be a multiple of
/// `32 / elementSize` elements.
///
/// - MMAv5 requires M of 64 or 128 and N of at most 256 (multiple of 8). The
///   RHS tile is stored in shared memory, and the accumulator lives in tensor
///   memory, so it does not use registers. One instruction is counted per
///   K step and batch.
/// - MMAv3 requires M of 64 (one warpgroup) with the same N limits. The RHS
///   tile is stored in shared memory, and the accumulator is stored in
///   registers. One instruction is counted per K step and batch.
/// - MMAv2 requires M and N to be multiples of 16 and 8. The LHS, RHS and
///   accumulator tiles are stored in registers, and one instruction is counted
///   per 16x8 output fragment, K step and batch.
///
/// The shared memory tiles must fit into the shared memory of one SM. For MMAv5
/// and MMAv3, the RHS only needs registers if it is computed: an RHS loaded
/// directly from a boundary buffer (through view operations only) is
/// copied to shared memory without passing through registers. The LHS storage
/// uses the live size of the LHS operand iteration space, since its operand
/// values must pass through registers.

struct MmaTileSize {
  int64_t b, m, n, k;
};

bool checkMmaTypes(ContractionOp matmul) {
  Type aType = matmul.getA().getType().getElementType();
  Type bType = matmul.getB().getType().getElementType();
  return aType == bType && aType.isFloat();
}

/// Whether `value` is loaded directly from a boundary buffer view.
bool isBoundaryInput(Value value) {
  while (Operation *op = value.getDefiningOp()) {
    if (!isa<ReshapeOp, tensor::CollapseShapeOp, tensor::ExpandShapeOp,
             TransposeOp, BroadcastOp>(op)) {
      return false;
    }
    value = op->getOperand(0);
  }
  return static_cast<bool>(getInputBuffer(value));
}

std::optional<TilingEvaluation> evaluateV5(ContractionOp matmul,
                                           const ArchInfo &archInfo,
                                           const MmaTileSize &tile,
                                           ArrayRef<int> liveSizes) {
  // Verify the types and the tile size.
  int kSize = 32 / getSizeBytes(matmul.getA().getType());
  bool isValid = checkMmaTypes(matmul) &&
                 (archInfo.tensorCoreVersions & kMMAv5) != 0 &&
                 (tile.m == 64 || tile.m == 128) &&
                 (tile.n % 8 == 0 && tile.n <= 256) && (tile.k % kSize == 0);

  // RHS must be stored in shared memory.
  int64_t sharedMemorySize =
      tile.b * tile.n * tile.k * getSizeBytes(matmul.getB().getType());
  if (!isValid || sharedMemorySize > archInfo.maxSharedMemoryPerSM * 1024) {
    return std::nullopt;
  }

  // LHS uses registers, RHS uses registers if any operations are applied.
  int64_t storageSize = tile.b * tile.m * tile.k * liveSizes[0];
  if (!isBoundaryInput(matmul.getB())) {
    int64_t rhsSize = tile.b * tile.n * tile.k * liveSizes[1];
    storageSize = std::max(storageSize, rhsSize);
  }

  int64_t mmaCount = tile.b * tile.k / kSize;
  TilingEvaluation result{};
  result.registerStorageBytes = storageSize;
  result.sharedStorageBytes = sharedMemorySize;
  result.mmaOperationCount = {0, 0, mmaCount};
  return result;
}

std::optional<TilingEvaluation> evaluateV3(ContractionOp matmul,
                                           const ArchInfo &archInfo,
                                           const MmaTileSize &tile,
                                           ArrayRef<int> liveSizes) {
  // Verify the types and the tile size.
  int kSize = 32 / getSizeBytes(matmul.getA().getType());
  bool isValid = checkMmaTypes(matmul) &&
                 (archInfo.tensorCoreVersions & kMMAv3) != 0 &&
                 (tile.m == 64) && (tile.n % 8 == 0 && tile.n <= 256) &&
                 (tile.k % kSize == 0);

  // RHS should be stored in shared memory.
  int64_t sharedMemorySize =
      tile.b * tile.n * tile.k * getSizeBytes(matmul.getB().getType());
  if (!isValid || sharedMemorySize > archInfo.maxSharedMemoryPerSM * 1024) {
    return std::nullopt;
  }

  // LHS uses registers, RHS uses registers if any operations are applied.
  int64_t storageSize = tile.b * tile.m * tile.k * liveSizes[0];
  if (!isBoundaryInput(matmul.getB())) {
    int64_t rhsSize = tile.b * tile.n * tile.k * liveSizes[1];
    storageSize = std::max(storageSize, rhsSize);
  }
  // Accumulator is stored in registers, must be live.
  storageSize +=
      tile.b * tile.m * tile.n * getSizeBytes(matmul.getResult().getType());

  int64_t mmaCount = tile.b * tile.k / kSize;
  TilingEvaluation result{};
  result.registerStorageBytes = storageSize;
  result.sharedStorageBytes = sharedMemorySize;
  result.mmaOperationCount = {0, mmaCount, 0};
  return result;
}

int64_t getMatmulRegisterStorage(ContractionOp matmul,
                                 const MmaTileSize &tile) {
  // Total storage needed by the matmul operation using registers.
  int64_t size = tile.m * tile.k * getSizeBytes(matmul.getA().getType()) +
                 tile.n * tile.k * getSizeBytes(matmul.getB().getType()) +
                 tile.m * tile.n * getSizeBytes(matmul.getResult().getType());
  return tile.b * size;
}

std::optional<TilingEvaluation> evaluateV2(ContractionOp matmul,
                                           const ArchInfo &archInfo,
                                           const MmaTileSize &tile,
                                           ArrayRef<int> liveSizes) {
  // Verify the types and the tile size.
  int kSize = 32 / getSizeBytes(matmul.getA().getType());
  bool isValid =
      checkMmaTypes(matmul) && (archInfo.tensorCoreVersions & kMMAv2) != 0 &&
      (tile.m % 16 == 0) && (tile.n % 8 == 0) && (tile.k % kSize == 0);
  if (!isValid) {
    return std::nullopt;
  }

  // LHS, RHS and accumulator must be stored in registers.
  int64_t lhsStorageSize = tile.b * tile.m * tile.k * liveSizes[0];
  int64_t rhsStorageSize = tile.b * tile.n * tile.k * liveSizes[1];
  int64_t registerStorage = getMatmulRegisterStorage(matmul, tile);

  int64_t mmaCount = tile.b * (tile.m / 16) * (tile.n / 8) * (tile.k / kSize);
  TilingEvaluation result{};
  result.registerStorageBytes =
      std::max(std::max(lhsStorageSize, rhsStorageSize), registerStorage);
  result.mmaOperationCount = {mmaCount, 0, 0};
  return result;
}

/// ----- Evaluation iterator --------------------------------------------------
///
/// The evaluation iterator estimates the cost of processing one tile (one
/// block) of the main iteration space. It visits normalized SSA values depth-first
/// and keeps a stack of partial evaluations: every visited layout pushes one
/// evaluation, and a parent operation combines the evaluations of its children
/// with their combination.
///
/// Tensor sources are the memory accesses. Each one counts as one access, and
/// the number of sectors is estimated from the CuTe layout clamped to the
/// tile shape:
///
/// - Broadcast dimensions (stride 0) are skipped.
/// - Dimensions with a stride below the sector size are densely packed.
///   Together they form one contiguous run per combination of the other
///   dimensions, which may straddle one extra sector if it is unaligned.
/// - Every step along a larger (or dynamic) stride starts a new run.
/// - Stores (output layouts) cost twice as much when the runs only partially
///   cover their sectors, modeling the read-modify-write: the runs are not a
///   whole number of sectors (e.g. single elements) or have gaps.
///
/// Tensor sources without a boundary buffer (e.g. constants) cost
/// nothing. The other layouts combine the evaluations of their children:
///
/// - Composite: the children are accessed together, so their memory accesses,
///   loops and MMA operations are added.
/// - Reduction: the costs of the reduction operand are repeated for every step
///   of the reduction tile over the reduced dimensions, and the steps are
///   counted as loop iterations.
/// - Matmul: the costs of the LHS and RHS operands are repeated for every K
///   step, and the steps are counted as loop iterations. The tensor core
///   evaluation adds the MMA operations and the MMA storage.
///
/// Register and shared storage are peaks rather than sums, so the maximum over
/// the children is used. Reduction and matmul layouts also account for
/// the storage of their operand iteration spaces: the tile size times the live
/// size per tile element, plus a result-typed accumulator when necessary.
///
/// The evaluator then adds the output stores and the storage of the main
/// iteration space. All counts except `blockCount` are per block.

class EvaluationProgramIterator : public ProgramIterator {
public:
  EvaluationProgramIterator(TilingEvaluator &parent, const TilingConfig &config)
      : ProgramIterator(parent.compute,
                        SmallVector<int64_t>(config.getTileShape().begin(),
                                             config.getTileShape().end())),
        parent(parent), reductionTileSize(config.getReductionTileSize()) {
    unitDimension = 1;
    for (auto [axis, extent] : llvm::enumerate(parent.getIterationShape())) {
      if (!ShapedType::isDynamic(extent) && extent <= dimensions[axis]) {
        dimensionIds[axis] = -1;
      }
    }
  }

  LogicalResult dispatch(Value value) override {
    if (auto reduce = value.getDefiningOp<ReduceUDOp>()) {
      value = reduce.getResult(0);
    }
    SmallVector<int64_t> tile = dimensions;
    llvm::append_range(tile, dimensionIds);
    auto &shapes = visited[value];
    if (llvm::is_contained(shapes, tile)) {
      evals.emplace_back();
      return success();
    }
    shapes.push_back(std::move(tile));
    return ProgramIterator::dispatch(value);
  }
  LogicalResult processTensor(TypedValue<MemRefType> buffer) override;
  LogicalResult processComposite(ValueRange values) override;
  LogicalResult processReduction(Operation *op) override;
  LogicalResult processMatmul(ContractionOp op) override;
  SmallVector<int64_t> getReductionDimensions(Operation *op) override {
    auto shape =
        calculateReductionTileShape(getReductionShape(op), reductionTileSize);
    return SmallVector<int64_t>(shape.begin(), shape.end());
  }
  void startOperand(Operation *op) override {
    if (isa<ContractionOp>(op)) {
      visited.clear();
    }
  }
  TilingEvaluation getResult() const { return evals.back(); }
  bool writes = false;

private:
  void combine(size_t begin);
  TilingEvaluator &parent;
  int32_t reductionTileSize;
  SmallVector<TilingEvaluation> evals;
  DenseMap<Value, SmallVector<SmallVector<int64_t>>> visited;
};

LogicalResult
EvaluationProgramIterator::processTensor(TypedValue<MemRefType> buffer) {
  if (!buffer) {
    evals.emplace_back();
    return success();
  }
  MemRefType type = buffer.getType();
  Type elementType = type.getElementType();
  auto [strides, offset] = type.getStridesAndOffset();

  // Get the element type size (bytes).
  int elementSizeBytes = getSizeBytes(elementType);
  int elementsPerSector = kMemorySectorSize / elementSizeBytes;

  // If the offset is not aligned to the sector boundary, an additional sector
  // access may be needed.
  bool isUnalignedAccess =
      ShapedType::isDynamic(offset) || offset % elementsPerSector != 0;

  // Calculate the number of sector accessed for the current tile.
  int64_t sectorAccesses = 1;
  int64_t innerSpan = 0, innerSize = 1;
  for (auto [tileSize, extent, stride] :
       llvm::zip_equal(dimensions, type.getShape(), strides)) {
    // A unit dimension accesses one element at any stride.
    if (extent == 1) {
      continue;
    }

    // Clamp the tile size to the dimension shape.
    int64_t maxSize = ShapedType::isDynamic(extent) ? INT64_MAX : extent;
    int64_t actualSize = std::min<int64_t>(tileSize, maxSize);

    // Assume large stride value for dynamic strides.
    if (ShapedType::isStatic(stride)) {
      if (stride < elementsPerSector) {
        // If the accesses are not aligned to the sector boundary, an additional
        // sector access may be needed.
        int64_t accessSize = actualSize * stride;
        isUnalignedAccess |= accessSize % elementsPerSector != 0 &&
                             elementsPerSector % accessSize != 0;
        // Extend the contiguous span by this dimension's extent.
        innerSpan += accessSize - stride;
        innerSize *= actualSize;
        continue;
      }
      // Each step along a large-stride dimension starts a new contiguous run.
      // Unless the stride is a multiple of the sector size, these runs start
      // mid-sector and may straddle an extra sector.
      isUnalignedAccess |= stride % elementsPerSector != 0;
    }
    sectorAccesses *= actualSize;
  }

  // Densely packed dimensions (stride below a sector size) form a single
  // contiguous run per combination of the remaining dimensions. The run covers
  // `innerSpan` elements and may straddle one extra sector when the access
  // is unaligned.
  if (innerSpan > 0) {
    sectorAccesses *=
        llvm::divideCeil(innerSpan + 1, elementsPerSector) + isUnalignedAccess;
  }

  // Stores that only partially cover a sector need a read-modify-write: the
  // sector is read before the written elements are merged into it. This is
  // the case when the run is not a whole number of sectors (including runs of
  // a single element, when there are no densely packed dimensions), when it
  // has gaps (the span is larger than the number of written elements), or when
  // it is unaligned (the first and last sectors are partially covered).
  bool isPartialWrite = isUnalignedAccess ||
                        innerSize % elementsPerSector != 0 ||
                        innerSpan + 1 != innerSize;
  if (writes && isPartialWrite) {
    sectorAccesses *= 2;
  }

  // Add the evaluation result.
  TilingEvaluation result{};
  result.memoryAccessCount = 1;
  result.memoryAccessCost = sectorAccesses;
  evals.push_back(result);
  return success();
}

LogicalResult EvaluationProgramIterator::processComposite(ValueRange values) {
  size_t begin = evals.size();
  if (failed(ProgramIterator::processComposite(values))) {
    return failure();
  }
  combine(begin);
  return success();
}

void EvaluationProgramIterator::combine(size_t size) {
  // Accumulate the results from the child evals.
  TilingEvaluation result;
  for (const auto &eval : llvm::make_range(evals.begin() + size, evals.end())) {
    result.registerStorageBytes =
        std::max(result.registerStorageBytes, eval.registerStorageBytes);
    result.sharedStorageBytes =
        std::max(result.sharedStorageBytes, eval.sharedStorageBytes);
    result.memoryAccessCount += eval.memoryAccessCount;
    result.memoryAccessCost += eval.memoryAccessCost;
    result.loopIterationCount += eval.loopIterationCount;
    for (int i = 0; i < 3; ++i) {
      result.mmaOperationCount[i] += eval.mmaOperationCount[i];
    }
  }

  // Replace the child evals with the accumulated result.
  evals.resize(size);
  evals.push_back(result);
}

LogicalResult EvaluationProgramIterator::processReduction(Operation *reduceOp) {
  ArrayRef<int> operandLiveSizes = parent.liveSizes[reduceOp];
  size_t begin = evals.size();
  auto outerVisited = std::move(visited);
  visited.clear();
  if (failed(processOperands(reduceOp))) {
    return failure();
  }
  visited = std::move(outerVisited);
  combine(begin);
  // Calculate the number of loop iterations.
  int64_t repeats = 1;
  SmallVector<int32_t> reductionTileShape = calculateReductionTileShape(
      getReductionShape(reduceOp), reductionTileSize);
  bool maskNeeded = false;
  for (auto [size, tileSize] :
       llvm::zip_equal(getReductionShape(reduceOp), reductionTileShape)) {
    repeats *= llvm::divideCeil(size, tileSize);
    maskNeeded |= size % tileSize != 0;
  }

  // Update the evaluation result.
  TilingEvaluation &result = evals.back();
  result.memoryAccessCount *= repeats;
  result.memoryAccessCost *= repeats;
  if (repeats > 1) {
    result.loopIterationCount =
        repeats * std::max(result.loopIterationCount, int64_t{1});
  }
  for (int i = 0; i < 3; ++i) {
    result.mmaOperationCount[i] *= repeats;
  }

  int64_t tileSize =
      llvm::product_of(reductionTileShape) * llvm::product_of(dimensions);

  // Add the codegen overhead to the live size.
  int liveSize = operandLiveSizes[0];
  if (repeats > 1) {
    int accumulatorSize =
        llvm::sum_of(llvm::map_range(reduceOp->getResultTypes(), getSizeBytes));
    liveSize += accumulatorSize + kRegisterSize; // Loop overhead.
  }
  if (maskNeeded) {
    liveSize += kLoadMaskingOverhead;
  }

  // Set the total storage needed by the operand iteration space.
  result.registerStorageBytes =
      std::max(result.registerStorageBytes, tileSize * liveSize);

  return success();
}

LogicalResult EvaluationProgramIterator::processMatmul(ContractionOp matmulOp) {
  SmallVector<int> operandLiveSizes = parent.liveSizes[matmulOp];
  auto outerVisited = std::move(visited);
  visited.clear();
  if (failed(processOperands(matmulOp))) {
    return failure();
  }
  visited = std::move(outerVisited);
  // Calculate the number of loop iterations.
  int64_t repeats = 1;
  bool maskNeeded = false;
  SmallVector<int32_t> reductionTileShape = calculateReductionTileShape(
      getReductionShape(matmulOp), reductionTileSize);
  for (auto [size, tileSize] :
       llvm::zip_equal(getReductionShape(matmulOp), reductionTileShape)) {
    repeats *= llvm::divideCeil(size, tileSize);
    maskNeeded |= size % tileSize != 0;
  }

  // If the mask is needed, add the overhead to the live sizes.
  if (maskNeeded) {
    operandLiveSizes[0] += kLoadMaskingOverhead;
    operandLiveSizes[1] += kLoadMaskingOverhead;
  }

  // Calculate tile B/M/N/K sizes.
  MmaTileSize tile = {1, 1, 1, llvm::product_of(reductionTileShape)};
  for (auto [idx, size] : llvm::enumerate(dimensions)) {
    if (idx < matmulOp.getNumBatchDims()) {
      tile.b *= size;
    } else if (idx <
               matmulOp.getNumBatchDims() + matmulOp.getNumLhsProductDims()) {
      tile.m *= size;
    } else {
      tile.n *= size;
    }
  }

  // Evaluate the matmul operation.
  TilingEvaluation result;
  if (auto eval = evaluateV5(matmulOp, parent.archInfo, tile, operandLiveSizes);
      eval.has_value()) {
    result = *eval;
  } else if (auto eval =
                 evaluateV3(matmulOp, parent.archInfo, tile, operandLiveSizes);
             eval.has_value()) {
    result = *eval;
  } else if (auto eval =
                 evaluateV2(matmulOp, parent.archInfo, tile, operandLiveSizes);
             eval.has_value()) {
    result = *eval;
  } else {
    int64_t lhsStorageSize = tile.b * tile.m * tile.k * operandLiveSizes[0];
    int64_t rhsStorageSize = tile.b * tile.n * tile.k * operandLiveSizes[1];
    int64_t registerStorage = getMatmulRegisterStorage(matmulOp, tile);
    result.registerStorageBytes =
        std::max(std::max(lhsStorageSize, rhsStorageSize), registerStorage);
  }

  // Accumulate the results from the child evals.
  for (const auto &eval : llvm::make_range(evals.end() - 2, evals.end())) {
    result.registerStorageBytes =
        std::max(result.registerStorageBytes, eval.registerStorageBytes);
    result.sharedStorageBytes =
        std::max(result.sharedStorageBytes, eval.sharedStorageBytes);
    result.memoryAccessCount += repeats * eval.memoryAccessCount;
    result.memoryAccessCost += repeats * eval.memoryAccessCost;
    result.loopIterationCount += eval.loopIterationCount;
    for (int i = 0; i < 3; ++i) {
      result.mmaOperationCount[i] += repeats * eval.mmaOperationCount[i];
    }
  }
  if (repeats > 1) {
    result.loopIterationCount =
        repeats * std::max(result.loopIterationCount, int64_t{1});
  }

  // Replace the child evals with the accumulated result.
  evals.resize(evals.size() - 2);
  evals.push_back(result);
  return success();
}

/// ----- Tiling configuration -------------------------------------------------
///
/// All tile sizes must be positive powers of two. The tile shape must not be
/// empty, and both the tile size (product of the tile shape) and the reduction
/// tile size are limited to 2^20 elements, which also keeps the storage
/// calculations from overflowing. The tile rank is checked against the
/// iteration space by the evaluator.

FailureOr<TilingConfig> TilingConfig::get(SmallVector<int32_t> tileShape,
                                          int32_t reductionTileSize) {
  constexpr int64_t maxTileSize = 1 << 20;
  int64_t acc = 1;
  auto isValid = [&](int64_t size) {
    return size > 0 && llvm::isPowerOf2_64(size) &&
           !llvm::MulOverflow(acc, size, acc) && acc <= maxTileSize;
  };
  if (tileShape.empty() || !llvm::all_of(tileShape, isValid) ||
      reductionTileSize <= 0 || !llvm::isPowerOf2_64(reductionTileSize) ||
      reductionTileSize > maxTileSize) {
    return failure();
  }
  return TilingConfig(std::move(tileShape), reductionTileSize);
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                              const TilingConfig &config) {
  os << "[";
  llvm::interleave(config.tileShape, os, ",");
  os << "]";
  if (config.reductionTileSize != 1) {
    os << " r" << config.reductionTileSize;
  }
  return os;
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                              const TilingEvaluation &eval) {
  os << "blocks:" << eval.blockCount;
  if (eval.registerStorageBytes > 0) {
    os << " storage:" << eval.registerStorageBytes;
  }
  if (eval.sharedStorageBytes > 0) {
    os << " shared:" << eval.sharedStorageBytes;
  }
  if (eval.memoryAccessCount > 0) {
    os << " memAccess:" << eval.memoryAccessCount;
  }
  if (eval.memoryAccessCost > 0) {
    os << " memCost:" << eval.memoryAccessCost;
  }
  if (eval.loopIterationCount > 0) {
    os << " loops:" << eval.loopIterationCount;
  }
  if (eval.mmaOperationCount[0] > 0) {
    os << " mmaV2:" << eval.mmaOperationCount[0];
  }
  if (eval.mmaOperationCount[1] > 0) {
    os << " mmaV3:" << eval.mmaOperationCount[1];
  }
  if (eval.mmaOperationCount[2] > 0) {
    os << " mmaV5:" << eval.mmaOperationCount[2];
  }
  return os;
}

bool TilingEvaluation::operator<(const TilingEvaluation &other) const {
  // Total number of memory sectors accessed is the main discriminator.
  int64_t score = blockCount * memoryAccessCost;
  int64_t otherScore = other.blockCount * other.memoryAccessCost;
  if (score != otherScore) {
    return score < otherScore;
  }
  // Prefer kernels with less loop iterations.
  if (loopIterationCount != other.loopIterationCount) {
    return loopIterationCount < other.loopIterationCount;
  }
  // Prefer kernels with fewer blocks.
  if (blockCount != other.blockCount) {
    return blockCount < other.blockCount;
  }
  // If MMA operations are present, prefer the higher MMA version.
  for (int i = 2; i >= 0; --i) {
    bool hasMma = mmaOperationCount[i] > 0;
    bool otherHasMma = other.mmaOperationCount[i] > 0;
    if (hasMma != otherHasMma) {
      return hasMma;
    }
  }
  // Storage estimation is inaccurate, use it as a tie-breaker only.
  if (sharedStorageBytes != other.sharedStorageBytes) {
    return sharedStorageBytes < other.sharedStorageBytes;
  }
  if (registerStorageBytes != other.registerStorageBytes) {
    return registerStorageBytes < other.registerStorageBytes;
  }
  // Memory access count is dependent on the loop iterations count.
  return memoryAccessCount < other.memoryAccessCount;
}

/// ----- Tiling evaluator -----------------------------------------------------
///
/// The evaluator is split into a per-computation setup and a per-configuration
/// evaluation, so that many tiling configurations of the same computation can
/// be compared cheaply.
///
/// `create` resolves the result buffer views and the live sizes per tile
/// element. `evaluate` estimates loads, stores, nested computation, and block
/// counts for one configuration, using 128 elements for dynamic dimensions.

FailureOr<TilingEvaluator> TilingEvaluator::create(ComputeOp compute,
                                                   const ArchInfo &archInfo) {
  // Streaming scan_slice results are stored inside the scan loop.
  SmallVector<Value> resultBuffers;
  Operation *terminator = compute.getBody().front().getTerminator();
  for (auto [result, yielded] :
       llvm::zip_equal(compute->getResults(), terminator->getOperands())) {
    if (isStreamingScanSliceResult(yielded)) {
      continue;
    }
    bufferization::MaterializeInDestinationOp destination =
        getResultDestination(cast<OpResult>(result));
    if (!destination) {
      return compute.emitOpError()
             << "expects result #" << cast<OpResult>(result).getResultNumber()
             << " to materialize into a buffer view";
    }
    resultBuffers.push_back(destination.getDest());
  }
  for (Value input : compute.getInputs()) {
    if (isa<RankedTensorType>(input.getType()) && !getInputBuffer(input)) {
      return compute.emitOpError(
          "expects tensor inputs to load boundary buffer views");
    }
  }
  SmallVector<int64_t> iterationShape = compute.getIterationShape();

  // Get the dimensions that every tile must cover (multi-output computations).
  MLIR_ASSIGN_OR_RETURN(auto fixedTileSizes, compute.getFixedTileSizes());

  Block *body = &compute.getBody().front();
  ValueRange resultValues = body->getTerminator()->getOperands();
  LivenessRangeMap livenessRanges = getLivenessRangeMap(body);
  DenseMap<Operation *, SmallVector<int>> liveSizes;
  liveSizes[body->getTerminator()] = {calculateMaxLiveSize(
      body, livenessRanges, getIterationSpaceValues(body, resultValues))};
  for (Operation &op : body->without_terminator()) {
    if (isa<ContractionOp>(&op)) {
      for (Value operand : op.getOperands()) {
        liveSizes[&op].push_back(calculateMaxLiveSize(
            body, livenessRanges, getIterationSpaceValues(body, operand)));
      }
    } else if (isa<ReduceOp, ReduceUDOp>(&op)) {
      liveSizes[&op] = {calculateMaxLiveSize(
          body, livenessRanges,
          getIterationSpaceValues(body, op.getOperands()))};
    }
  }
  return TilingEvaluator(compute, archInfo, std::move(iterationShape),
                         std::move(fixedTileSizes), std::move(resultBuffers),
                         std::move(liveSizes));
}

FailureOr<TilingEvaluation>
TilingEvaluator::evaluate(const TilingConfig &config) {
  // Verify the tiling configuration.
  if (config.getTileShape().size() != iterationShape.size()) {
    LLVM_DEBUG(llvm::dbgs()
               << "Invalid tiling configuration: " << config << "\n");
    return failure();
  }

  EvaluationProgramIterator iterator(*this, config);
  Block *body = &compute.getBody().front();
  if (failed(iterator.processComposite(body->getTerminator()->getOperands()))) {
    return failure();
  }
  TilingEvaluation result = iterator.getResult();
  iterator.writes = true;
  for (Value buffer : resultBuffers) {
    if (failed(iterator.processTensor(cast<TypedValue<MemRefType>>(buffer)))) {
      return failure();
    }
    TilingEvaluation output = iterator.getResult();
    result.memoryAccessCount += output.memoryAccessCount;
    result.memoryAccessCost += output.memoryAccessCost;
  }

  // Calculate the total storage needed by the main iteration space.
  int64_t mainLiveSize = liveSizes[body->getTerminator()][0];
  int64_t storageBytes =
      llvm::product_of(config.getTileShape(), int64_t{1}) * mainLiveSize;
  result.registerStorageBytes =
      std::max(result.registerStorageBytes, storageBytes);

  // Calculate the number of execution blocks.
  for (auto [size, tileSize] :
       llvm::zip_equal(iterationShape, config.getTileShape())) {
    if (size == ShapedType::kDynamic) {
      size = kDynamicSizeValue;
    }
    result.blockCount *= llvm::divideCeil(size, tileSize);
  }

  return result;
}

SmallVector<int64_t> getReductionShape(Operation *op) {
  auto domain = cast<IterationDomainOpInterface>(op);
  SmallVector<AffineMap> maps = domain.getOperandIndexingMaps();
  SmallVector<int64_t> shape;
  for (auto [loop, kind] : llvm::enumerate(domain.getLoopIteratorTypes())) {
    if (kind != utils::IteratorType::reduction) {
      continue;
    }
    for (auto [operand, map] : llvm::zip(domain.getDataOperands(), maps)) {
      auto pos =
          map.getResultPosition(getAffineDimExpr(loop, op->getContext()));
      if (pos) {
        int64_t dimSize =
            cast<RankedTensorType>(operand->get().getType()).getDimSize(*pos);
        shape.push_back(ShapedType::isDynamic(dimSize) ? kDynamicSizeValue
                                                       : dimSize);
        break;
      }
    }
  }
  return shape;
}

LogicalResult ProgramIterator::dispatch(Value value) {
  if (TypedValue<MemRefType> buffer = getInputBuffer(value)) {
    return processTensor(buffer);
  }
  Operation *op = value.getDefiningOp();
  if (!op || isa<ConstantOp, SplatOp, IotaOp, FromIndexOp>(op)) {
    return processTensor({});
  }
  if (auto contraction = dyn_cast<ContractionOp>(op)) {
    return processMatmul(contraction);
  }
  if (isa<ReduceOp, ReduceUDOp>(op)) {
    return processReduction(op);
  }
  if (isa<TransposeOp, BroadcastOp, ReshapeOp, tensor::CollapseShapeOp,
          tensor::ExpandShapeOp, SliceOp>(op)) {
    return processOperands(op);
  }
  if (op->hasTrait<OpTrait::Elementwise>()) {
    return processComposite(op->getOperands());
  }
  return op->emitError("unsupported operation in normalized tiling evaluation");
}

LogicalResult ProgramIterator::processComposite(ValueRange values) {
  for (Value value : values) {
    if (isa<RankedTensorType>(value.getType()) && failed(dispatch(value))) {
      return failure();
    }
  }
  return success();
}

LogicalResult ProgramIterator::processReduction(Operation *op) {
  return processOperands(op);
}

LogicalResult ProgramIterator::processMatmul(ContractionOp op) {
  return processOperands(op);
}

SmallVector<int64_t> ProgramIterator::getReductionDimensions(Operation *op) {
  return SmallVector<int64_t>(getReductionShape(op).size(), unitDimension);
}

LogicalResult ProgramIterator::processOperands(Operation *op) {
  auto tileable = dyn_cast<TileableOpInterface>(op);
  FailureOr<SmallVector<AffineMap>> maps =
      tileable ? tileable.getTileOperandMaps()
               : FailureOr<SmallVector<AffineMap>>(failure());
  if (failed(maps)) {
    return op->emitError("operation does not read tiles of its operands");
  }
  SmallVector<int64_t> outer = dimensions;
  SmallVector<int64_t> domain = outer;
  SmallVector<int64_t> outerIds = dimensionIds;
  SmallVector<int64_t> domainIds = outerIds;
  if (isa<ReduceOp, ReduceUDOp, MatmulOp, ContractionOp>(op)) {
    SmallVector<int64_t> reduced = getReductionDimensions(op);
    llvm::append_range(domain, reduced);
    int64_t next = 0;
    for (int64_t id : domainIds) {
      next = std::max(next, id + 1);
    }
    for (auto [tile, extent] :
         llvm::zip_equal(reduced, getReductionShape(op))) {
      domainIds.push_back(tile >= extent ? -1 : next++);
    }
  }
  auto tensorOperands =
      llvm::make_filter_range(op->getOperands(), [](Value value) {
        return isa<RankedTensorType>(value.getType());
      });
  for (auto [operand, map] : llvm::zip_equal(tensorOperands, *maps)) {
    dimensions.clear();
    dimensionIds.clear();
    for (AffineExpr expr : map.getResults()) {
      auto dim = dyn_cast<AffineDimExpr>(expr);
      dimensions.push_back(dim ? domain[dim.getPosition()] : unitDimension);
      dimensionIds.push_back(dim ? domainIds[dim.getPosition()] : -1);
    }
    startOperand(op);
    if (failed(dispatch(operand))) {
      return failure();
    }
  }
  dimensions = std::move(outer);
  dimensionIds = std::move(outerIds);
  return success();
}

} // namespace tiling_analysis
} // namespace mlir::nv_tensor_ir
