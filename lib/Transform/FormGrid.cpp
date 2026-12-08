// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Analysis/ComputeBoundary.h"
#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Transform/Passes.h"
#include "tensor_ir/Utils/Utils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/ScopedHashTable.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/SaveAndRestore.h"

#include "TileMaterialization.h"
#include <limits>
#include <numeric>
#include <string>

using namespace mlir;
using namespace mlir::nv_tensor_ir;

namespace mlir::nv_tensor_ir {
#define GEN_PASS_DEF_FORMGRIDPASS
#include "tensor_ir/Transform/Passes.h.inc"
} // namespace mlir::nv_tensor_ir

namespace {
/// A strided view of a boundary memref argument.
struct BufferAccess {
  /// Memref function argument the view derives from.
  Value buffer;
  /// Whether the view is the argument itself.
  bool isArgument = false;
  /// Element offset of the view origin within the zero-offset argument.
  OpFoldResult offset;
  /// Mixed static and dynamic view sizes and strides.
  SmallVector<OpFoldResult> sizes;
  SmallVector<OpFoldResult> strides;
  /// Known byte alignment of the view origin.
  IntegerAttr alignment;
  /// Whether the backend may use TMA for accesses to the buffer.
  bool allowTma = true;
  /// Element type of the buffer.
  Type elementType;
};
} // namespace

/// Describes buffer view `view`: a boundary memref argument, or a reinterpret
/// cast of one. Dynamic argument metadata is queried with `memref.dim` and
/// `memref.extract_strided_metadata`.
static FailureOr<BufferAccess> getBufferAccess(OpBuilder &builder,
                                               func::FuncOp function,
                                               Value view, Location loc) {
  BlockArgument argument = getBufferBase(view);
  if (!argument || argument.getOwner() != &function.getBody().front()) {
    return emitError(loc)
           << "buffer view must be a memref function argument or a "
              "reinterpret cast of one";
  }
  auto type = cast<MemRefType>(argument.getType());
  auto [strides, offset] = type.getStridesAndOffset();
  if (offset != 0) {
    return emitError(loc) << "bufferized TensorIR boundary must have a "
                             "statically zero offset, but got "
                          << type;
  }
  if (type.getMemorySpace()) {
    return emitError(loc) << "bufferized TensorIR boundary must be in the "
                             "default memory space, but got "
                          << type;
  }
  BufferAccess access;
  access.buffer = argument;
  access.elementType = type.getElementType();
  auto layout = function.getArgAttrOfType<MemLayoutAttr>(
      argument.getArgNumber(), TensorIRDialect::getMemLayoutAttrName());
  int64_t elementBytes =
      std::max(1u, type.getElementType().getIntOrFloatBitWidth() / 8);
  access.alignment = builder.getI64IntegerAttr(
      layout ? layout.getAlignment().value_or(elementBytes) : elementBytes);
  auto allowTma = function.getArgAttrOfType<BoolAttr>(
      argument.getArgNumber(), TensorIRDialect::getAllowTMAAttrName());
  access.allowTma = !allowTma || allowTma.getValue();
  if (auto cast = view.getDefiningOp<memref::ReinterpretCastOp>()) {
    access.offset = cast.getMixedOffsets().front();
    access.sizes = cast.getMixedSizes();
    access.strides = cast.getMixedStrides();
  } else {
    access.isArgument = true;
    access.offset = builder.getIndexAttr(0);
    access.sizes = memref::getMixedSizes(builder, loc, argument);
    if (llvm::any_of(strides, ShapedType::isDynamic)) {
      access.strides =
          memref::ExtractStridedMetadataOp::create(builder, loc, argument)
              .getConstifiedMixedStrides();
    } else {
      access.strides = getAsIndexOpFoldResult(builder.getContext(), strides);
    }
  }
  return access;
}

/// Return TensorIR's physical storage width. Boolean tensors remain
/// byte-addressable, while four-bit element types retain their packed width.
static uint64_t getStorageBitWidth(Type elementType) {
  uint64_t bitWidth = elementType.getIntOrFloatBitWidth();
  return bitWidth == 1 ? 8 : bitWidth;
}

/// Derive the guaranteed byte alignment after a logical element offset without
/// multiplying the offset by the element bit width. A sub-byte origin that is
/// not byte-addressable conservatively has alignment one.
static int64_t getByteAlignmentAfterElementOffset(int64_t baseAlignment,
                                                  int64_t elementOffset,
                                                  uint64_t elementBitWidth) {
  constexpr uint64_t kBitsPerByte = 8;
  if (baseAlignment <= 1 || elementBitWidth == 0) {
    return 1;
  }

  uint64_t offsetMagnitude =
      elementOffset < 0 ? static_cast<uint64_t>(-(elementOffset + 1)) + 1
                        : static_cast<uint64_t>(elementOffset);
  uint64_t bitGroup = std::gcd(elementBitWidth, kBitsPerByte);
  uint64_t elementsPerByteGroup = kBitsPerByte / bitGroup;
  if (offsetMagnitude % elementsPerByteGroup != 0) {
    return 1;
  }

  // Each complete group advances bytesPerGroup bytes. Factor its gcd with the
  // base alignment first so offsetGroups * bytesPerGroup never overflows.
  uint64_t offsetGroups = offsetMagnitude / elementsPerByteGroup;
  uint64_t bytesPerGroup = elementBitWidth / bitGroup;
  uint64_t alignment = static_cast<uint64_t>(baseAlignment);
  uint64_t byteFactor = std::gcd(alignment, bytesPerGroup);
  uint64_t groupFactor = std::gcd(alignment / byteFactor, offsetGroups);
  return static_cast<int64_t>(byteFactor * groupFactor);
}

/// Describes the buffer view `view`, aligning its origin to the view offset.
static FailureOr<BufferAccess> getViewAccess(OpBuilder &builder,
                                             func::FuncOp function, Value view,
                                             Location loc) {
  MLIR_ASSIGN_OR_RETURN(BufferAccess access,
                        getBufferAccess(builder, function, view, loc));
  // A dynamic offset is some multiple of one element, so it keeps the
  // alignment guaranteed after a single element.
  std::optional<int64_t> offset = getConstantIntValue(access.offset);
  access.alignment =
      builder.getI64IntegerAttr(getByteAlignmentAfterElementOffset(
          access.alignment.getInt(), offset.value_or(1),
          getStorageBitWidth(access.elementType)));
  return access;
}

/// Reuse the boundary memref when the view is the argument itself. Otherwise
/// describe the complete view with a reinterpret cast; offset is relative to
/// the aligned base, as required by memref.reinterpret_cast.
static Value createAccessView(OpBuilder &builder, Location loc,
                              const BufferAccess &access) {
  if (access.isArgument) {
    return access.buffer;
  }
  OpFoldResult offset = access.offset;
  if (auto staticOffset = getConstantIntValue(offset)) {
    offset = builder.getIndexAttr(*staticOffset);
  }
  return memref::ReinterpretCastOp::create(builder, loc, access.buffer, offset,
                                           access.sizes, access.strides);
}

/// Returns true if TMA cannot encode a `tile` access of `access` (see
/// `hasUnalignedTmaStride`).
static bool hasUnalignedTmaStride(const BufferAccess &access,
                                  ArrayRef<int64_t> tile) {
  auto toStatic = [](OpFoldResult value) {
    return getConstantIntValue(value).value_or(ShapedType::kDynamic);
  };
  int64_t elementBits = access.elementType.getIntOrFloatBitWidth();
  return nv_tensor_ir::hasUnalignedTmaStride(
      llvm::map_to_vector(access.sizes, toStatic),
      llvm::map_to_vector(access.strides, toStatic), tile, elementBits);
}

/// Return the dimensions of a tiled access that are not degenerate. A
/// degenerate dimension has view extent one, tile extent one and tile
/// coordinate zero, so it addresses a single element without a bounds check.
/// An access of nonzero rank keeps its last dimension when every dimension is
/// degenerate, so that it does not become a rank-zero access.
static SmallVector<int64_t>
getNondegenerateDims(ArrayRef<OpFoldResult> sizes, ArrayRef<int64_t> tileShape,
                     ArrayRef<OpFoldResult> coordinates) {
  SmallVector<int64_t> dims;
  for (auto [dim, size, tile, coordinate] :
       llvm::enumerate(sizes, tileShape, coordinates)) {
    if (getConstantIntValue(size) != 1 || tile != 1 ||
        getConstantIntValue(coordinate) != 0) {
      dims.push_back(dim);
    }
  }
  if (dims.empty() && !tileShape.empty()) {
    dims.push_back(tileShape.size() - 1);
  }
  return dims;
}

/// The access of `access` along its dimensions `dims`.
static BufferAccess getAccessOfDims(const BufferAccess &access,
                                    ArrayRef<int64_t> dims) {
  BufferAccess result = access;
  result.isArgument = access.isArgument && dims.size() == access.sizes.size();
  result.sizes =
      llvm::map_to_vector(dims, [&](int64_t dim) { return access.sizes[dim]; });
  result.strides = llvm::map_to_vector(
      dims, [&](int64_t dim) { return access.strides[dim]; });
  return result;
}

/// Load a tile of `access`. Degenerate dimensions are dropped from the view
/// and restored by reshaping the loaded tile.
static Value createTiledLoad(OpBuilder &builder, Location loc,
                             const BufferAccess &access,
                             ArrayRef<OpFoldResult> coordinates,
                             ArrayRef<int64_t> tileShape,
                             TilePaddingAttr padding = {}) {
  SmallVector<int64_t> dims =
      getNondegenerateDims(access.sizes, tileShape, coordinates);
  BufferAccess view = getAccessOfDims(access, dims);
  SmallVector<int64_t> accessShape =
      llvm::map_to_vector(dims, [&](int64_t dim) { return tileShape[dim]; });
  Value memory = createAccessView(builder, loc, view);
  auto accessType = RankedTensorType::get(accessShape, access.elementType);
  bool allowTma = access.allowTma && !hasUnalignedTmaStride(view, accessShape);
  Value tile = LoadOp::create(
      builder, loc, accessType, memory,
      llvm::map_to_vector(dims, [&](int64_t dim) { return coordinates[dim]; }),
      access.alignment, padding, allowTma);
  if (accessShape.size() != tileShape.size()) {
    tile = ReshapeOp::create(
        builder, loc, RankedTensorType::get(tileShape, access.elementType),
        tile);
  }
  return tile;
}

/// Store `tile` into `access`. Degenerate dimensions are removed from the tile
/// by a reshape and dropped from the view.
static void createTiledStore(OpBuilder &builder, Location loc, Value tile,
                             const BufferAccess &access,
                             ArrayRef<OpFoldResult> coordinates) {
  ArrayRef<int64_t> tileShape =
      cast<RankedTensorType>(tile.getType()).getShape();
  SmallVector<int64_t> dims =
      getNondegenerateDims(access.sizes, tileShape, coordinates);
  BufferAccess view = getAccessOfDims(access, dims);
  SmallVector<int64_t> accessShape =
      llvm::map_to_vector(dims, [&](int64_t dim) { return tileShape[dim]; });
  if (accessShape.size() != tileShape.size()) {
    tile = ReshapeOp::create(
        builder, loc, RankedTensorType::get(accessShape, access.elementType),
        tile);
  }
  Value memory = createAccessView(builder, loc, view);
  bool allowTma = access.allowTma && !hasUnalignedTmaStride(view, accessShape);
  StoreOp::create(
      builder, loc, tile, memory,
      llvm::map_to_vector(dims, [&](int64_t dim) { return coordinates[dim]; }),
      access.alignment, allowTma);
}

/// Delinearize a 1D linear block index into multi-dimensional tile coordinates.
///
/// Decodes back to front (the last dimension is fastest-varying):
///   coord[N-1] = linear % tileCounts[N-1]; linear /= tileCounts[N-1];
///   coord[N-2] = linear % tileCounts[N-2]; linear /= tileCounts[N-2];
///   ...
///   coord[0] = linear;
///
/// Dimensions with a tile count of 1 are optimized to constant 0 without
/// emitting modulo or division operations. The first dimension with another
/// tile count takes the remaining linear index.
static SmallVector<Value>
delinearize(OpBuilder &builder, Location loc, Value linear,
            ArrayRef<OpFoldResult> dimensionTileCounts) {
  auto isSingleTile = [](OpFoldResult count) {
    return getConstantIntValue(count) == 1;
  };
  size_t firstTiled = dimensionTileCounts.size();
  for (size_t dimension = 0; dimension < dimensionTileCounts.size();
       ++dimension) {
    if (!isSingleTile(dimensionTileCounts[dimension])) {
      firstTiled = dimension;
      break;
    }
  }
  SmallVector<Value> result(dimensionTileCounts.size());
  Value zero;
  for (size_t dimension = dimensionTileCounts.size(); dimension > 0;
       --dimension) {
    size_t index = dimension - 1;
    if (index == firstTiled) {
      result[index] = linear;
      continue;
    }
    if (isSingleTile(dimensionTileCounts[index])) {
      if (!zero) {
        zero = arith::ConstantIndexOp::create(builder, loc, 0);
      }
      result[index] = zero;
      continue;
    }
    Value count = getValueOrCreateConstantIndexOp(builder, loc,
                                                  dimensionTileCounts[index]);
    result[index] = arith::RemUIOp::create(builder, loc, linear, count);
    linear = arith::DivUIOp::create(builder, loc, linear, count);
  }
  return result;
}

namespace {
/// Values are cached within the control-flow scope that materialized them.
class TileMaterializer {
public:
  TileMaterializer(ComputeOp compute, func::FuncOp function,
                   const DenseMap<Value, BufferAccess> &inputs,
                   const DenseMap<Value, BufferAccess> &outputs,
                   int64_t reductionTileSize, IRRewriter &builder)
      : compute(compute), function(function), inputAccesses(inputs),
        outputAccesses(outputs), reductionTileSize(reductionTileSize),
        builder(builder) {}

  FailureOr<Value> materialize(Value value, ArrayRef<Value> coordinates,
                               ArrayRef<int64_t> shape,
                               TilePaddingAttr padding = {}) {
    if (!isa<RankedTensorType>(value.getType())) {
      return materializeScalar(value);
    }
    // A tile without a padding requirement can be a padded tile, and an
    // unpadded load can take a padding, since only the out-of-bounds elements
    // change. A tile with another padding is distinct.
    for (Entry &entry : cache) {
      if (entry.value != value || entry.shape != shape ||
          !llvm::equal(entry.coordinates, coordinates,
                       isEqualConstantIntOrValue)) {
        continue;
      }
      if (entry.padding == padding || !padding) {
        return entry.tile;
      }
      if (!entry.padding && getInputAccess(value)) {
        Operation *load = entry.tile.getDefiningOp();
        if (auto reshape = dyn_cast_or_null<ReshapeOp>(load)) {
          load = reshape.getInput().getDefiningOp();
        }
        cast<LoadOp>(load).setPaddingAttr(padding);
        entry.padding = padding;
        return entry.tile;
      }
    }
    return materializeImpl(value, coordinates, shape, padding);
  }

private:
  struct Entry {
    Value value;
    SmallVector<Value> coordinates;
    SmallVector<int64_t> shape;
    TilePaddingAttr padding;
    Value tile;
  };
  struct CacheScope {
    explicit CacheScope(TileMaterializer &owner)
        : owner(owner), checkpoint(owner.cache.size()), scalars(owner.scalars) {
    }
    ~CacheScope() { owner.cache.resize(checkpoint); }
    TileMaterializer &owner;
    size_t checkpoint;
    llvm::ScopedHashTableScope<Value, Value> scalars;
  };

  /// The buffer access loading `value`, a tensor body argument of the
  /// computation, or null.
  const BufferAccess *getInputAccess(Value value) {
    auto argument = dyn_cast<BlockArgument>(value);
    if (!argument || argument.getOwner() != &compute.getBody().front()) {
      return nullptr;
    }
    auto access =
        inputAccesses.find(compute.getInputs()[argument.getArgNumber()]);
    return access == inputAccesses.end() ? nullptr : &access->second;
  }

  /// Dimension `axis` of `value`, a tensor of the computation body, as a
  /// static extent or an index value available at the insertion point.
  FailureOr<OpFoldResult> materializeExtent(Value value, int64_t axis) {
    auto type = cast<RankedTensorType>(value.getType());
    if (!type.isDynamicDim(axis)) {
      return OpFoldResult(builder.getIndexAttr(type.getDimSize(axis)));
    }
    if (const BufferAccess *access = getInputAccess(value)) {
      return access->sizes[axis];
    }
    Operation *op = value.getDefiningOp();
    if (!op) {
      return emitError(value.getLoc(), "dynamic extent has no source");
    }
    if (auto dynamic = dyn_cast<DynamicDimsOpInterface>(op);
        dynamic && !dynamic.getDynamicDims().empty()) {
      MLIR_ASSIGN_OR_RETURN(
          Value extent, materializeScalar(cast<Value>(dynamic.getDimensionSize(
                            cast<OpResult>(value).getResultNumber(), axis))));
      return OpFoldResult(extent);
    }
    // A result dimension of a tileable operation has the extent of an operand
    // dimension that it maps to.
    if (auto tileable = dyn_cast<TileableOpInterface>(op)) {
      FailureOr<SmallVector<AffineMap>> maps = tileable.getTileOperandMaps();
      if (failed(maps)) {
        return op->emitOpError("does not read tiles of its operands");
      }
      AffineExpr dim = getAffineDimExpr(axis, op->getContext());
      for (auto [operand, map] : llvm::zip(getTensorOperands(op), *maps)) {
        if (std::optional<unsigned> position = map.getResultPosition(dim)) {
          return materializeExtent(operand, *position);
        }
      }
    }
    return op->emitError() << "cannot materialize dynamic dimension " << axis;
  }

  FailureOr<Value> materializeImpl(Value value, ArrayRef<Value> coordinates,
                                   ArrayRef<int64_t> shape,
                                   TilePaddingAttr padding) {
    auto cacheSingle = [&](Value tile) {
      cache.push_back({value, SmallVector<Value>(coordinates),
                       SmallVector<int64_t>(shape), padding, tile});
      return tile;
    };
    Location loc = value.getLoc();
    if (const BufferAccess *access = getInputAccess(value)) {
      Value tile =
          createTiledLoad(builder, loc, *access, getAsOpFoldResult(coordinates),
                          shape, padding);
      return cacheSingle(tile);
    }
    // The tile of the carry that the grid tile carries is cached while the
    // scan_slice body is tiled; the body reads no other carry tile.
    if (auto argument = dyn_cast<BlockArgument>(value);
        argument && argument.getOwner() == scanBody) {
      if (argument.getArgNumber() == 0) {
        return scanBody->getParentOp()->emitOpError(
            "body reads the carry outside the tile that the grid tile "
            "carries");
      }
      MLIR_ASSIGN_OR_RETURN(BufferAccess access,
                            getScanInput(argument.getArgNumber() - 1));
      Value tile = createTiledLoad(
          builder, loc, access, getAsOpFoldResult(coordinates), shape, padding);
      return cacheSingle(tile);
    }
    Operation *op = value.getDefiningOp();
    if (!op) {
      return emitError(loc,
                       "normalized computation captures an unknown tensor");
    }
    if (auto scan = dyn_cast<ScanSliceOp>(op)) {
      MLIR_ASSIGN_OR_RETURN(Value tile,
                            materializeScanSlice(scan, coordinates, shape));
      return cacheSingle(tile);
    }
    if (auto domain = dyn_cast<IterationDomainOpInterface>(op);
        domain && domain.hasReductionLoops()) {
      FailureOr<SmallVector<Value>> results;
      {
        CacheScope scope(*this);
        results = materializeReductionTiles(
            op, shape, coordinates, reductionTileSize, builder,
            [&](Value operand, ArrayRef<Value> indices, ArrayRef<int64_t> sizes,
                TilePaddingAttr loadPadding) {
              return materialize(operand, indices, sizes, loadPadding);
            },
            [&](Value operand, int64_t axis) {
              return materializeExtent(operand, axis);
            });
      }
      if (failed(results)) {
        return failure();
      }
      for (auto [original, tile] :
           llvm::zip_equal(op->getResults(), *results)) {
        cache.push_back({original, SmallVector<Value>(coordinates),
                         SmallVector<int64_t>(shape), padding, tile});
      }
      return (*results)[cast<OpResult>(value).getResultNumber()];
    }
    auto tileable = dyn_cast<TileableOpInterface>(op);
    if (!tileable) {
      return op->emitOpError("cannot be tiled");
    }
    FailureOr<SmallVector<AffineMap>> maps = tileable.getTileOperandMaps();
    if (failed(maps)) {
      return op->emitOpError("does not read tiles of its operands");
    }
    // Operand tiles, scalar operands, and null for dynamic result extents,
    // which tiles do not use.
    auto dynamic = dyn_cast<DynamicDimsOpInterface>(op);
    SmallVector<Value> operands(op->getNumOperands());
    Value zero;
    const AffineMap *map = maps->begin();
    for (OpOperand &operand : op->getOpOperands()) {
      if (dynamic && dynamic.isDynamicDimOperand(operand)) {
        continue;
      }
      FailureOr<Value> materialized = failure();
      if (isa<RankedTensorType>(operand.get().getType())) {
        TileBox box =
            getOperandTile(operand.get(), *map++, coordinates, shape, [&] {
              if (!zero) {
                zero = arith::ConstantIndexOp::create(builder, loc, 0);
              }
              return zero;
            });
        materialized =
            materialize(operand.get(), box.coordinates, box.shape, padding);
      } else {
        materialized = materializeScalar(operand.get());
      }
      if (failed(materialized)) {
        return failure();
      }
      operands[operand.getOperandNumber()] = *materialized;
    }
    FailureOr<SmallVector<Value>> tiles =
        tileable.generateTile(builder, operands, shape, coordinates);
    if (failed(tiles)) {
      return failure();
    }
    for (auto [original, tile] : llvm::zip_equal(op->getResults(), *tiles)) {
      cache.push_back({original, SmallVector<Value>(coordinates),
                       SmallVector<int64_t>(shape), padding, tile});
    }
    return (*tiles)[cast<OpResult>(value).getResultNumber()];
  }

  FailureOr<Value> materializeScalar(Value value) {
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      // Computation inputs resolve to the exterior values that feed them.
      if (argument.getOwner() == &compute.getBody().front()) {
        return materializeScalar(compute.getInputs()[argument.getArgNumber()]);
      }
      return value;
    }
    if (Value cached = scalars.lookup(value)) {
      return cached;
    }
    Operation *op = value.getDefiningOp();
    if (auto dim = dyn_cast_or_null<DimOp>(op)) {
      TypedValue<MemRefType> buffer = getInputBuffer(dim.getInput());
      if (!buffer) {
        return dim.emitError("dynamic extent has no boundary source");
      }
      MLIR_ASSIGN_OR_RETURN(
          BufferAccess access,
          getBufferAccess(builder, function, buffer, dim.getLoc()));
      Value extent = getValueOrCreateConstantIndexOp(
          builder, dim.getLoc(), access.sizes[dim.getIndex()]);
      scalars.insert(value, extent);
      return extent;
    }
    if (!op || !isMemoryEffectFree(op) || op->getNumRegions()) {
      return emitError(value.getLoc(), "expected pure scalar setup");
    }
    IRMapping mapping;
    for (Value operand : op->getOperands()) {
      if (isa<RankedTensorType>(operand.getType())) {
        return op->emitError("scalar setup cannot depend on a tensor operand");
      }
      MLIR_ASSIGN_OR_RETURN(Value scalar, materializeScalar(operand));
      mapping.map(operand, scalar);
    }
    Operation *clone = builder.clone(*op, mapping);
    for (auto [original, result] :
         llvm::zip_equal(op->getResults(), clone->getResults())) {
      scalars.insert(original, result);
    }
    return scalars.lookup(value);
  }

  /// Lower a recurrence to explicit tiled TensorIR inside an scf.for over the
  /// scan steps. The body is tiled backward from its yields through the
  /// TileableOpInterface maps of its operations, like the computation: the
  /// next carry takes the tile of the carry, and each per-step result the tile
  /// it stores. Scanned inputs load the tiles that their users read at the
  /// current step. The carry is loop-carried, so the body may only read the
  /// tile of the carry that this grid tile carries.
  FailureOr<Value> materializeScanSlice(ScanSliceOp scanSlice,
                                        ArrayRef<Value> coordinates,
                                        ArrayRef<int64_t> tileShape) {
    auto carryType = cast<TensorType>(scanSlice.getInputs().front().getType());
    if (tileShape.size() != static_cast<size_t>(carryType.getRank())) {
      return scanSlice.emitError(
          "scan_slice requires a carry-ranked source layout and tile");
    }
    Block &body = scanSlice.getBody().front();
    SmallVector<BufferAccess> stores;
    for (Value output : scanSlice.getResults().drop_front()) {
      auto access = outputAccesses.find(output);
      if (!output.hasOneUse() || access == outputAccesses.end()) {
        return scanSlice.emitError(
            "scan_slice side results must have one boundary store");
      }
      auto outputType = cast<TensorType>(output.getType());
      int64_t stride = 1;
      for (int64_t dim = outputType.getRank() - 1; dim >= 0; --dim) {
        if (outputType.getDimSize(dim) != 1 &&
            getConstantIntValue(access->second.strides[dim]) != stride) {
          return scanSlice.emitError(
              "scan_slice side outputs require contiguous strides");
        }
        stride *= outputType.getDimSize(dim);
      }
      stores.push_back(access->second);
    }
    MLIR_ASSIGN_OR_RETURN(
        Value carry,
        materialize(scanSlice.getInputs().front(), coordinates, tileShape));
    Location loc = scanSlice.getLoc();
    int64_t extent = scanSlice.getScanExtent();
    Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
    Value upper = arith::ConstantIndexOp::create(builder, loc, extent);
    Value one = arith::ConstantIndexOp::create(builder, loc, 1);
    auto loop =
        scf::ForOp::create(builder, loc, zero, upper, one, ValueRange{carry});
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToEnd(loop.getBody());
    Value step = loop.getInductionVar();
    if (scanSlice.getReverse()) {
      Value last = arith::ConstantIndexOp::create(builder, loc, extent - 1);
      step = arith::SubIOp::create(builder, loc, last, step);
    }
    auto offsetAtStep = [&](OpFoldResult base, int64_t stride) -> Value {
      Value strideValue = arith::ConstantIndexOp::create(builder, loc, stride);
      Value offset = arith::MulIOp::create(builder, loc, step, strideValue);
      Value baseValue = getValueOrCreateConstantIndexOp(builder, loc, base);
      return arith::AddIOp::create(builder, loc, baseValue, offset);
    };

    // The views of the scanned inputs at the current step, built on first use.
    SmallVector<std::optional<BufferAccess>> inputs(
        scanSlice.getScanDimensions().size());
    auto getInput = [&](unsigned index) -> FailureOr<BufferAccess> {
      if (inputs[index]) {
        return *inputs[index];
      }
      int64_t dimension = scanSlice.getScanDimensions()[index];
      const BufferAccess *access =
          getInputAccess(scanSlice->getOperand(index + 1));
      if (!access) {
        return scanSlice.emitError(
            "scan_slice inputs must be boundary tensors during formation");
      }
      BufferAccess descriptor = *access;
      descriptor.isArgument = false;
      auto scanStride = getConstantIntValue(descriptor.strides[dimension]);
      if (!scanStride) {
        return scanSlice.emitError("scan_slice requires a static scan stride");
      }
      descriptor.offset = offsetAtStep(descriptor.offset, *scanStride);
      descriptor.sizes.erase(descriptor.sizes.begin() + dimension);
      descriptor.strides.erase(descriptor.strides.begin() + dimension);
      // descriptor.alignment already accounts for the static source offset.
      // Every step adds scanStride elements (also for reverse scans), so use
      // the alignment after one stride as the guarantee shared by all steps.
      int64_t alignment = getByteAlignmentAfterElementOffset(
          descriptor.alignment.getInt(), *scanStride,
          getStorageBitWidth(access->elementType));
      descriptor.alignment = builder.getI64IntegerAttr(alignment);
      inputs[index] = std::move(descriptor);
      return *inputs[index];
    };

    // Tile every yielded value, then store the per-step results. A per-step
    // result spans the carry tile except along its unit dimensions. Tiles of
    // the body stay inside the loop.
    CacheScope scope(*this);
    llvm::SaveAndRestore<Block *> bodyScope(scanBody, &body);
    llvm::SaveAndRestore<function_ref<FailureOr<BufferAccess>(unsigned)>>
        inputScope(getScanInput, getInput);
    cache.push_back({body.getArgument(0), SmallVector<Value>(coordinates),
                     SmallVector<int64_t>(tileShape), TilePaddingAttr(),
                     loop.getRegionIterArgs().front()});
    auto yield = scanSlice.getBodyTerminator();
    MLIR_ASSIGN_OR_RETURN(Value nextCarry, materialize(yield.getOperand(0),
                                                       coordinates, tileShape));
    SmallVector<ScanSliceOutputSlice> slices;
    SmallVector<SmallVector<Value>> indices;
    SmallVector<Value> tiles;
    for (auto [index, output] :
         llvm::enumerate(scanSlice.getResults().drop_front())) {
      slices.push_back(
          getScanSliceOutputSlice(cast<TensorType>(output.getType()),
                                  scanSlice.getOutputDimensions()[index]));
      SmallVector<Value> &outputIndices =
          indices.emplace_back(coordinates.begin(), coordinates.end());
      SmallVector<int64_t> shape(tileShape);
      for (auto [dim, size] : llvm::enumerate(slices.back().shape)) {
        if (size == 1) {
          outputIndices[dim] = zero;
          shape[dim] = 1;
        }
      }
      MLIR_ASSIGN_OR_RETURN(Value tile, materialize(yield.getOperand(index + 1),
                                                    outputIndices, shape));
      tiles.push_back(tile);
    }
    for (auto [store, slice, outputIndices, tile] :
         llvm::zip_equal(stores, slices, indices, tiles)) {
      BufferAccess metadata = store;
      metadata.isArgument = false;
      metadata.offset = offsetAtStep(builder.getIndexAttr(0), slice.scanStride);
      metadata.sizes.clear();
      metadata.strides.clear();
      for (auto [size, stride] : llvm::zip_equal(slice.shape, slice.strides)) {
        metadata.sizes.push_back(builder.getIndexAttr(size));
        metadata.strides.push_back(builder.getIndexAttr(stride));
      }
      metadata.alignment = builder.getI64IntegerAttr(1);
      createTiledStore(builder, loc, tile, metadata,
                       getAsOpFoldResult(outputIndices));
    }
    scf::YieldOp::create(builder, loc, nextCarry);
    return loop.getResult(0);
  }

  ComputeOp compute;
  func::FuncOp function;
  const DenseMap<Value, BufferAccess> &inputAccesses, &outputAccesses;
  int64_t reductionTileSize;
  IRRewriter &builder;
  SmallVector<Entry> cache;
  /// The body of the scan_slice being tiled, and the view of its scanned
  /// input `index` at the current scan step.
  Block *scanBody = nullptr;
  function_ref<FailureOr<BufferAccess>(unsigned)> getScanInput;
  llvm::ScopedHashTable<Value, Value> scalars;
  llvm::ScopedHashTableScope<Value, Value> scalarScope{scalars};
};
} // namespace

static LogicalResult formGridComponent(func::FuncOp function, ComputeOp compute,
                                       int64_t reductionTileSize) {
  DenseI32ArrayAttr tileAttr = compute.getTileSizeAttr();
  if (!tileAttr) {
    return compute.emitOpError("requires a selected tile_size");
  }
  SmallVector<int64_t> tileShape(tileAttr.asArrayRef().begin(),
                                 tileAttr.asArrayRef().end());
  if (failed(compute.verifyTileShape(tileShape))) {
    return failure();
  }
  // A tile spans the single element of a unit dimension.
  SmallVector<int64_t> rootShape = compute.getIterationShape();
  for (auto [tile, extent] : llvm::zip_equal(tileShape, rootShape)) {
    if (extent == 1) {
      tile = 1;
    }
  }

  // Describe buffer views where they are bridged to tensors, so that their
  // metadata dominates the grid.
  DenseMap<Value, BufferAccess> inputAccesses;
  for (Value input : compute.getInputs()) {
    TypedValue<MemRefType> buffer = getInputBuffer(input);
    if (!isa<RankedTensorType>(input.getType())) {
      continue;
    }
    if (!buffer) {
      return compute.emitOpError(
          "expects tensor inputs to load boundary buffer views");
    }
    if (inputAccesses.contains(input)) {
      continue;
    }
    OpBuilder builder(input.getDefiningOp());
    MLIR_ASSIGN_OR_RETURN(
        BufferAccess access,
        getViewAccess(builder, function, buffer, input.getLoc()));
    inputAccesses.try_emplace(input, std::move(access));
  }

  Operation *terminator = compute.getBody().front().getTerminator();
  ValueRange resultValues = terminator->getOperands();
  SmallVector<bufferization::MaterializeInDestinationOp> destinations;
  SmallVector<BufferAccess> outputAccesses;
  DenseMap<Value, BufferAccess> outputAccessByValue;
  for (auto [result, yielded] :
       llvm::zip_equal(compute.getResults(), resultValues)) {
    bufferization::MaterializeInDestinationOp destination =
        getResultDestination(cast<OpResult>(result));
    if (!result.hasOneUse() || !destination ||
        destination->getNumResults() != 0) {
      return compute.emitOpError()
             << "expects result #" << cast<OpResult>(result).getResultNumber()
             << " to materialize into a buffer view";
    }
    OpBuilder builder(destination);
    MLIR_ASSIGN_OR_RETURN(BufferAccess access,
                          getViewAccess(builder, function,
                                        destination.getDest(),
                                        destination.getLoc()));
    outputAccessByValue.try_emplace(yielded, access);
    outputAccesses.push_back(std::move(access));
    destinations.push_back(destination);
  }

  // Dynamic iteration extents come from destinations that enumerate them.
  SmallVector<OpFoldResult> dynamicRootExtents(rootShape.size());
  for (auto [result, yielded, access] :
       llvm::zip_equal(compute.getResults(), resultValues, outputAccesses)) {
    if (isStreamingScanSliceResult(yielded)) {
      continue;
    }
    auto type = cast<RankedTensorType>(result.getType());
    for (auto [dim, extent] : llvm::enumerate(rootShape)) {
      if (!dynamicRootExtents[dim] && ShapedType::isDynamic(extent) &&
          type.isDynamicDim(dim)) {
        dynamicRootExtents[dim] = access.sizes[dim];
      }
    }
  }

  // Build the grid before the terminator so that metadata extracted at every
  // bridge dominates the tiled body. The untiled TensorIR computation is
  // erased once materialization succeeds.
  OpBuilder entryBuilder(function.getBody().front().getTerminator());
  SmallVector<OpFoldResult> tileCounts;
  tileCounts.reserve(rootShape.size());
  for (auto [dimension, pair] :
       llvm::enumerate(llvm::zip_equal(rootShape, tileShape))) {
    auto [extent, tile] = pair;
    OpFoldResult rootExtent =
        ShapedType::isDynamic(extent)
            ? OpFoldResult(dynamicRootExtents[dimension])
            : OpFoldResult(entryBuilder.getIndexAttr(extent));
    if (!rootExtent) {
      return function.emitError() << "normalized dimension " << dimension
                                  << " is dynamic but has no runtime extent";
    }
    tileCounts.push_back(
        createTileCount(entryBuilder, function.getLoc(), rootExtent, tile));
  }
  FailureOr<OpFoldResult> totalTiles =
      createProduct(entryBuilder, function.getLoc(), tileCounts);
  if (failed(totalTiles)) {
    return function.emitError(
        "flattened static grid tile count overflows index range");
  }

  ArrayAttr mapping = entryBuilder.getArrayAttr({gpu::GPUBlockMappingAttr::get(
      function.getContext(), gpu::MappingId::DimX)});
  LogicalResult bodyStatus = success();
  scf::ForallOp::create(
      entryBuilder, function.getLoc(), ArrayRef<OpFoldResult>{*totalTiles},
      /*outputs=*/ValueRange{}, mapping,
      [&](OpBuilder &builder, Location loc, ValueRange bodyArguments) {
        // Delinearize 1D block ID to multi-dimensional tile coordinates.
        SmallVector<Value> coordinates =
            delinearize(builder, loc, bodyArguments.front(), tileCounts);
        IRRewriter rewriter(function.getContext());
        rewriter.setInsertionPoint(builder.getBlock(),
                                   builder.getInsertionPoint());
        TileMaterializer materializer(compute, function, inputAccesses,
                                      outputAccessByValue, reductionTileSize,
                                      rewriter);

        // Recursively materialize the tiled compute graph backward from each
        // result. A result tile spans one element of each projected
        // dimension.
        Value zero;
        for (auto [result, yielded, access, destination] :
             llvm::zip_equal(compute.getResults(), resultValues, outputAccesses,
                             destinations)) {
          if (isStreamingScanSliceResult(yielded)) {
            continue;
          }
          auto type = cast<RankedTensorType>(result.getType());
          SmallVector<Value> resultCoordinates(coordinates);
          SmallVector<int64_t> resultShape(tileShape);
          for (auto [dim, extent] : llvm::enumerate(type.getShape())) {
            if (extent == 1 && rootShape[dim] != 1) {
              if (!zero) {
                zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
              }
              resultCoordinates[dim] = zero;
              resultShape[dim] = 1;
            }
          }
          FailureOr<Value> tiledResult =
              materializer.materialize(yielded, resultCoordinates, resultShape);
          if (failed(tiledResult)) {
            bodyStatus = failure();
            return;
          }
          createTiledStore(rewriter, destination.getLoc(), *tiledResult, access,
                           getAsOpFoldResult(resultCoordinates));
        }
        scf::InParallelOp::create(rewriter, loc);
      });
  if (failed(bodyStatus)) {
    return failure();
  }

  for (bufferization::MaterializeInDestinationOp destination : destinations) {
    destination->erase();
  }
  return success();
}

/// Assign each normalized component a disjoint range of linear block IDs.
static void combineComponentGrids(func::FuncOp function) {
  SmallVector<scf::ForallOp> grids(function.getOps<scf::ForallOp>());
  if (grids.size() < 2) {
    return;
  }
  OpBuilder builder(function.getBody().front().getTerminator());
  Location loc = function.getLoc();
  Value total = arith::ConstantIndexOp::create(builder, loc, 0);
  SmallVector<Value> offsets, limits;
  for (scf::ForallOp grid : grids) {
    offsets.push_back(total);
    Value count = getValueOrCreateConstantIndexOp(
        builder, loc, grid.getMixedUpperBound().front());
    total = arith::AddIOp::create(builder, loc, total, count);
    limits.push_back(total);
  }
  auto mapping = grids.front().getMappingAttr();
  scf::ForallOp::create(
      builder, loc, ArrayRef<OpFoldResult>{total}, ValueRange{}, mapping,
      [&](OpBuilder &bodyBuilder, Location bodyLoc, ValueRange arguments) {
        for (auto [index, grid] : llvm::enumerate(grids)) {
          Value first = arith::CmpIOp::create(
              bodyBuilder, bodyLoc, arith::CmpIPredicate::uge,
              arguments.front(), offsets[index]);
          Value last = arith::CmpIOp::create(bodyBuilder, bodyLoc,
                                             arith::CmpIPredicate::ult,
                                             arguments.front(), limits[index]);
          Value active =
              arith::AndIOp::create(bodyBuilder, bodyLoc, first, last);
          auto condition =
              scf::IfOp::create(bodyBuilder, bodyLoc, active, false);
          OpBuilder::InsertionGuard guard(bodyBuilder);
          bodyBuilder.setInsertionPointToStart(
              &condition.getThenRegion().front());
          // The condition bounds the block below by the segment's offset,
          // so the subtraction cannot wrap.
          Value coordinate = arith::SubIOp::create(
              bodyBuilder, bodyLoc, arguments.front(), offsets[index],
              arith::IntegerOverflowFlags::nuw);
          IRMapping values;
          values.map(grid.getInductionVar(0), coordinate);
          for (Operation &op : grid.getBody()->without_terminator()) {
            bodyBuilder.clone(op, values);
          }
        }
        scf::InParallelOp::create(bodyBuilder, bodyLoc);
      });
  for (scf::ForallOp grid : grids) {
    grid.erase();
  }
}

static LogicalResult formGrid(func::FuncOp function,
                              int64_t reductionTileSize) {
  if (!function->hasAttr(TensorIRDialect::getBufferizedProgramAttrName())) {
    return success();
  }
  SmallVector<ComputeOp> computes(
      function.getBody().front().getOps<ComputeOp>());
  if (computes.empty()) {
    return function.emitError("expected a normalized computation");
  }
  for (ComputeOp compute : computes) {
    if (failed(formGridComponent(function, compute, reductionTileSize))) {
      return failure();
    }
  }
  combineComponentGrids(function);
  IRRewriter rewriter(function.getContext());
  for (Operation &op : llvm::make_early_inc_range(
           llvm::reverse(function.getBody().front().getOperations()))) {
    if (!isa<scf::ForallOp>(op) && isOpTriviallyDead(&op)) {
      rewriter.eraseOp(&op);
    }
  }
  function->removeAttr(TensorIRDialect::getBufferizedProgramAttrName());
  return success();
}

namespace {
struct FormGridPass
    : public nv_tensor_ir::impl::FormGridPassBase<FormGridPass> {
  using Base::Base;
  void runOnOperation() override {
    if (reduction_tile_size <= 0 || !llvm::isPowerOf2_64(reduction_tile_size)) {
      getOperation().emitError(
          "reduction-tile-size must be a positive power of two, got ")
          << static_cast<int64_t>(reduction_tile_size);
      return signalPassFailure();
    }
    if (failed(formGrid(getOperation(), reduction_tile_size))) {
      signalPassFailure();
    }
  }
};
} // namespace
