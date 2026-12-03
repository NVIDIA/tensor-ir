// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Support/TCutegen.h"

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/FunctionImplementation.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"

#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#define DEBUG_TYPE "tensor-ops"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
namespace tcg = mlir::nv_tensor_ir::tcutegen;

/// Device index arguments use the scalar 32-bit index representation.
Type mlir::nv_tensor_ir::getKernelArgumentType(Type type) {
  return type.isIndex() ? IntegerType::get(type.getContext(), 32) : type;
}

/// Expand a logical device argument into scalar CUDA Tile parameters. Memrefs
/// expand to an aligned pointer, a dynamic offset, dynamic sizes, and explicit
/// dynamic strides, in that order; static offsets must fit in signed i32.
LogicalResult
mlir::nv_tensor_ir::appendKernelABIType(Type type,
                                        SmallVectorImpl<Type> &parameters) {
  MLIRContext *context = type.getContext();
  auto scalar = [&](Type element) {
    if (auto integer = dyn_cast<IntegerType>(element)) {
      element = IntegerType::get(context, integer.getWidth());
    }
    if (element.isIndex()) {
      element = IntegerType::get(context, 32);
    }
    return cuda_tile::TileType::get(ArrayRef<int64_t>{}, element);
  };
  if (auto memref = dyn_cast<MemRefType>(type)) {
    SmallVector<int64_t> strides;
    int64_t offset;
    if (memref.getMemorySpace() ||
        failed(memref.getStridesAndOffset(strides, offset)) ||
        (!ShapedType::isDynamic(offset) &&
         (offset < INT32_MIN || offset > INT32_MAX))) {
      return failure();
    }
    Type element = scalar(memref.getElementType()).getElementType();
    parameters.push_back(scalar(cuda_tile::PointerType::get(element)));
    unsigned count = ShapedType::isDynamic(offset) + memref.getNumDynamicDims();
    if (!memref.getLayout().isIdentity()) {
      count += llvm::count_if(strides, ShapedType::isDynamic);
    }
    parameters.append(count, scalar(IntegerType::get(context, 32)));
    return success();
  }
  if (!type.isIndex() && !type.isIntOrFloat()) {
    return failure();
  }
  parameters.push_back(scalar(type));
  return success();
}

LogicalResult LaunchOp::verify() {
  if (bool(getClusterSizeX()) != bool(getClusterSizeY()) ||
      bool(getClusterSizeX()) != bool(getClusterSizeZ())) {
    return emitOpError("requires all three cluster dimensions or none");
  }
  return success();
}

LogicalResult LaunchOp::verifySymbolUses(SymbolTableCollection &symbols) {
  Operation *target = symbols.lookupNearestSymbolFrom(*this, getKernelAttr());
  if (isa_and_nonnull<GraphOp>(target)) {
    return success();
  }
  auto entry = dyn_cast_or_null<cuda_tile::EntryOp>(target);
  if (!entry) {
    return emitOpError("requires a TensorIR graph or CUDA Tile entry symbol");
  }
  if (getClusterSizeX() || getStream()) {
    return emitOpError(
        "CUDA Tile launches do not support clusters or an explicit stream");
  }
  auto metadata = entry->getAttrOfType<KernelMetadataAttr>(
      TensorIRDialect::getKernelMetadataAttrName());
  if (!metadata || metadata.getSignature().getNumResults() ||
      !llvm::equal(metadata.getSignature().getInputs(),
                   llvm::map_range(getKernelOperands().getTypes(),
                                   getKernelArgumentType))) {
    return emitOpError("arguments must match the logical device signature");
  }
  if (DenseI32ArrayAttr staticGrid = metadata.getStaticGrid()) {
    for (auto [size, expected] : llvm::zip_equal(
             ValueRange{getGridSizeX(), getGridSizeY(), getGridSizeZ()},
             staticGrid.asArrayRef())) {
      std::optional<int64_t> constant = getConstantIntValue(size);
      if (constant && *constant != expected) {
        return emitOpError("grid must match the kernel's static grid");
      }
    }
  }
  SmallVector<Type> parameters;
  for (Type type : getKernelOperands().getTypes()) {
    if (failed(appendKernelABIType(type, parameters))) {
      return emitOpError("unsupported device argument type ") << type;
    }
  }
  if (!llvm::equal(parameters, entry.getArgumentTypes())) {
    return emitOpError("expanded arguments must match the CUDA Tile signature");
  }
  return success();
}

FailureOr<SmallVector<int64_t>>
mlir::nv_tensor_ir::getScanSliceInputAxes(ArrayRef<int64_t> carryShape,
                                          ArrayRef<int64_t> sliceShape) {
  SmallVector<int64_t> axes;
  size_t carryDim = 0;
  for (int64_t extent : sliceShape) {
    if (extent == 1) {
      axes.push_back(-1);
      continue;
    }
    while (carryDim < carryShape.size() && carryShape[carryDim] == 1) {
      ++carryDim;
    }
    if (carryDim == carryShape.size() || carryShape[carryDim] != extent) {
      return failure();
    }
    axes.push_back(carryDim++);
  }
  return axes;
}

bool mlir::nv_tensor_ir::isGraphOutput(Value value) {
  return llvm::any_of(value.getUsers(),
                      [](Operation *user) { return isa<ResultsOp>(user); });
}

FailureOr<int64_t> mlir::nv_tensor_ir::mergeEqualDimensions(int64_t lhs,
                                                            int64_t rhs) {
  if (lhs == rhs) {
    return lhs;
  }
  if (ShapedType::isDynamic(lhs)) {
    return rhs;
  }
  if (ShapedType::isDynamic(rhs)) {
    return lhs;
  }
  return failure();
}

LogicalResult mlir::nv_tensor_ir::verifyMatmulShapes(Operation *op,
                                                     RankedTensorType aType,
                                                     RankedTensorType bType,
                                                     RankedTensorType cType) {
  if (aType.getRank() < 2 || bType.getRank() != aType.getRank() ||
      cType.getRank() != aType.getRank()) {
    if (aType.getRank() < 2) {
      return op->emitOpError()
             << "expects rank of at least 2, but got " << aType.getRank();
    }
    return op->emitOpError("expects A, B, and C to have the same rank");
  }

  ArrayRef<int64_t> aShape = aType.getShape();
  ArrayRef<int64_t> bShape = bType.getShape();
  ArrayRef<int64_t> cShape = cType.getShape();
  unsigned rank = aType.getRank();
  ArrayRef<int64_t> aBatchShape = aShape.drop_back(2);
  ArrayRef<int64_t> bBatchShape = bShape.drop_back(2);
  ArrayRef<int64_t> cBatchShape = cShape.drop_back(2);
  for (auto [aDim, bDim, cDim] :
       llvm::zip_equal(aBatchShape, bBatchShape, cBatchShape)) {
    FailureOr<int64_t> expected = mergeEqualDimensions(aDim, bDim);
    if (failed(expected) || cDim != *expected) {
      return op->emitOpError()
             << "expects C batch dimensions to equal the merged shape of A "
                "and B, but got "
             << aBatchShape << ", " << bBatchShape << ", and " << cBatchShape;
    }
  }

  if (failed(mergeEqualDimensions(aShape[rank - 1], bShape[rank - 2]))) {
    return op->emitOpError()
           << "expects the contracting dimensions of A and B to match, but got "
           << aShape[rank - 1] << " and " << bShape[rank - 2];
  }

  if (aShape[rank - 2] != cShape[rank - 2] ||
      bShape[rank - 1] != cShape[rank - 1]) {
    return op->emitOpError()
           << "expects C's matrix dimensions to be inherited exactly from "
              "A's rows and B's columns, but got A, B, and C shapes "
           << aType << ", " << bType << ", and " << cType;
  }

  return success();
}

LogicalResult
mlir::nv_tensor_ir::detail::verifyDynamicDimsOpInterface(Operation *op,
                                                         bool allowOmitted) {
  auto dynamicDimsOp = cast<DynamicDimsOpInterface>(op);
  Operation::operand_range dynamicSizes = dynamicDimsOp.getDynamicDims();
  if (allowOmitted && dynamicSizes.empty()) {
    return success();
  }
  size_t expectedCount = 0;
  for (Value result : op->getResults()) {
    expectedCount += cast<ShapedType>(result.getType()).getNumDynamicDims();
  }
  if (dynamicSizes.size() != expectedCount) {
    return op->emitOpError()
           << "requires one dynamic_dims operand for every dynamic result "
              "dimension, but got "
           << dynamicSizes.size() << " operand(s) for " << expectedCount
           << " dynamic dimension(s)";
  }
  if (!dynamicSizes.empty() &&
      dynamicSizes.getBeginOperandIndex() + dynamicSizes.size() !=
          op->getNumOperands()) {
    return op->emitOpError()
           << "requires dynamic_dims operands to follow the other operands";
  }
  return success();
}

SmallVector<OpOperand *>
mlir::nv_tensor_ir::detail::getDataOperands(Operation *op) {
  auto dynamicDims = dyn_cast<DynamicDimsOpInterface>(op);
  SmallVector<OpOperand *> operands;
  for (OpOperand &operand : op->getOpOperands()) {
    if (!dynamicDims || !dynamicDims.isDynamicDimOperand(operand)) {
      operands.push_back(&operand);
    }
  }
  return operands;
}

/// Merges the static extents of all dimensions that index each loop of `op`.
/// Fails if two static extents of one loop differ.
static FailureOr<SmallVector<int64_t>>
mergeStaticLoopRanges(IterationDomainOpInterface op) {
  SmallVector<int64_t> ranges(op.getNumLoops(), ShapedType::kDynamic);
  for (auto [value, map] :
       llvm::zip_equal(op.getIndexedValues(), op.getIterationDomainMaps())) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type) {
      continue;
    }
    for (auto [dim, expr] : llvm::enumerate(map.getResults())) {
      auto loop = dyn_cast<AffineDimExpr>(expr);
      if (!loop) {
        continue;
      }
      int64_t &range = ranges[loop.getPosition()];
      FailureOr<int64_t> merged =
          mergeEqualDimensions(range, type.getDimSize(dim));
      if (failed(merged)) {
        return failure();
      }
      range = *merged;
    }
  }
  return ranges;
}

LogicalResult
mlir::nv_tensor_ir::detail::verifyIterationDomainOpInterface(Operation *op) {
  auto domain = cast<IterationDomainOpInterface>(op);
  SmallVector<utils::IteratorType> iterators = domain.getLoopIteratorTypes();
  SmallVector<AffineMap> operandMaps = domain.getOperandIndexingMaps();
  SmallVector<AffineMap> resultMaps = domain.getResultIndexingMaps();
  if (operandMaps.size() != domain.getDataOperands().size() ||
      resultMaps.size() != op->getNumResults()) {
    return op->emitOpError()
           << "requires one indexing map per data operand and result";
  }

  llvm::SmallBitVector operandLoops(iterators.size());
  SmallVector<AffineMap> maps = domain.getIterationDomainMaps();
  for (auto [index, value, map] :
       llvm::enumerate(domain.getIndexedValues(), maps)) {
    auto type = dyn_cast<ShapedType>(value.getType());
    int64_t rank = type ? type.getRank() : 0;
    if (map.getNumDims() != iterators.size() || map.getNumSymbols() != 0 ||
        map.getNumResults() != rank) {
      return op->emitOpError()
             << "indexing map #" << index << " must map " << iterators.size()
             << " loops to the " << rank << " dimensions of its value";
    }
    bool isResult = index >= operandMaps.size();
    llvm::SmallBitVector loops(iterators.size());
    for (auto [dim, expr] : llvm::enumerate(map.getResults())) {
      if (auto loop = dyn_cast<AffineDimExpr>(expr)) {
        if (loops.test(loop.getPosition())) {
          return op->emitOpError() << "indexing map #" << index << " uses loop "
                                   << loop.getPosition() << " more than once";
        }
        loops.set(loop.getPosition());
        continue;
      }
      auto constant = dyn_cast<AffineConstantExpr>(expr);
      if (!constant || constant.getValue() != 0 || type.getDimSize(dim) != 1) {
        return op->emitOpError()
               << "indexing map #" << index
               << " results must be loops or 0 at static unit dimensions";
      }
    }
    if (!isResult) {
      operandLoops |= loops;
      continue;
    }
    for (auto [loop, iterator] : llvm::enumerate(iterators)) {
      if (loops.test(loop) != (iterator == utils::IteratorType::parallel)) {
        return op->emitOpError()
               << "result indexing map #" << index - operandMaps.size()
               << " must use every parallel loop and no reduction loop";
      }
    }
  }
  for (auto [loop, iterator] : llvm::enumerate(iterators)) {
    if (iterator == utils::IteratorType::reduction &&
        !operandLoops.test(loop)) {
      return op->emitOpError()
             << "reduction loop " << loop << " must index a data operand";
    }
  }

  FailureOr<SmallVector<int64_t>> ranges = mergeStaticLoopRanges(domain);
  if (failed(ranges)) {
    return op->emitOpError()
           << "requires equal static extents for the dimensions of each loop";
  }
  for (auto [loop, range] : llvm::enumerate(*ranges)) {
    if (ShapedType::isDynamic(range) && !operandLoops.test(loop) &&
        !isa<DynamicDimsOpInterface>(op)) {
      return op->emitOpError()
             << "requires dynamic_dims operands for the extent of loop "
             << loop;
    }
  }
  return success();
}

SmallVector<int64_t>
mlir::nv_tensor_ir::detail::getStaticLoopRanges(Operation *op) {
  FailureOr<SmallVector<int64_t>> ranges =
      mergeStaticLoopRanges(cast<IterationDomainOpInterface>(op));
  assert(succeeded(ranges) && "verified operations have mergeable extents");
  return *ranges;
}

/// Returns the extent of loop `loop` of `op`, reading dimensions of
/// `operands` in place of the operands of `op`: its static extent from
/// `staticRanges`, else the first data-operand dimension that indexes it, else
/// the `dynamic_sizes` operand of the first result dimension that indexes it.
static OpFoldResult getMixedLoopSize(OpBuilder &b,
                                     IterationDomainOpInterface op,
                                     ArrayRef<int64_t> staticRanges,
                                     ValueRange operands, unsigned loop) {
  int64_t range = staticRanges[loop];
  if (!ShapedType::isDynamic(range)) {
    return b.getIndexAttr(range);
  }
  AffineExpr loopExpr = b.getAffineDimExpr(loop);
  for (auto [operand, map] :
       llvm::zip_equal(op.getDataOperands(), op.getOperandIndexingMaps())) {
    if (std::optional<unsigned> dim = map.getResultPosition(loopExpr)) {
      return tensor::getMixedSize(b, op.getLoc(),
                                  operands[operand->getOperandNumber()], *dim);
    }
  }
  auto dynamicDims = cast<DynamicDimsOpInterface>(op.getOperation());
  assert(!dynamicDims.getDynamicDims().empty() &&
         "result extents require a populated dynamic_dims segment");
  unsigned begin = dynamicDims.getDynamicDims().getBeginOperandIndex();
  for (auto [result, map] :
       llvm::zip_equal(op->getResults(), op.getResultIndexingMaps())) {
    if (std::optional<unsigned> dim = map.getResultPosition(loopExpr)) {
      return operands[begin + dynamicDims.getDynamicDimIndex(
                                  result.getResultNumber(), *dim)];
    }
  }
  llvm_unreachable("verified loops index a data operand or a result");
}

SmallVector<OpFoldResult> mlir::nv_tensor_ir::detail::getMixedResultSizes(
    OpBuilder &b, Operation *op, ValueRange operands, unsigned resultNumber) {
  assert(operands.size() == op->getNumOperands() &&
         "expected one value per operand");
  auto domain = cast<IterationDomainOpInterface>(op);
  auto type = cast<ShapedType>(op->getResult(resultNumber).getType());
  AffineMap map = domain.getResultIndexingMaps()[resultNumber];
  SmallVector<int64_t> staticRanges = domain.getStaticLoopRanges();
  SmallVector<OpFoldResult> sizes;
  for (auto [dim, expr] : llvm::enumerate(map.getResults())) {
    if (!type.isDynamicDim(dim)) {
      sizes.push_back(b.getIndexAttr(type.getDimSize(dim)));
      continue;
    }
    sizes.push_back(getMixedLoopSize(b, domain, staticRanges, operands,
                                     cast<AffineDimExpr>(expr).getPosition()));
  }
  return sizes;
}

static ParseResult parseContractionDomainMaps(OpAsmParser &parser,
                                              ArrayAttr &domainMaps) {
  SmallVector<std::pair<StringRef, AffineExpr>> dimensions;
  auto parseDimension = [&]() -> ParseResult {
    auto loc = parser.getCurrentLocation();
    StringRef name;
    if (parser.parseKeyword(&name)) {
      return failure();
    }
    if (llvm::any_of(dimensions,
                     [&](const auto &dim) { return dim.first == name; })) {
      return parser.emitError(loc, "duplicate indexing-map dimension ") << name;
    }
    dimensions.emplace_back(
        name, getAffineDimExpr(dimensions.size(), parser.getContext()));
    return success();
  };
  if (parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren,
                                     parseDimension) ||
      parser.parseArrow()) {
    return failure();
  }

  SmallVector<Attribute> maps;
  for (unsigned i = 0; i < 3; ++i) {
    if (i && parser.parseComma()) {
      return failure();
    }
    SmallVector<AffineExpr> results;
    auto parseResult = [&]() -> ParseResult {
      AffineExpr expr;
      if (parser.parseAffineExpr(dimensions, expr)) {
        return failure();
      }
      results.push_back(expr);
      return success();
    };
    if (parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren,
                                       parseResult)) {
      return failure();
    }
    auto map =
        AffineMap::get(dimensions.size(), 0, results, parser.getContext());
    maps.push_back(AffineMapAttr::get(map));
  }
  domainMaps = parser.getBuilder().getArrayAttr(maps);
  return success();
}

static void printContractionDomainMaps(OpAsmPrinter &printer, Operation *,
                                       ArrayAttr domainMaps) {
  auto firstMap = cast<AffineMapAttr>(domainMaps[0]).getValue();
  printer << '(';
  llvm::interleaveComma(llvm::seq<unsigned>(0, firstMap.getNumDims()), printer,
                        [&](unsigned i) { printer << 'd' << i; });
  printer << ") -> ";
  llvm::interleaveComma(domainMaps, printer, [&](Attribute attr) {
    printer << '(';
    llvm::interleaveComma(cast<AffineMapAttr>(attr).getValue().getResults(),
                          printer);
    printer << ')';
  });
}

static ParseResult parseReductionBody(OpAsmParser &parser, Region &body);
static void printReductionBody(OpAsmPrinter &printer, Operation *,
                               Region &body);

/// Parses one operand, or a parenthesized list of several, of a scatter.
static ParseResult
parseScatterOperands(OpAsmParser &parser,
                     SmallVectorImpl<OpAsmParser::UnresolvedOperand> &operands);
static void printScatterOperands(OpAsmPrinter &printer, Operation *,
                                 OperandRange operands);
/// Parses one type, or a parenthesized list of several, of a scatter.
static ParseResult parseScatterTypes(OpAsmParser &parser,
                                     SmallVectorImpl<Type> &types);
static void printScatterTypes(OpAsmPrinter &printer, Operation *,
                              TypeRange types);
/// Parses the custom combiner of a scatter, when it is present.
static OptionalParseResult parseScatterBody(OpAsmParser &parser, Region &body);
static void printScatterBody(OpAsmPrinter &printer, Operation *, Region &body);

#define GET_OP_CLASSES
#include "tensor_ir/Dialect/TensorOps.cpp.inc"

// enum attribute definitions
#include "tensor_ir/Dialect/TensorEnums.cpp.inc"

template <typename OpTy>
static LogicalResult verifyViewOperands(OpTy op) {
  auto view = cast<MemRefType>(op.getView().getType());
  auto tile = cast<RankedTensorType>(op.getTile().getType());
  if (view.getRank() != tile.getRank()) {
    return op.emitOpError("expected view and tile to have the same rank");
  }
  if (view.getElementType() != tile.getElementType()) {
    return op.emitOpError(
        "expected view and tile to have the same element type");
  }
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(view.getStridesAndOffset(strides, offset))) {
    return op.emitOpError("expected a strided memref view");
  }
  if ((!ShapedType::isDynamic(offset) && offset < 0) ||
      llvm::any_of(strides, [](int64_t stride) {
        return !ShapedType::isDynamic(stride) && stride <= 0;
      })) {
    return op.emitOpError("expected nonnegative or dynamic offset and positive "
                          "or dynamic strides");
  }
  size_t rank = view.getRank();
  if (op.getStaticIndices().size() != rank) {
    return op->emitOpError()
           << "expected " << rank << " tile coordinate(s), but got "
           << op.getStaticIndices().size();
  }
  if (failed(verifyListOfOperandsOrIntegers(
          op, "indices", rank, op.getStaticIndices(), op.getIndices()))) {
    return failure();
  }
  for (auto [position, index] : llvm::enumerate(op.getMixedIndices())) {
    std::optional<int64_t> constant = getConstantIntValue(index);
    if (constant && *constant < 0) {
      return op->emitOpError() << "expected nonnegative tile coordinate #"
                               << position << ", but got " << *constant;
    }
  }
  if (rank == 1) {
    return success();
  }
  for (auto [dim, viewSize, tileSize, index] : llvm::enumerate(
           view.getShape(), tile.getShape(), op.getStaticIndices())) {
    if (viewSize == 1 && tileSize == 1 && index == 0) {
      return op->emitOpError()
             << "expected no degenerate dimensions, but dimension #" << dim
             << " has view extent 1, tile extent 1 and tile coordinate 0";
    }
  }
  return success();
}

SmallVector<OpFoldResult> LoadOp::getMixedIndices() {
  return getMixedValues(getStaticIndices(), getIndices(), getContext());
}

void LoadOp::build(OpBuilder &builder, OperationState &state, Type tile,
                   Value view, ArrayRef<OpFoldResult> indices,
                   IntegerAttr alignment, TilePaddingAttr padding,
                   bool allowTma) {
  auto [staticIndices, dynamicIndices] = decomposeMixedValues(indices);
  build(builder, state, tile, view, dynamicIndices,
        builder.getDenseI64ArrayAttr(staticIndices), alignment, padding,
        builder.getBoolAttr(allowTma));
}

SmallVector<OpFoldResult> StoreOp::getMixedIndices() {
  return getMixedValues(getStaticIndices(), getIndices(), getContext());
}

void StoreOp::build(OpBuilder &builder, OperationState &state, Value tile,
                    Value view, ArrayRef<OpFoldResult> indices,
                    IntegerAttr alignment, bool allowTma) {
  auto [staticIndices, dynamicIndices] = decomposeMixedValues(indices);
  build(builder, state, tile, view, dynamicIndices,
        builder.getDenseI64ArrayAttr(staticIndices), alignment,
        builder.getBoolAttr(allowTma));
}

LogicalResult LoadOp::verify() {
  auto tileType = cast<RankedTensorType>(getTile().getType());
  std::optional<TilePadding> padding = getPadding();
  if (padding && *padding != TilePadding::Zero &&
      !isa<FloatType>(tileType.getElementType())) {
    return emitOpError() << "padding " << stringifyTilePadding(*padding)
                         << " requires a floating-point element type, got "
                         << tileType.getElementType();
  }
  return verifyViewOperands(*this);
}

LogicalResult StoreOp::verify() { return verifyViewOperands(*this); }

LogicalResult GatherLoadOp::verify() {
  auto tileType = cast<RankedTensorType>(getTile().getType());
  if (cast<MemRefType>(getSource().getType()).getElementType() !=
      tileType.getElementType()) {
    return emitOpError("expects the source and the tile to have the same "
                       "element type");
  }
  if (getOffsets().getType().getShape() != tileType.getShape() ||
      (getMask() && getMask().getType().getShape() != tileType.getShape())) {
    return emitOpError("expects the offsets and the mask to have the shape of "
                       "the tile");
  }
  std::optional<TilePadding> padding = getPadding();
  if (padding && *padding != TilePadding::Zero &&
      !isa<FloatType>(tileType.getElementType())) {
    return emitOpError() << "padding " << stringifyTilePadding(*padding)
                         << " requires a floating-point element type, got "
                         << tileType.getElementType();
  }
  // Infinity and NaN padding must be values of the element type: an fp8 type
  // without infinities would turn infinity into another value.
  if (padding) {
    if (auto floatType = dyn_cast<FloatType>(tileType.getElementType())) {
      const llvm::fltSemantics &semantics = floatType.getFloatSemantics();
      bool infinity =
          *padding == TilePadding::PosInf || *padding == TilePadding::NegInf;
      if ((infinity && !llvm::APFloat::semanticsHasInf(semantics)) ||
          (*padding == TilePadding::NaN &&
           !llvm::APFloat::semanticsHasNaN(semantics))) {
        return emitOpError()
               << "padding " << stringifyTilePadding(*padding)
               << " is not a value of the element type " << floatType;
      }
    }
  }
  return success();
}

LogicalResult ScatterStoreOp::verify() {
  auto tileType = cast<RankedTensorType>(getTile().getType());
  if (cast<MemRefType>(getDest().getType()).getElementType() !=
      tileType.getElementType()) {
    return emitOpError("expects the destination and the tile to have the "
                       "same element type");
  }
  if (getOffsets().getType().getShape() != tileType.getShape() ||
      (getMask() && getMask().getType().getShape() != tileType.getShape())) {
    return emitOpError("expects the offsets and the mask to have the shape of "
                       "the tile");
  }
  return success();
}

void GraphOp::getAsmBlockArgumentNames(Region &region,
                                       OpAsmSetValueNameFn setNameFn) {
  // TODO: use an attribute on the graph to name the inputs.
  for (Value v : region.front().getArguments()) {
    setNameFn(v, "in");
  }
}

static LogicalResult verifyDenseGraphType(Operation *op, Type type,
                                          StringRef kind, unsigned index) {
  if (isa<RankedTensorType>(type) && !isTensorType(type)) {
    return op->emitOpError()
           << "expects " << kind << " #" << index
           << " to be a TensorIR ranked tensor, but got " << type;
  }
  return success();
}

LogicalResult GraphOp::verify() {
  for (auto [idx, type] : llvm::enumerate(getArgumentTypes())) {
    if (failed(verifyDenseGraphType(*this, type, "argument", idx))) {
      return failure();
    }
  }
  for (auto [idx, type] : llvm::enumerate(getResultTypes())) {
    if (failed(verifyDenseGraphType(*this, type, "result", idx))) {
      return failure();
    }
  }

  return success();
}

LogicalResult GraphOp::verifyRegions() {
  // The result types should match the return value types.
  ArrayRef<Type> resTys = getResultTypes();
  auto resVals = getResults();
  if (resTys.size() != resVals.size()) {
    return emitOpError() << "expects the # of ResultTypes should match the # "
                            "of return value type, but got "
                         << resTys.size() << " and " << resVals.size();
  }

  for (auto [idx, val] : llvm::enumerate(resVals)) {
    if (val.getType() != resTys[idx]) {
      return emitOpError() << "expects ResultTypes[" << idx
                           << "] should match return value type, but got "
                           << resTys[idx] << " and " << val.getType();
    }
  }
  return success();
}

LogicalResult
ScanSliceOp::inferReturnTypes(MLIRContext *context,
                              std::optional<Location> location, Adaptor adaptor,
                              SmallVectorImpl<Type> &inferredReturnTypes) {
  auto fail = [&](const Twine &message) {
    return emitOptionalError(location, message);
  };
  auto inputs = adaptor.getInputs();
  auto dimensions = adaptor.getScanDimensions();
  auto outputDimensions = adaptor.getOutputDimensions();
  if (inputs.size() < 2 || dimensions.size() + 1 != inputs.size()) {
    return fail("expects one carry and one scan dimension per scanned input");
  }
  auto carryType = dyn_cast<RankedTensorType>(inputs.front().getType());
  if (!carryType || !carryType.hasStaticShape()) {
    return fail("requires a static ranked carry tensor");
  }
  Region &region = adaptor.getBody();
  if (!region.hasOneBlock() || region.front().empty()) {
    return fail("expects a single body block with a yield terminator");
  }
  Block &body = region.front();
  if (body.getNumArguments() != inputs.size() ||
      body.getArgument(0).getType() != carryType) {
    return fail("body arguments must match the carry and sliced inputs");
  }
  int64_t extent = -1;
  for (auto [index, input] : llvm::enumerate(inputs.drop_front())) {
    auto type = dyn_cast<RankedTensorType>(input.getType());
    int64_t dimension = dimensions[index];
    if (!type || !type.hasStaticShape() || dimension < 0 ||
        dimension >= type.getRank()) {
      return fail(
          "scan dimension is out of range or input shape is not static");
    }
    int64_t inputExtent = type.getDimSize(dimension);
    if (inputExtent <= 0 || (extent != -1 && inputExtent != extent)) {
      return fail("requires equal positive scan extents for all inputs");
    }
    extent = inputExtent;
    SmallVector<int64_t> shape(type.getShape());
    shape.erase(shape.begin() + dimension);
    auto sliceType = RankedTensorType::get(shape, type.getElementType());
    if (failed(getScanSliceInputAxes(carryType.getShape(), shape))) {
      return fail(
          "scan_slice input non-unit dimensions must match a prefix of the "
          "non-unit carry dimensions");
    }
    if (body.getArgument(index + 1).getType() != sliceType) {
      return fail("body scanned argument must have the sliced input type");
    }
  }
  auto yield = dyn_cast<YieldOp>(body.getTerminator());
  if (!yield || yield.getNumOperands() != outputDimensions.size() + 1) {
    return fail(
        "body must yield the next carry and one value per scan_slice output");
  }
  if (yield.getOperand(0).getType() != carryType) {
    return fail("body must yield a carry matching the input carry");
  }
  inferredReturnTypes.push_back(carryType);
  for (auto [value, dimension] :
       llvm::zip_equal(yield.getOperands().drop_front(), outputDimensions)) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type || type.getRank() != carryType.getRank()) {
      return fail("scan_slice output values must have the carry rank");
    }
    if (dimension < 0 || dimension > type.getRank()) {
      return fail("scan_slice output dimension is out of range");
    }
    for (auto [size, carrySize] :
         llvm::zip_equal(type.getShape(), carryType.getShape())) {
      if (size != 1 && size != carrySize) {
        return fail("scan_slice output dimensions must match carry dimensions "
                    "or be one");
      }
    }
    SmallVector<int64_t> shape(type.getShape());
    shape.insert(shape.begin() + dimension, extent);
    inferredReturnTypes.push_back(
        RankedTensorType::get(shape, type.getElementType()));
  }
  return success();
}

LogicalResult ScanSliceOp::verify() {
  // Keep op verification local; boundary input and store provenance are
  // lowering preconditions checked during normalization and grid formation.
  if (getOperation()->getParentOfType<ScanSliceOp>()) {
    return emitOpError("nested scans are not supported");
  }
  return success();
}

BlockArgument ScanSliceOp::getBlockArgumentForOperand(OpOperand &operand) {
  assert(operand.getOwner() == getOperation() &&
         "expected a scan_slice operand");
  return getBody().front().getArgument(operand.getOperandNumber());
}

BlockArgument ScanSliceOp::getBlockArgumentForResult(OpResult result) {
  assert(result.getOwner() == getOperation() && "expected a scan_slice result");
  return result.getResultNumber() == 0 ? getBody().front().getArgument(0)
                                       : BlockArgument{};
}

OpResult ScanSliceOp::getResultForOperand(OpOperand &operand) {
  assert(operand.getOwner() == getOperation() &&
         "expected a scan_slice operand");
  return operand.getOperandNumber() == 0 ? cast<OpResult>(getResult(0))
                                         : OpResult{};
}

YieldOp ScanSliceOp::getBodyTerminator() {
  return cast<YieldOp>(getBody().front().getTerminator());
}

int64_t ScanSliceOp::getScanExtent() {
  if (getInputs().size() < 2 || getScanDimensions().empty()) {
    return ShapedType::kDynamic;
  }
  auto type = dyn_cast<RankedTensorType>(getInputs()[1].getType());
  int64_t axis = getScanDimensions()[0];
  return type && axis >= 0 && axis < type.getRank() ? type.getDimSize(axis)
                                                    : ShapedType::kDynamic;
}

OperandRange ScanSliceOp::getEntrySuccessorOperands(RegionSuccessor successor) {
  return getInputs().take_front(1);
}

ValueRange ScanSliceOp::getSuccessorInputs(RegionSuccessor successor) {
  if (successor.getSuccessor() == nullptr) {
    return getResults().take_front(1);
  }
  // The remaining arguments are produced slices, not forwarded input tensors.
  return getBody().front().getArguments().take_front(
      std::min<unsigned>(1, getBody().front().getNumArguments()));
}

/// LLVM versions differ in how a successor returning to the parent is created.
/// Keep both expressions dependent so only the supported API is instantiated.
template <typename Successor = RegionSuccessor>
static Successor getParentSuccessor(Operation *parent) {
  if constexpr (std::is_constructible_v<Successor, Operation *>) {
    return Successor(parent);
  } else {
    return Successor::parent();
  }
}

void ScanSliceOp::getSuccessorRegions(
    RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions) {
  if (point.isParent()) {
    regions.emplace_back(&getBody());
    return;
  }
  // A singleton scan_slice cannot take the backedge. Larger scans may either repeat
  // or exit depending on the implicit iteration index.
  if (getScanExtent() > 1) {
    regions.emplace_back(&getBody());
  }
  regions.emplace_back(getParentSuccessor(getOperation()));
}

void ScanSliceOp::getRegionInvocationBounds(
    ArrayRef<Attribute> operands, SmallVectorImpl<InvocationBounds> &bounds) {
  int64_t extent = getScanExtent();
  if (extent < 0 ||
      static_cast<uint64_t>(extent) > std::numeric_limits<unsigned>::max()) {
    bounds.push_back(InvocationBounds::getUnknown());
    return;
  }
  bounds.emplace_back(extent, extent);
}

OperandRange ComputeOp::getEntrySuccessorOperands(RegionSuccessor successor) {
  return getInputs();
}

ValueRange ComputeOp::getSuccessorInputs(RegionSuccessor successor) {
  if (successor.getSuccessor() == nullptr) {
    return getResults();
  }
  return getBody().front().getArguments();
}

void ComputeOp::getSuccessorRegions(RegionBranchPoint point,
                                    SmallVectorImpl<RegionSuccessor> &regions) {
  if (point.isParent()) {
    regions.emplace_back(&getBody());
    return;
  }
  regions.emplace_back(getParentSuccessor(getOperation()));
}

void ComputeOp::getRegionInvocationBounds(
    ArrayRef<Attribute> operands, SmallVectorImpl<InvocationBounds> &bounds) {
  bounds.emplace_back(1, 1);
}

LogicalResult ComputeOp::verifyRegions() {
  // Results that do not stream from scan_slice share the iteration space up to
  // projected unit dimensions.
  auto yield = cast<YieldOp>(getBody().front().getTerminator());
  std::optional<SmallVector<int64_t>> shape;
  for (Value value : yield.getResult()) {
    auto result = dyn_cast<OpResult>(value);
    if (result && isa<ScanSliceOp>(result.getOwner()) &&
        result.getResultNumber() > 0) {
      continue;
    }
    ArrayRef<int64_t> resultShape =
        cast<RankedTensorType>(value.getType()).getShape();
    if (!shape) {
      shape.emplace(resultShape);
      continue;
    }
    if (resultShape.size() != shape->size()) {
      return emitOpError("expects non-streaming results to share the "
                         "iteration space up to projected unit dimensions");
    }
    for (auto [extent, resultExtent] : llvm::zip_equal(*shape, resultShape)) {
      if (extent == 1) {
        extent = resultExtent;
      } else if (resultExtent != extent && resultExtent != 1) {
        return emitOpError("expects non-streaming results to share the "
                           "iteration space up to projected unit dimensions");
      }
    }
  }
  return success();
}

MutableOperandRange
YieldOp::getMutableSuccessorOperands(RegionSuccessor successor) {
  if (isa<ScanSliceOp>((*this)->getParentOp())) {
    return MutableOperandRange(getOperation(), 0,
                               std::min<unsigned>(1, getNumOperands()));
  }
  return MutableOperandRange(getOperation());
}

void YieldOp::getSuccessorRegions(ArrayRef<Attribute> operands,
                                  SmallVectorImpl<RegionSuccessor> &regions) {
  if (auto parent = dyn_cast<RegionBranchOpInterface>((*this)->getParentOp())) {
    parent.getSuccessorRegions(RegionBranchPoint(*this), regions);
    return;
  }
  regions.emplace_back(getParentSuccessor((*this)->getParentOp()));
}

void ScanSliceOp::build(
    OpBuilder &builder, OperationState &state, ValueRange inputs,
    ArrayRef<int64_t> scanDimensions, ArrayRef<int64_t> outputDimensions,
    function_ref<void(OpBuilder &, Location, Block::BlockArgListType)>
        bodyBuilder,
    bool reverse) {
  assert(inputs.size() >= 2 && scanDimensions.size() + 1 == inputs.size() &&
         "expected carry and one dimension per scanned input");
  state.addOperands(inputs);
  auto &properties = state.getOrAddProperties<Properties>();
  properties.scan_dimensions = builder.getDenseI64ArrayAttr(scanDimensions);
  properties.output_dimensions = builder.getDenseI64ArrayAttr(outputDimensions);
  properties.reverse = builder.getBoolAttr(reverse);
  Region *region = state.addRegion();
  auto *body = new Block;
  region->push_back(body);
  body->addArgument(inputs.front().getType(), state.location);
  for (auto [input, dimension] :
       llvm::zip_equal(inputs.drop_front(), scanDimensions)) {
    auto type = cast<RankedTensorType>(input.getType());
    assert(dimension >= 0 && dimension < type.getRank() && "invalid scan axis");
    SmallVector<int64_t> shape(type.getShape());
    shape.erase(shape.begin() + dimension);
    body->addArgument(RankedTensorType::get(shape, type.getElementType()),
                      state.location);
  }
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(body);
  bodyBuilder(builder, state.location, body->getArguments());
  SmallVector<Type> types;
  if (failed(
          inferReturnTypes(builder.getContext(), state.location, inputs,
                           state.attributes.getDictionary(builder.getContext()),
                           state.getRawProperties(), state.regions, types))) {
    llvm::report_fatal_error("invalid scan_slice body constructed by callback");
  }
  state.addTypes(types);
}

LayoutSourceAttrInterface ScanSliceOp::inferResultLayout(
    ArrayRef<LayoutSourceAttrInterface> inputLayouts) {
  if (inputLayouts.size() != getInputs().size()) {
    return nullptr;
  }

  LayoutSourceAttrInterface carry = inputLayouts.front();
  if (!carry) {
    return nullptr;
  }
  auto carryType = cast<TensorType>(getInputs().front().getType());
  ArrayRef<int64_t> carryShape = carryType.getShape();
  if (carry.getShape() != carryShape) {
    carry = carry.reshape(carryShape);
    if (!carry) {
      return nullptr;
    }
  }

  SmallVector<Attribute> scanSliceInputs;
  scanSliceInputs.reserve(getInputs().size() - 1);
  for (auto [input, layout, scanDimension] :
       llvm::zip_equal(getInputs().drop_front(), inputLayouts.drop_front(),
                       getScanDimensions())) {
    auto tensorSource = dyn_cast<TensorSourceAttr>(layout);
    if (!tensorSource || tensorSource.getTensorId() < 0) {
      return nullptr;
    }
    auto inputType = cast<TensorType>(input.getType());
    tcg::Layout inputLayout = tensorSource.getCuteLayout();
    if (tcg::rank(inputLayout) != static_cast<size_t>(inputType.getRank()) ||
        !tcg::is_static(inputLayout)) {
      return nullptr;
    }

    SmallVector<int64_t> sliceShape(inputType.getShape());
    sliceShape.erase(sliceShape.begin() + scanDimension);
    SmallVector<int64_t> sliceStrides;
    sliceStrides.reserve(inputType.getRank() - 1);
    for (size_t dimension = 0; dimension < tcg::rank(inputLayout);
         ++dimension) {
      auto stride = tcg::get(inputLayout.stride(), dimension);
      if (static_cast<int64_t>(dimension) != scanDimension) {
        sliceStrides.push_back(stride.as_int());
      }
    }
    int64_t scanStride = tcg::get(inputLayout.stride(), scanDimension).as_int();

    tcg::Stride sliceStride;
    for (int64_t stride : sliceStrides) {
      sliceStride.append(stride);
    }
    tcg::Layout sliceLayout(tcg::Shape(sliceShape), sliceStride);
    auto sliceSource = TensorSourceAttr::get(
        getContext(), tensorSource.getTensorId(), tensorSource.getOffset(),
        sliceLayout.toString(), /*dynamicValueMapping=*/{});

    scanSliceInputs.push_back(ScanSliceInputAttr::get(
        getContext(), sliceSource, scanDimension,
        inputType.getDimSize(scanDimension), scanStride));
  }

  auto outputDimensions =
      DenseI64ArrayAttr::get(getContext(), getOutputDimensions());
  return ScanSliceSourceAttr::get(
      getContext(), carry, outputDimensions,
      ArrayAttr::get(getContext(), scanSliceInputs));
}

void GraphOp::print(OpAsmPrinter &p) {
  // Dispatch to the FunctionOpInterface provided utility method that prints the
  // function operation.
  mlir::function_interface_impl::printFunctionOp(
      p, *this, /*isVariadic=*/false, getFunctionTypeAttrName(),
      getArgAttrsAttrName(), getResAttrsAttrName());
}

ParseResult GraphOp::parse(OpAsmParser &parser, OperationState &result) {
  // Dispatch to the FunctionOpInterface provided utility method that parses the
  // function operation.
  auto buildFuncType =
      [](mlir::Builder &builder, llvm::ArrayRef<mlir::Type> argTypes,
         llvm::ArrayRef<mlir::Type> results,
         mlir::function_interface_impl::VariadicFlag,
         std::string &) { return builder.getFunctionType(argTypes, results); };

  return mlir::function_interface_impl::parseFunctionOp(
      parser, result, /*allowVariadic=*/false,
      getFunctionTypeAttrName(result.name), buildFuncType,
      getArgAttrsAttrName(result.name), getResAttrsAttrName(result.name));
}

static ParseResult parseReductionBody(OpAsmParser &parser, Region &body) {
  SmallVector<OpAsmParser::Argument> arguments;
  if (failed(parser.parseArgumentList(arguments, OpAsmParser::Delimiter::Paren,
                                      /*allowType=*/true))) {
    return failure();
  }
  return parser.parseRegion(body, arguments);
}

static void printReductionBody(OpAsmPrinter &printer, Operation *,
                               Region &body) {
  printer << "(";
  llvm::interleaveComma(body.getArguments(), printer, [&](BlockArgument arg) {
    printer.printRegionArgument(arg);
  });
  printer << ") ";
  printer.printRegion(body, /*printEntryBlockArgs=*/false);
}

/// Checks that `dimensions` are unique and in range for a tensor of `rank`.
/// The returned bitvector is indexed by input dimension.
static FailureOr<llvm::SmallBitVector>
verifyReductionDimensions(Operation *op, int64_t rank,
                          ArrayRef<int32_t> dimensions) {
  llvm::SmallBitVector reducedDimensions(static_cast<unsigned>(rank));
  for (int32_t dimension : dimensions) {
    if (dimension < 0 || static_cast<int64_t>(dimension) >= rank) {
      return op->emitOpError() << "reduction dimension " << dimension
                               << " is out of bounds for tensor rank " << rank;
    }
    if (reducedDimensions.test(dimension)) {
      return op->emitOpError()
             << "reduction dimension " << dimension << " is duplicated";
    }
    reducedDimensions.set(dimension);
  }
  return reducedDimensions;
}

/// Verifies that `outputType` keeps every reduced dimension at static extent 1
/// or drops every reduced dimension. Non-reduced extents come from
/// `inputShape`.
static LogicalResult
verifyReductionResultShape(Operation *op, ArrayRef<int64_t> inputShape,
                           RankedTensorType outputType,
                           const llvm::SmallBitVector &reducedDimensions) {
  int64_t inputRank = inputShape.size();
  int64_t outputRank = outputType.getRank();
  int64_t droppedRank =
      inputRank - static_cast<int64_t>(reducedDimensions.count());
  bool dropsReducedDimensions = outputRank == droppedRank;
  if (outputRank != inputRank && !dropsReducedDimensions) {
    return op->emitOpError()
           << "expects output rank to be " << inputRank
           << " when retaining reduced dimensions or " << droppedRank
           << " when dropping them, but got " << outputRank;
  }

  int64_t outputDimension = 0;
  for (int64_t inputDimension = 0; inputDimension < inputRank;
       ++inputDimension) {
    bool isReduced =
        reducedDimensions.test(static_cast<unsigned>(inputDimension));
    if (dropsReducedDimensions && isReduced) {
      continue;
    }
    int64_t expected = isReduced ? 1 : inputShape[inputDimension];
    int64_t actual = outputType.getDimSize(outputDimension);
    if (actual != expected) {
      if (ShapedType::isDynamic(expected)) {
        return op->emitOpError()
               << "expects output dimension " << outputDimension
               << " to remain dynamic because the corresponding input "
                  "dimension is dynamic, but got "
               << outputType;
      }
      return op->emitOpError()
             << "expects output dimension " << outputDimension << " to be "
             << expected << ", but got " << actual;
    }
    ++outputDimension;
  }
  return success();
}

static bool reductionDropsDimensions(int64_t inputRank, int64_t outputRank,
                                     ArrayRef<int32_t> dimensions) {
  return outputRank == inputRank - static_cast<int64_t>(dimensions.size());
}

bool ReduceOp::dropsReducedDimensions() {
  return reductionDropsDimensions(getInput().getType().getRank(),
                                  getOutput().getType().getRank(),
                                  getDimensions());
}

/// Recover graph labels for local loops, retaining canonical labels for loops
/// omitted by the tensor map, such as reduction loops absent from the result.
static AffineMap inferLoopIterSpaceMap(AffineMap indexingMap,
                                       AffineMap tensorMap) {
  if (indexingMap.getNumResults() != tensorMap.getNumResults() ||
      indexingMap.getNumDims() > tensorMap.getNumDims()) {
    return {};
  }
  SmallVector<AffineExpr> loops;
  unsigned offset = tensorMap.getNumDims() - indexingMap.getNumDims();
  for (unsigned loop = 0; loop < indexingMap.getNumDims(); ++loop) {
    loops.push_back(getAffineDimExpr(offset + loop, indexingMap.getContext()));
  }
  for (auto [coordinate, expr] : llvm::enumerate(indexingMap.getResults())) {
    loops[cast<AffineDimExpr>(expr).getPosition()] =
        tensorMap.getResult(coordinate);
  }
  AffineMap loopMap =
      AffineMap::get(tensorMap.getNumDims(), tensorMap.getNumSymbols(), loops,
                     tensorMap.getContext());
  return loopMap.isProjectedPermutation() ? loopMap : AffineMap();
}

AffineMap ReduceOp::computeCanonicalOutputIterSpaceMap(
    std::optional<unsigned> iterSpaceRank) {
  unsigned inputRank = getInput().getType().getRank();
  unsigned numIterSpaceDims = iterSpaceRank.value_or(inputRank);
  if (numIterSpaceDims != inputRank) {
    return {};
  }

  return dropsReducedDimensions()
             ? getResultIndexingMaps().front()
             : AffineMap::getMultiDimIdentityMap(inputRank, getContext());
}

AffineMap ReduceOp::inferInputFromOutputIterSpaceMap(unsigned inputIndex) {
  assert(inputIndex == 0 && "invalid ReduceOp input index");
  AffineMap outputMap = getOutputIterSpaceMap();
  if (!outputMap || !dropsReducedDimensions()) {
    return outputMap;
  }

  unsigned inputRank = getInput().getType().getRank();
  if (outputMap.getNumDims() != inputRank) {
    return {};
  }
  return inferLoopIterSpaceMap(getResultIndexingMaps().front(), outputMap);
}

AffineMap ReduceOp::inferOutputFromInputIterSpaceMaps() {
  AffineMap inputMap = getInputIterSpaceMap(0);
  if (!inputMap || !dropsReducedDimensions()) {
    return inputMap;
  }

  AffineMap resultMap = getResultIndexingMaps().front();
  if (inputMap.getNumResults() != resultMap.getNumDims()) {
    return {};
  }
  return resultMap.compose(inputMap);
}

bool ReduceUDOp::dropsReducedDimensions() {
  auto inputType = cast<RankedTensorType>(getOperand(0).getType());
  auto outputType = cast<RankedTensorType>(getResult(0).getType());
  return reductionDropsDimensions(inputType.getRank(), outputType.getRank(),
                                  getDimensions());
}

/// One loop per input dimension; `reductionDims` are reduction loops and the
/// others are parallel loops.
static SmallVector<utils::IteratorType>
getIteratorTypes(int64_t inputRank, ArrayRef<int32_t> reductionDims = {}) {
  SmallVector<utils::IteratorType> iteratorTypes(inputRank,
                                                 utils::IteratorType::parallel);
  for (int32_t dimension : reductionDims) {
    iteratorTypes[dimension] = utils::IteratorType::reduction;
  }
  return iteratorTypes;
}

/// Identity indexing maps over `inputRank` loops for every operand of `op`.
static SmallVector<AffineMap> getIdentityIndexingMaps(Operation *op,
                                                      int64_t inputRank) {
  return SmallVector<AffineMap>(
      op->getNumOperands(),
      AffineMap::getMultiDimIdentityMap(inputRank, op->getContext()));
}

SmallVector<utils::IteratorType> ReduceOp::getLoopIteratorTypes() {
  return getIteratorTypes(getInput().getType().getRank(), getDimensions());
}

static SmallVector<AffineMap>
getReductionResultMaps(IterationDomainOpInterface domain,
                       bool dropsDimensions) {
  auto iterators = domain.getLoopIteratorTypes();
  SmallVector<AffineExpr> results;
  for (auto [loop, iterator] : llvm::enumerate(iterators)) {
    if (iterator == utils::IteratorType::parallel) {
      results.push_back(getAffineDimExpr(loop, domain.getContext()));
    } else if (!dropsDimensions) {
      results.push_back(getAffineConstantExpr(0, domain.getContext()));
    }
  }
  AffineMap resultMap =
      AffineMap::get(iterators.size(), 0, results, domain.getContext());
  return SmallVector<AffineMap>(domain->getNumResults(), resultMap);
}

SmallVector<AffineMap> ReduceOp::getResultIndexingMaps() {
  return getReductionResultMaps(*this, dropsReducedDimensions());
}

SmallVector<AffineMap> ReduceOp::getOperandIndexingMaps() {
  return getIdentityIndexingMaps(*this, getInput().getType().getRank());
}

SmallVector<utils::IteratorType> ReduceUDOp::getLoopIteratorTypes() {
  auto inputType = cast<RankedTensorType>(getOperand(0).getType());
  return getIteratorTypes(inputType.getRank(), getDimensions());
}

SmallVector<AffineMap> ReduceUDOp::getResultIndexingMaps() {
  return getReductionResultMaps(*this, dropsReducedDimensions());
}

SmallVector<AffineMap> ReduceUDOp::getOperandIndexingMaps() {
  return getIdentityIndexingMaps(
      *this, cast<RankedTensorType>(getOperand(0).getType()).getRank());
}

Type ReduceOp::getEffectiveComputeType() {
  if (auto type = getComputeType()) {
    return *type;
  }
  Type elementType = getInput().getType().getElementType();
  switch (getReductionMode()) {
  case ReductionMode::min:
  case ReductionMode::max:
  case ReductionMode::amax:
    return elementType;
  default:
    return getComputeElementType(elementType);
  }
}

bool ReduceOp::isPrimitiveReduction() {
  switch (getReductionMode()) {
  case ReductionMode::add:
  case ReductionMode::mul:
  case ReductionMode::max:
  case ReductionMode::min:
    return true;
  default:
    return false;
  }
}

Type mlir::nv_tensor_ir::getEvaluationElementType(Operation *op) {
  Builder builder(op->getContext());
  if (auto reduce = dyn_cast<ReduceOp>(op)) {
    Type computeType = reduce.getEffectiveComputeType();
    return isa<Float8E4M3FNType, Float8E5M2Type>(computeType)
               ? builder.getF16Type()
               : computeType;
  }
  Type elementType = getElementTypeOrSelf(op->getOperand(0).getType());
  if (op->hasTrait<OpTrait::nv_tensor_ir::EvaluatesInComputeType>()) {
    return getComputeElementType(elementType);
  }
  if (!isa<Float8E4M3FNType, Float8E5M2Type>(elementType) ||
      isa<ConvertOp, ShapeCastOp>(op)) {
    return elementType;
  }
  return isa<CmpOp, MinOp, MaxOp, ReluFwdOp, ReluBwdOp>(op)
             ? builder.getF16Type()
             : builder.getF32Type();
}

LogicalResult ReduceOp::verify() {
  auto inputType = getInput().getType();
  Type inputElementType = inputType.getElementType();
  Type outputElementType = getOutput().getType().getElementType();
  if (getComputeTypeAttr() && (!isa<FloatType>(inputElementType) ||
                               !isa<FloatType>(outputElementType))) {
    return emitOpError("compute_type requires floating-point input and result");
  }
  if (inputElementType != outputElementType &&
      (!isa<FloatType>(inputElementType) ||
       !isa<FloatType>(outputElementType))) {
    return emitOpError("integer reductions require matching input and result "
                       "element types");
  }
  FailureOr<llvm::SmallBitVector> reducedDimensions = verifyReductionDimensions(
      getOperation(), inputType.getRank(), getDimensions());
  if (failed(reducedDimensions)) {
    return failure();
  }
  return verifyReductionResultShape(getOperation(), inputType.getShape(),
                                    getOutput().getType(), *reducedDimensions);
}

LogicalResult ReduceUDOp::verify() {
  // AtLeastNOperands cannot be combined with the VariadicOperands trait
  // generated by ODS, because both provide the same multi-operand API.
  if (getNumOperands() == 0) {
    return emitOpError("requires at least one input");
  }

  // For ReduceUDOp, we expect the same number of inputs and outputs
  if (getNumOperands() != getNumResults()) {
    return emitOpError()
           << "expects number of operands to match number of results, but got "
           << getNumOperands() << " operands and " << getNumResults()
           << " results";
  }

  // Check that identity size matches the number of results
  auto identityAttr = getIdentityAttr();
  if (identityAttr.size() != getNumResults()) {
    return emitOpError() << "expects number of identities to match number of "
                            "results, but got "
                         << identityAttr.size() << " identities and "
                         << getNumResults() << " results";
  }

  auto firstInputType = cast<RankedTensorType>(getInputs().front().getType());
  SmallVector<int64_t> mergedInputShape(firstInputType.getShape());

  // Equal-merge all operand dimensions before checking results, so a static
  // operand can refine a corresponding dynamic operand dimension.
  for (auto [i, input] : llvm::enumerate(getInputs().drop_front())) {
    auto inputType = cast<RankedTensorType>(input.getType());
    if (inputType.getRank() != firstInputType.getRank()) {
      return emitOpError() << "expects all inputs to have the same rank, but "
                           << "input 0 has type " << firstInputType
                           << " and input " << i + 1 << " has type "
                           << inputType;
    }
    for (int64_t dim = 0; dim < inputType.getRank(); ++dim) {
      FailureOr<int64_t> merged = mergeEqualDimensions(
          mergedInputShape[dim], inputType.getDimSize(dim));
      if (failed(merged)) {
        return emitOpError()
               << "expects all input dimensions to merge, but input 0 has "
                  "type "
               << firstInputType << " and input " << i + 1 << " has type "
               << inputType;
      }
      mergedInputShape[dim] = *merged;
    }
  }

  FailureOr<llvm::SmallBitVector> reducedDimensions = verifyReductionDimensions(
      getOperation(), firstInputType.getRank(), getDimensions());
  if (failed(reducedDimensions)) {
    return failure();
  }

  // Shape verification admits only the fully retained rank or the fully
  // dropped rank, so equal result ranks are the same convention.
  int64_t canonicalRank =
      cast<RankedTensorType>(getResult(0).getType()).getRank();
  for (auto [i, result] : llvm::enumerate(getResults())) {
    auto outputType = cast<RankedTensorType>(result.getType());
    if (failed(verifyReductionResultShape(getOperation(), mergedInputShape,
                                          outputType, *reducedDimensions))) {
      return failure();
    }
    if (outputType.getRank() != canonicalRank) {
      return emitOpError(
          "expects all results to use the same reduced-dimension convention");
    }

    // Check that identity type matches the result element type
    auto identityType = cast<TypedAttr>(identityAttr.getValue()[i]).getType();
    auto resultElementType = outputType.getElementType();

    if (identityType != resultElementType) {
      return emitOpError()
             << "expects identity type to match result element type for index "
             << i << ", but got identity type: " << identityType
             << " and result element type: " << resultElementType;
    }
  }

  return success();
}

LogicalResult ReduceUDOp::verifyRegions() {
  Block &bodyBlock = getBody().front();
  auto bodyBlockArgs = bodyBlock.getArguments();
  auto bodyBlockYields = bodyBlock.getTerminator()->getOperands();

  // The body has N left-hand arguments followed by N right-hand arguments and
  // yields N combined values.
  size_t expectedNumArgs = 2 * getNumResults();
  if (bodyBlockArgs.size() != expectedNumArgs) {
    return emitOpError() << "expects body region to have exactly "
                         << expectedNumArgs
                         << " arguments (lhs_i, rhs_i), but got "
                         << bodyBlockArgs.size() << " arguments";
  }

  if (bodyBlockYields.size() != getNumResults()) {
    return emitOpError() << "expects body region to yield exactly "
                         << getNumResults() << " values, but got "
                         << bodyBlockYields.size() << " values";
  }

  auto identityAttr = getIdentityAttr();
  for (size_t i = 0; i < getNumResults(); ++i) {
    Type identityType = cast<TypedAttr>(identityAttr.getValue()[i]).getType();

    // Check that the block argument types in pair (lhs_i, rhs_i) match the
    // identity type.
    // Convert signed/unsigned integer types to signless integer types.
    auto argTypeLhs = bodyBlockArgs[i].getType();
    auto argTypeRhs = bodyBlockArgs[i + getNumOperands()].getType();
    auto yieldType = bodyBlockYields[i].getType();

    Type convertedIdentityType = identityType;
    if (identityType.isSignedInteger() || identityType.isUnsignedInteger()) {
      convertedIdentityType =
          IntegerType::get(getContext(), identityType.getIntOrFloatBitWidth());
    }

    if (argTypeLhs != convertedIdentityType) {
      return emitOpError() << "expects block argument " << i
                           << " type to match identity type, but got argument "
                              "type: "
                           << argTypeLhs
                           << " and identity type: " << convertedIdentityType;
    }
    if (argTypeRhs != convertedIdentityType) {
      return emitOpError()
             << "expects block argument " << i + getNumOperands()
             << " type to match identity type, but got argument type: "
             << argTypeRhs << " and identity type: " << convertedIdentityType;
    }

    if (yieldType != convertedIdentityType) {
      return emitOpError()
             << "expects yield operand " << i
             << " type to match identity type, but got yield type: "
             << yieldType << " and identity type: " << convertedIdentityType;
    }
  }

  return success();
}

namespace {

tcg::Layout createReductionView(ArrayRef<int32_t> dimensions,
                                ArrayRef<int64_t> shape,
                                bool dropsReducedDimensions) {
  // Build CuTe layout view of the underlying source.
  tcg::Shape cgShape(shape);
  tcg::Layout flat(cgShape);

  // Replace contracting dimensions with unit dimensions.
  std::vector<tcg::Layout> parts;
  for (size_t i = 0, n = tcg::rank(flat); i < n; ++i) {
    if (llvm::find(dimensions, i) == dimensions.end()) {
      parts.push_back(tcg::get(flat, i));
    } else if (!dropsReducedDimensions) {
      parts.emplace_back(1, 0);
    }
  }

  // Add contracting dimension as the last part.
  std::vector<tcg::Layout> last;
  for (size_t i : dimensions) {
    last.push_back(tcg::get(flat, i));
  }
  parts.push_back(tcg::make_layout(last));

  return tcg::make_layout(parts);
}

} // namespace

LayoutSourceAttrInterface
ReduceOp::inferResultLayout(ArrayRef<LayoutSourceAttrInterface> inputLayouts) {
  assert(inputLayouts.size() == 1 && "expects one input layout");
  SmallVector<int64_t> shape = inputLayouts[0].getShape();
  auto view =
      createReductionView(getDimensions(), shape, dropsReducedDimensions());
  return ReductionSourceAttr::getChecked(
      [&] { return emitOpError("cannot infer reduction layout: "); },
      getContext(), StringRef(view.toString()), inputLayouts[0]);
}

LayoutSourceAttrInterface ReduceUDOp::inferResultLayout(
    ArrayRef<LayoutSourceAttrInterface> inputLayouts) {
  assert(inputLayouts.size() == getNumOperands() &&
         "expects one input layout for each operand");
  LayoutSourceAttrInterface underlying = inputLayouts[0];
  if (inputLayouts.size() > 1) {
    underlying = CompositeSourceAttr::getChecked(
        [&] { return emitOpError("cannot infer reduction layout: "); },
        getContext(), inputLayouts);
    if (!underlying) {
      return nullptr;
    }
  }
  SmallVector<int64_t> shape = underlying.getShape();
  auto view =
      createReductionView(getDimensions(), shape, dropsReducedDimensions());
  return ReductionSourceAttr::getChecked(
      [&] { return emitOpError("cannot infer reduction layout: "); },
      getContext(), StringRef(view.toString()), underlying);
}

void ConvertOp::build(OpBuilder &builder, OperationState &result, Value operand,
                      Type resultElementTy) {
  auto rankedTy = cast<RankedTensorType>(operand.getType());
  auto resultTy = RankedTensorType::get(rankedTy.getShape(), resultElementTy,
                                        rankedTy.getEncoding());
  build(builder, result, resultTy, operand);
}

LogicalResult ConstantOp::inferReturnTypes(
    MLIRContext *context, ::std::optional<Location> location,
    ConstantOp::Adaptor adaptor,
    ::llvm::SmallVectorImpl<Type> &inferredReturnTypes) {
  // InferTypeOpAdaptor generates the long-form interface wrapper.
  auto attrType = dyn_cast<TypedAttr>(adaptor.getValueAttr()).getType();

  inferredReturnTypes.push_back(attrType);

  return success();
}

LogicalResult DimOp::verify() {
  int64_t dimension = getIndex();
  if (dimension < 0 || dimension >= getInput().getType().getRank()) {
    return emitOpError() << "dimension " << dimension
                         << " is out of bounds for tensor rank "
                         << getInput().getType().getRank();
  }
  return success();
}

void DimOp::populateBoundsForIndexValue(Value value,
                                        ValueBoundsConstraintSet &cstr) {
  assert(value == getSize() && "expected the dim result");
  (void)value;
  cstr.bound(getSize()) == cstr.getExpr(getInput(), getIndex());
}

SmallVector<OpFoldResult> AssumeShapeOp::getMixedSizes() {
  return getMixedValues(getStaticSizes(), getDynamicSizes(), getContext());
}

LogicalResult AssumeShapeOp::verify() {
  RankedTensorType type = getInput().getType();
  if (getStaticSizes().size() != static_cast<size_t>(type.getRank())) {
    return emitOpError() << "expected " << type.getRank()
                         << " extent(s), but got " << getStaticSizes().size();
  }
  if (failed(verifyListOfOperandsOrIntegers(*this, "sizes", type.getRank(),
                                            getStaticSizes(),
                                            getDynamicSizes()))) {
    return failure();
  }
  for (auto [dimension, size] : llvm::enumerate(getMixedSizes())) {
    std::optional<int64_t> constant = getConstantIntValue(size);
    if (!constant) {
      continue;
    }
    if (*constant < 0) {
      return emitOpError() << "expected nonnegative extent #" << dimension
                           << ", but got " << *constant;
    }
    if (!type.isDynamicDim(dimension) &&
        type.getDimSize(dimension) != *constant) {
      return emitOpError() << "extent #" << dimension << " is " << *constant
                           << " but the tensor type requires "
                           << type.getDimSize(dimension);
    }
  }
  return success();
}

LogicalResult BitcastOp::verify() {
  // The shapes are equal by the op's traits. The element types are floating
  // point or integer types by the type constraints.
  unsigned srcWidth =
      getSrc().getType().getElementType().getIntOrFloatBitWidth();
  unsigned resultWidth =
      getResult().getType().getElementType().getIntOrFloatBitWidth();
  if (srcWidth != resultWidth) {
    return emitOpError() << "expects the source and result element types to "
                            "have the same bit width, but got "
                         << srcWidth << " and " << resultWidth;
  }
  return success();
}

LogicalResult ReshapeOp::verify() {
  auto inputType = getInput().getType();
  auto outputType = getOutput().getType();

  // Verify shapes have the same number of elements (if both are static)
  if (inputType.hasStaticShape() && outputType.hasStaticShape()) {
    int64_t inputElements = inputType.getNumElements();
    int64_t outputElements = outputType.getNumElements();

    if (inputElements != outputElements) {
      return emitOpError() << "requires input and output to have the same "
                              "number of elements, "
                           << "but got " << inputElements
                           << " elements in input and " << outputElements
                           << " elements in output";
    }
  }

  return success();
}

LayoutSourceAttrInterface
ReshapeOp::inferResultLayout(ArrayRef<LayoutSourceAttrInterface> inputLayouts) {
  // Layout propagation sees reshapes as tensor.collapse_shape and
  // tensor.expand_shape. A reshape that reaches it is one that
  // tir-decompose-reshape could not decompose (or the pass did not run), so
  // the message describes the reshape rather than the pass order.
  emitOpError("cannot propagate layout through a reshape that cannot be "
              "decomposed into tensor.collapse_shape and tensor.expand_shape");
  return {};
}

SmallVector<AffineMap> BroadcastOp::getOperandIndexingMaps() {
  MLIRContext *context = getContext();
  ArrayRef<int64_t> inputShape = getInput().getType().getShape();
  SmallVector<AffineExpr> inputExprs;
  for (auto [axis, extent] : llvm::enumerate(inputShape)) {
    inputExprs.push_back(extent == 1 ? getAffineConstantExpr(0, context)
                                     : getAffineDimExpr(axis, context));
  }
  return {AffineMap::get(inputShape.size(), 0, inputExprs, context)};
}

SmallVector<utils::IteratorType> BroadcastOp::getLoopIteratorTypes() {
  return getIteratorTypes(getOutput().getType().getRank());
}

SmallVector<AffineMap> BroadcastOp::getResultIndexingMaps() {
  return {AffineMap::getMultiDimIdentityMap(getOutput().getType().getRank(),
                                            getContext())};
}

LogicalResult BroadcastOp::verify() {
  auto inputType = getInput().getType();
  auto outputType = getOutput().getType();

  if (inputType.getElementType() != outputType.getElementType()) {
    return emitOpError()
           << "requires input and output element types to match, but got "
           << inputType.getElementType() << " and "
           << outputType.getElementType();
  }
  if (inputType.getRank() != outputType.getRank()) {
    return emitOpError() << "requires input and output ranks to match, but got "
                         << inputType.getRank() << " and "
                         << outputType.getRank();
  }
  const auto inputShape = getShapeRef(inputType);
  const auto outputShape = getShapeRef(outputType);

  // Enforce shape=1 + dynamic-stride convention: every differing dim must
  // go from literal 1 to ?/>1, and at least one dim must change.
  bool sawBroadcastDim = false;
  for (size_t i = 0; i < tcg::rank(inputShape); ++i) {
    const auto &inDim = inputShape[i];
    const auto &outDim = outputShape[i];

    if ((!tcg::is_static(inDim) && !tcg::is_static(outDim)) ||
        inDim == outDim) {
      continue;
    }

    if (!tcg::is_static(inDim) || inDim != 1) {
      return emitOpError()
             << "broadcast dim " << i
             << " must change from a literal 1 in the input to ?/>1 in the "
                "output (shape=1 + dynamic-stride convention); the legacy "
                "shape=? + stride=0 convention is no longer accepted";
    }
    if (tcg::is_static(outDim) && outDim == 1) {
      return emitOpError() << "broadcast dim " << i
                           << " has output dim 1; expected ? or >1";
    }
    sawBroadcastDim = true;
  }

  if (!sawBroadcastDim) {
    return emitOpError()
           << "no-op broadcast is not allowed; every broadcast op must change "
              "at least one dim from 1 to ?/>1";
  }

  return success();
}

SmallVector<AffineMap> TransposeOp::getOperandIndexingMaps() {
  return getIdentityIndexingMaps(*this, getInput().getType().getRank());
}

SmallVector<utils::IteratorType> TransposeOp::getLoopIteratorTypes() {
  return getIteratorTypes(getInput().getType().getRank());
}

SmallVector<AffineMap> TransposeOp::getResultIndexingMaps() {
  ArrayRef<int64_t> permutation = getPermutation();
  if (permutation.empty()) {
    return {AffineMap::get(getContext())};
  }
  return {AffineMap::getPermutationMap(permutation, getContext())};
}

LogicalResult TransposeOp::verify() {
  auto inputType = getInput().getType();
  auto outputType = getOutput().getType();

  // Get permutation array
  auto permutationArray = getPermutation();

  // Get input and output shapes
  auto inputShape = getShapeRef(inputType);
  auto outputShape = getShapeRef(outputType);

  int64_t inputRank = tcg::rank(inputShape);

  // Verify permutation array size matches tensor rank
  if (static_cast<int64_t>(permutationArray.size()) != inputRank) {
    return emitOpError()
           << "requires permutation array size to match tensor rank, "
           << "but got permutation size " << permutationArray.size()
           << " and tensor rank " << inputRank;
  }

  // Verify permutation is a valid permutation of [0, 1, ..., rank-1]
  llvm::SmallVector<bool> used(inputRank, false);
  for (int64_t i = 0; i < static_cast<int64_t>(permutationArray.size()); ++i) {
    int64_t dim = permutationArray[i];
    if (dim < 0 || dim >= inputRank) {
      return emitOpError() << "permutation contains invalid dimension index "
                           << dim << ", expected value in range [0, "
                           << (inputRank - 1) << "]";
    }
    if (used[dim]) {
      return emitOpError() << "permutation contains duplicate dimension index "
                           << dim;
    }
    used[dim] = true;
  }

  // Every result extent is inherited from exactly one input extent. Requiring
  // identical static/dynamic information keeps the runtime relation explicit.
  for (int64_t i = 0; i < inputRank; ++i) {
    int64_t inputDim = permutationArray[i];
    int64_t inputSize = inputType.getShape()[inputDim];
    int64_t outputSize = outputType.getShape()[i];

    if (inputSize != outputSize) {
      return emitOpError() << "output dimension " << i << " (size "
                           << outputSize << ") "
                           << "does not match permuted input dimension "
                           << inputDim << " (size " << inputSize << ")";
    }
  }

  return success();
}

LayoutSourceAttrInterface TransposeOp::inferResultLayout(
    ArrayRef<LayoutSourceAttrInterface> inputLayouts) {
  assert(inputLayouts.size() == 1 && "expects one input layout");
  return inputLayouts[0].transpose(getPermutation());
}

void SliceOp::build(OpBuilder &builder, OperationState &state, Type output,
                    Value input, ArrayRef<int64_t> starts,
                    ArrayRef<int64_t> limits, ArrayRef<int64_t> strides) {
  build(builder, state, output, input, /*dynamic_starts=*/ValueRange{},
        builder.getDenseI64ArrayAttr(starts),
        builder.getDenseI64ArrayAttr(limits),
        builder.getDenseI64ArrayAttr(strides));
}

LogicalResult SliceOp::verify() {
  auto inputType = getInput().getType();
  auto outputType = getOutput().getType();

  // Rank equality and element type equality are enforced by ODS traits.
  int64_t inputRank = inputType.getRank();

  // Extract attributes
  auto starts = getStarts();
  auto limits = getLimits();
  auto strides = getStrides();

  // Check attribute vector sizes
  if ((int64_t)starts.size() != inputRank ||
      (int64_t)limits.size() != inputRank ||
      (int64_t)strides.size() != inputRank) {
    return emitOpError() << "expects starts, limits, and strides to have "
                            "length equal to tensor rank ("
                         << inputRank << ")";
  }
  if (failed(verifyListOfOperandsOrIntegers(*this, "starts", inputRank, starts,
                                            getDynamicStarts()))) {
    return failure();
  }

  // Validate non-negativity/positivity. Dynamic starts are not constants.
  if (llvm::any_of(starts, [](int64_t start) {
        return !ShapedType::isDynamic(start) && start < 0;
      })) {
    return emitOpError() << "starts must be non-negative";
  }

  auto inShape = inputType.getShape();
  auto outShape = outputType.getShape();
  for (int64_t i = 0; i < inputRank; ++i) {
    // A dynamic start is only known at runtime; `limits` then holds the slice
    // extent counted from a start of zero.
    bool isDynamicStart = ShapedType::isDynamic(starts[i]);
    int64_t start = isDynamicStart ? 0 : starts[i];
    // Statically check bounds whenever the input extent is known. Bounds on a
    // dynamic input extent are a runtime precondition.
    if (!ShapedType::isDynamic(inShape[i])) {
      if (start > inShape[i] || limits[i] > inShape[i]) {
        return emitOpError()
               << "slice out of bounds at dimension " << i << ": start="
               << (isDynamicStart ? "dynamic" : std::to_string(start))
               << ", limit=" << limits[i] << ", stride=" << strides[i]
               << ", input_dim=" << inShape[i];
      }
    }

    int64_t expected = 0;
    if (limits[i] > start) {
      expected = 1 + (limits[i] - 1 - start) / strides[i];
    }

    if (outShape[i] != expected) {
      return emitOpError() << "output dimension " << i << " (size "
                           << outShape[i]
                           << ") does not match computed slice size "
                           << expected;
    }
  }

  return success();
}

LayoutSourceAttrInterface
SliceOp::inferResultLayout(ArrayRef<LayoutSourceAttrInterface> inputLayouts) {
  assert(inputLayouts.size() == 1 && "expects one input layout");
  // Layout propagation rejects dynamic starts before reaching this point.
  if (hasDynamicStarts()) {
    return nullptr;
  }
  return inputLayouts[0].slice(getStarts(), getLimits(), getStrides());
}

LogicalResult SoftplusFwdOp::verify() {
  APFloat beta = getBeta();
  if (auto computeType = dyn_cast<FloatType>(
          getComputeElementType(getX().getType().getElementType()))) {
    bool losesInfo;
    beta.convert(computeType.getFloatSemantics(), APFloat::rmNearestTiesToEven,
                 &losesInfo);
  }
  if (beta.isZero()) {
    return emitOpError("requires a beta that is nonzero in the compute type");
  }
  return success();
}

LogicalResult ExpOp::verify() {
  Type elementType = getInput().getType().getElementType();
  if (getRoundingMode() == ExpRoundingMode::Approx && elementType.isF64()) {
    return emitOpError("approx rounding_mode does not support f64");
  }
  return success();
}

LogicalResult PowOp::verify() {
  auto baseTensor = getLhs().getType();
  auto exponentTensor = getRhs().getType();

  // Get element types
  Type baseElementType = baseTensor.getElementType();
  Type exponentElementType = exponentTensor.getElementType();

  // Case 1: Both operands have the same element type (both float or both
  // integer)
  if (baseElementType == exponentElementType) {
    if (!isa<FloatType>(baseElementType) &&
        !isa<IntegerType>(baseElementType)) {
      return emitOpError()
             << "requires both operands to have the same element type "
             << "which must be either floating-point or integer, but got "
             << baseElementType;
    }
  }
  // Case 2: Base is float and exponent is integer
  else if (!isa<FloatType>(baseElementType) ||
           !isa<IntegerType>(exponentElementType)) {
    return emitOpError()
           << "requires either both operands to have the same element type "
           << "or base operand to have floating-point element type and "
           << "exponent operand to have integer element type, but got "
           << "base: " << baseElementType
           << ", exponent: " << exponentElementType;
  }

  return success();
}

static LogicalResult verifyFtz(Operation *op, RankedTensorType type, bool ftz) {
  if (ftz && !type.getElementType().isF32()) {
    return op->emitOpError("ftz is only supported for f32 tensors");
  }
  return success();
}

LogicalResult FmaOp::verify() {
  return verifyFtz(*this, getOutput().getType(), getFtz());
}

LogicalResult Exp2Op::verify() {
  return verifyFtz(*this, getOutput().getType(), getFtz());
}

/// Verifier for CmpOp operation
LogicalResult CmpOp::verify() {
  auto lhsType = getLhs().getType();

  // Check that the operands have the same element type
  Type lhsElementType = lhsType.getElementType();

  // Determine if we're dealing with integer or floating point tensors
  bool isIntegerType = mlir::isa<mlir::IntegerType>(lhsElementType);
  bool isFloatType = mlir::isa<mlir::FloatType>(lhsElementType);

  // Get the comparator attribute
  int32_t enumValue = static_cast<int32_t>(getComparator());

  // Check if comparator is valid for the element type
  if (isIntegerType && enumValue > 5) {
    // Integer comparators are 0-5
    return emitOpError() << "integer tensor operands require an integer "
                            "comparator (eq, neq, gt, ge, lt, le)";
  } else if (isFloatType && enumValue < 6) {
    // Float comparators are 6-17
    return emitOpError() << "float tensor operands require a float "
                            "comparator (oeq, one, ogt, etc.)";
  } else if (!isIntegerType && !isFloatType) {
    return emitOpError()
           << "comparison only supports integer or float element types";
  }

  return success();
}

LogicalResult ConcatenateOp::verify() {
  // AtLeastNOperands cannot be combined with the VariadicOperands trait
  // generated by ODS, because both provide the same multi-operand API.
  if (getInputs().empty()) {
    return emitOpError("requires at least one input");
  }

  auto firstInputType = cast<RankedTensorType>(getInputs()[0].getType());
  auto outputType = getOutput().getType();

  // Get dimension info
  int64_t concatDim = getDimension();
  int64_t rank = firstInputType.getRank();

  if (outputType.getRank() != rank) {
    return emitOpError() << "output has rank " << outputType.getRank()
                         << " but expected " << rank;
  }

  // Verify concatenation dimension is valid
  if (concatDim < 0 || concatDim >= rank) {
    return emitOpError() << "concatenation dimension " << concatDim
                         << " is out of bounds for tensor rank " << rank;
  }

  // Verify all inputs have compatible shapes and accumulate a static
  // concatenation extent when possible.
  int64_t totalConcatSize = 0;
  bool hasDynamicConcatSize = false;
  SmallVector<int64_t> mergedShape(firstInputType.getShape());

  for (auto [idx, input] : llvm::enumerate(getInputs())) {
    auto inputType = cast<RankedTensorType>(input.getType());
    if (inputType.getRank() != rank) {
      return emitOpError() << "input " << idx << " has rank "
                           << inputType.getRank() << " but expected " << rank;
    }

    for (int64_t dim = 0; dim < rank; ++dim) {
      int64_t inputSize = inputType.getDimSize(dim);
      if (dim == concatDim) {
        if (ShapedType::isDynamic(inputSize)) {
          hasDynamicConcatSize = true;
        } else {
          if (inputSize >
              std::numeric_limits<int64_t>::max() - totalConcatSize) {
            return emitOpError("concatenation dimension size overflows i64");
          }
          totalConcatSize += inputSize;
        }
      } else {
        FailureOr<int64_t> merged =
            mergeEqualDimensions(mergedShape[dim], inputSize);
        if (failed(merged)) {
          return emitOpError()
                 << "expects non-concatenation dimensions of all inputs to "
                    "match, but input 0 and input "
                 << idx << " have types " << firstInputType << " and "
                 << inputType;
        }
        mergedShape[dim] = *merged;
      }
    }
  }

  for (int64_t dim = 0; dim < rank; ++dim) {
    int64_t outputSize = outputType.getDimSize(dim);
    if (dim == concatDim) {
      int64_t expected =
          hasDynamicConcatSize ? ShapedType::kDynamic : totalConcatSize;
      if (outputSize != expected) {
        return emitOpError() << "expects output concatenation dimension to "
                                "equal the sum of input extents, but got "
                             << outputType;
      }
    } else if (outputSize != mergedShape[dim]) {
      return emitOpError()
             << "expects output non-concatenation dimensions to equal the "
                "merged input shape, but got "
             << outputType;
    }
  }

  return success();
}

LayoutSourceAttrInterface ConcatenateOp::inferResultLayout(
    ArrayRef<LayoutSourceAttrInterface> inputLayouts) {
  assert(inputLayouts.size() == getInputs().size() &&
         "expects one input layout for each input");
  return ConcatSourceAttr::getChecked(
      [&] { return emitOpError("cannot infer concat layout: "); }, getContext(),
      getDimension(), inputLayouts, /*argumentIndex=*/{});
}

/// The positions of the domain dimensions `exprs` in operand map `operand`.
static SmallVector<int64_t> getOperandPositions(AffineMap operand,
                                                ArrayRef<AffineExpr> exprs) {
  return llvm::map_to_vector(exprs, [&](AffineExpr expr) -> int64_t {
    return *operand.getResultPosition(expr);
  });
}

SmallVector<int64_t> ContractionOp::getBatchDims(unsigned operand) {
  return getOperandPositions(
      cast<AffineMapAttr>(getDomainMaps()[operand]).getValue(),
      getResultIndexingMap().getResults().take_front(getNumBatchDims()));
}

SmallVector<int64_t> ContractionOp::getFreeDims(unsigned operand) {
  ArrayRef<AffineExpr> products =
      getResultIndexingMap().getResults().drop_front(getNumBatchDims());
  return getOperandPositions(
      cast<AffineMapAttr>(getDomainMaps()[operand]).getValue(),
      operand == 0 ? products.take_front(getNumLhsProductDims())
                   : products.drop_front(getNumLhsProductDims()));
}

SmallVector<int64_t> ContractionOp::getContractingDims(unsigned operand) {
  AffineMap result = getResultIndexingMap();
  SmallVector<AffineExpr> contracting;
  for (unsigned dim = 0; dim < result.getNumDims(); ++dim) {
    if (!result.isFunctionOfDim(dim)) {
      contracting.push_back(getAffineDimExpr(dim, getContext()));
    }
  }
  return getOperandPositions(
      cast<AffineMapAttr>(getDomainMaps()[operand]).getValue(), contracting);
}

/// Verifies that tf32 input precision applies to f32 operands and result.
template <typename OpTy>
static LogicalResult verifyInputPrecision(OpTy op) {
  if (op.getInputPrecision() != InputPrecision::TF32 ||
      llvm::all_of(
          TypeRange{op.getA().getType(), op.getB().getType(), op.getType()},
          [](Type type) {
            return cast<RankedTensorType>(type).getElementType().isF32();
          })) {
    return success();
  }
  return op.emitOpError()
         << "tf32 input precision can be used only with f32 element data type";
}

LogicalResult ContractionOp::verify() {
  SmallVector<AffineMap> maps =
      llvm::to_vector(getDomainMaps().getAsValueRange<AffineMapAttr>());

  RankedTensorType types[] = {getA().getType(), getB().getType(),
                              getC().getType()};
  unsigned numDims = maps.front().getNumDims();
  SmallVector<SmallVector<int64_t>> positions(
      3, SmallVector<int64_t>(numDims, -1));
  for (auto [i, map] : llvm::enumerate(maps)) {
    if (map.getNumSymbols() || !map.isProjectedPermutation()) {
      return emitOpError() << "indexing map " << i
                           << " must be a symbol-free projected permutation";
    }
    if (map.getNumDims() != numDims) {
      return emitOpError("expects indexing maps to have the same domain rank");
    }
    if (map.getNumResults() != types[i].getRank()) {
      return emitOpError() << "indexing map " << i
                           << " result count must match its tensor rank";
    }
    for (auto [j, expr] : llvm::enumerate(map.getResults())) {
      positions[i][cast<AffineDimExpr>(expr).getPosition()] = j;
    }
  }

  // Infer dimension roles from membership in A, B, and C. No iterator
  // attributes or canonical ordering of the domain dimensions are needed.
  SmallVector<unsigned> roles;
  for (unsigned dim = 0; dim < numDims; ++dim) {
    int64_t aDim = positions[0][dim];
    int64_t bDim = positions[1][dim];
    int64_t cDim = positions[2][dim];
    unsigned role =
        (aDim >= 0 ? 1 : 0) | (bDim >= 0 ? 2 : 0) | (cDim >= 0 ? 4 : 0);
    roles.push_back(role);
    switch (role) {
    case 7: { // Batch.
      auto extent = mergeEqualDimensions(types[0].getDimSize(aDim),
                                         types[1].getDimSize(bDim));
      if (failed(extent) || types[2].getDimSize(cDim) != *extent) {
        return emitOpError() << "expects C batch dimension " << cDim
                             << " to equal the common extent of A and B";
      }
      break;
    }
    case 5:   // Lhs product.
    case 6: { // Rhs product.
      unsigned input = role == 5 ? 0 : 1;
      int64_t inputDim = role == 5 ? aDim : bDim;
      if (types[2].getDimSize(cDim) != types[input].getDimSize(inputDim)) {
        return emitOpError()
               << "expects C product dimension " << cDim
               << " to be inherited exactly from " << (input == 0 ? "A" : "B");
      }
      break;
    }
    case 3: // Contraction.
      if (failed(mergeEqualDimensions(types[0].getDimSize(aDim),
                                      types[1].getDimSize(bDim)))) {
        return emitOpError() << "expects contraction domain dimension " << dim
                             << " of A and B to match";
      }
      break;
    default:
      return emitOpError()
             << "domain dimension " << dim
             << " must be a batch, product, or contraction dimension";
    }
  }

  unsigned previousGroup = 0;
  for (AffineExpr expr : maps[2].getResults()) {
    unsigned role = roles[cast<AffineDimExpr>(expr).getPosition()];
    unsigned group = role == 7 ? 0 : (role == 5 ? 1 : 2);
    if (group < previousGroup) {
      return emitOpError(
          "expects C dimensions in batch, lhs product, rhs product order");
    }
    previousGroup = group;
  }
  if (getAcc() && getAcc().getType() != getC().getType()) {
    return emitOpError("expects accumulator type to match result type");
  }
  if ((getLeftTriangle() || getRightTriangle()) &&
      getNumContractingDims() != 1) {
    return emitOpError("expects a triangular operand to have exactly one "
                       "contraction dimension");
  }
  if (getLeftTriangle() && getNumLhsProductDims() > 1) {
    return emitOpError(
        "expects left_triangle to have at most one lhs product dimension");
  }
  if (getRightTriangle() && getNumRhsProductDims() > 1) {
    return emitOpError(
        "expects right_triangle to have at most one rhs product dimension");
  }
  return verifyInputPrecision(*this);
}

LogicalResult MatmulOp::verify() {
  if (failed(verifyMatmulShapes(getOperation(), getA().getType(),
                                getB().getType(), getC().getType()))) {
    return failure();
  }
  if (getAcc() && getAcc().getType() != getC().getType()) {
    return emitOpError()
           << "expects accumulator type to match result type, but "
              "got "
           << getAcc().getType() << " and " << getC().getType();
  }
  return verifyInputPrecision(*this);
}

void MatmulOp::build(OpBuilder &builder, OperationState &result, Type c,
                     Value a, Value b) {
  build(builder, result, c, a, b, Value{});
}

void MatmulOp::build(OpBuilder &builder, OperationState &result, Type c,
                     Value a, Value b, Value acc) {
  build(builder, result, c, a, b, acc, TriangleAttr{}, TriangleAttr{});
}

LayoutSourceAttrInterface
MatmulOp::inferResultLayout(ArrayRef<LayoutSourceAttrInterface> inputLayouts) {
  // Layout propagation does not support custom matmul accumulators.
  if (getAcc()) {
    return nullptr;
  }
  assert(inputLayouts.size() == 2 && "MatmulOp must have two inputs");

  auto shape = getC().getType().getShape();
  int64_t sizeB = std::accumulate(shape.begin(), shape.end() - 2, 1,
                                  std::multiplies<int64_t>());
  // Preserve result-shape refinements and append the reduction loop extent.
  SmallVector<int64_t> domainShape(shape);
  domainShape.push_back(getStaticLoopRanges().back());
  tcg::Layout view{tcg::Shape(domainShape)};
  return MatmulSourceAttr::getChecked(
      [&] { return emitOpError("cannot infer matmul layout: "); }, getContext(),
      StringRef(view.toString()), sizeB, shape[shape.size() - 2], shape.back(),
      domainShape.back(), inputLayouts[0], inputLayouts[1]);
}

/// Returns the element types that a staged matmul can use for its result, for
/// the given `lhsType` and `rhsType`. Tensor IR must follow the CudaTile rules for
/// matmul ops, which permit only specific accumulator types for each input type.
/// Returns `std::nullopt` if CudaTile has no such ops for the input types.
std::optional<SmallVector<Type>>
MatmulOp::deduceCudaTileStagedMatmulTypes(Type lhsType, Type rhsType) {
  MLIRContext *ctx = lhsType.getContext();
  auto F16Type = Float16Type::get(ctx);
  auto F32Type = Float32Type::get(ctx);
  auto F64Type = Float64Type::get(ctx);
  auto SI32Type =
      IntegerType::get(ctx, 32, IntegerType::SignednessSemantics::Signed);

  SmallVector<Type> result{F16Type, F32Type};

  if (lhsType.isF16() && rhsType == lhsType) {
    return SmallVector<Type>({F16Type, F32Type});
  }

  if ((lhsType.isBF16() || lhsType.isF32()) && rhsType == lhsType) {
    return SmallVector<Type>({F32Type});
  }

  if (lhsType.isF64() && rhsType == lhsType) {
    return SmallVector<Type>({F64Type});
  }

  if (lhsType.isInteger(8) && rhsType.isInteger(8)) {
    return SmallVector<Type>({SI32Type});
  }

  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// IterationSpaceInfoInterface implementations for MatmulOp.
//===----------------------------------------------------------------------===//

unsigned MatmulOp::getNumIterSpaceDims() {
  return getLoopIteratorTypes().size();
}

/// Embed a local indexing map into a graph with additional leading dimensions.
static AffineMap extendIterSpaceMap(AffineMap map, unsigned rank) {
  if (rank < map.getNumDims()) {
    return {};
  }
  unsigned extraDims = rank - map.getNumDims();
  SmallVector<AffineExpr> results;
  for (unsigned dimension = 0; dimension < extraDims; ++dimension) {
    results.push_back(getAffineDimExpr(dimension, map.getContext()));
  }
  llvm::append_range(results, map.shiftDims(extraDims).getResults());
  return AffineMap::get(rank, map.getNumSymbols(), results, map.getContext());
}

AffineMap MatmulOp::computeCanonicalInputIterSpaceMap(
    unsigned inputIndex, std::optional<unsigned> iterSpaceRank) {
  assert(inputIndex < getNumOperands() && "invalid MatmulOp input index");

  return extendIterSpaceMap(getOperandIndexingMaps()[inputIndex],
                            iterSpaceRank.value_or(getNumIterSpaceDims()));
}

AffineMap MatmulOp::computeCanonicalOutputIterSpaceMap(
    std::optional<unsigned> iterSpaceRank) {
  return extendIterSpaceMap(getResultIndexingMaps().front(),
                            iterSpaceRank.value_or(getNumIterSpaceDims()));
}

AffineMap MatmulOp::inferInputFromOutputIterSpaceMap(unsigned inputIndex) {
  assert(inputIndex < getNumOperands() && "invalid MatmulOp input index");

  AffineMap outputMap = getOutputIterSpaceMap();
  if (!outputMap) {
    return {};
  }
  unsigned localRank = outputMap.getNumResults() + 1;
  AffineMap resultMap = computeCanonicalOutputIterSpaceMap(localRank);
  if (!resultMap) {
    return {};
  }
  AffineMap loops = inferLoopIterSpaceMap(resultMap, outputMap);
  if (!loops) {
    return {};
  }
  return computeCanonicalInputIterSpaceMap(inputIndex, localRank)
      .compose(loops);
}

AffineMap MatmulOp::inferOutputFromInputIterSpaceMaps() {
  AffineMap aMap = getInputIterSpaceMap(0);
  AffineMap bMap = getInputIterSpaceMap(1);
  if (!aMap || !bMap) {
    return AffineMap();
  }

  assert(aMap.getNumInputs() == bMap.getNumInputs() &&
         "Iteration space rank doesn't match");
  unsigned localRank = aMap.getNumResults() + 1;
  SmallVector<AffineMap> operandMaps = {
      computeCanonicalInputIterSpaceMap(0, localRank),
      computeCanonicalInputIterSpaceMap(1, localRank)};
  if (!operandMaps[0] || !operandMaps[1]) {
    return {};
  }
  AffineMap toLoops =
      inversePermutation(concatAffineMaps(operandMaps, getContext()));
  return computeCanonicalOutputIterSpaceMap(localRank).compose(toLoops).compose(
      concatAffineMaps({aMap, bMap}, getContext()));
}

// ===----------------------------------------------------------------------===//
// BroadcastOp
// ===----------------------------------------------------------------------===//

LayoutSourceAttrInterface BroadcastOp::inferResultLayout(
    ArrayRef<LayoutSourceAttrInterface> inputLayouts) {
  assert(inputLayouts.size() == 1 && "expects one input layout");
  auto outputTy = getOutput().getType();
  return inputLayouts[0].broadcast(outputTy.getShape());
}

// ===----------------------------------------------------------------------===//
// BroadcastOp - IterationSpaceInfoInterface implementation.
// ===----------------------------------------------------------------------===//

/// A broadcast creates an iteration space transition when it expands a unit
/// dimension whose domain was previously defined.
bool BroadcastOp::isIterationSpaceTransition(
    llvm::ArrayRef<DimState> inputDimStates) {
  auto inputType = getInput().getType();
  auto outputType = getOutput().getType();
  ArrayRef<int64_t> inputShape = inputType.getShape();
  ArrayRef<int64_t> outputShape = outputType.getShape();

  // Rank-preserving broadcast so input states and output shapes must match.
  // For matmul, the input dim states size is the result rank + 1.
  assert(inputDimStates.size() >= outputShape.size() &&
         "input dim states size must match output shape size");

  for (size_t i = 0; i < inputShape.size(); ++i) {
    // Check if this dimension is being expanded from 1 to N.
    if (inputShape[i] == 1 &&
        (outputShape[i] > 1 || ShapedType::isDynamic(outputShape[i]))) {
      // Transition occurs if the dimension was previously defined (Def).
      if (inputDimStates[i] == DimState::Def) {
        return true;
      }
    }
  }

  return false;
}

// ===----------------------------------------------------------------------===//
// ConstantOp - IterationSpaceInfoInterface implementation
// ===----------------------------------------------------------------------===//

unsigned ConstantOp::getNumIterSpaceDims() {
  // ConstantOp has no operands, so we get the rank from the result type.
  // Scalar constants (e.g., f32) have 0 iteration space dimensions.
  if (auto resultType = dyn_cast<RankedTensorType>(getResult().getType())) {
    return resultType.getRank();
  }
  return 0;
}

AffineMap ConstantOp::computeCanonicalOutputIterSpaceMap(
    std::optional<unsigned> iterSpaceRank) {
  unsigned numIterSpaceDims = iterSpaceRank.value_or(getNumIterSpaceDims());
  // For scalar constants, return an empty 0-result map since they have no
  // iteration space dimensions.
  if (!isa<RankedTensorType>(getResult().getType())) {
    return AffineMap::get(numIterSpaceDims, /*symbolCount=*/0, /*results=*/{},
                          getContext());
  }

  // For tensor constants, use identity map if ranks match.
  auto resultType = cast<RankedTensorType>(getResult().getType());
  int resultRank = resultType.getRank();
  if (numIterSpaceDims != static_cast<unsigned>(resultRank)) {
    return AffineMap();
  }

  return AffineMap::getMultiDimIdentityMap(numIterSpaceDims, getContext());
}

// ===----------------------------------------------------------------------===//
// SplatOp - IterationSpaceInfoInterface implementation
// ===----------------------------------------------------------------------===//

unsigned SplatOp::getNumIterSpaceDims() {
  // SplatOp takes a scalar input (not a tensor), so we get the rank from the
  // output type.
  auto outputType = getOutput().getType();
  return outputType.getRank();
}

AffineMap SplatOp::computeCanonicalInputIterSpaceMap(
    unsigned inputIdx, std::optional<unsigned> iterSpaceRank) {
  unsigned rank = iterSpaceRank.value_or(getNumIterSpaceDims());
  // SplatOp has a scalar input, not a tensor. Return zero-result map
  // (consistent with getInputIterSpaceMap). A zero-result map (d0, d1) -> ()
  // means "defined but produces nothing", distinct from empty map () -> ()
  // which means "undefined/unknown".
  return AffineMap::get(rank, /*symbolCount=*/0, /*results=*/{}, getContext());
}

AffineMap SplatOp::inferInputFromOutputIterSpaceMap(unsigned inputIndex) {
  // SplatOp has a scalar input, not a tensor. Return zero-result map
  // (consistent with getInputIterSpaceMap and
  // computeCanonicalInputIterSpaceMap).
  unsigned iterSpaceRank = getNumIterSpaceDims();
  return AffineMap::get(iterSpaceRank, /*symbolCount=*/0, /*results=*/{},
                        getContext());
}

AffineMap SplatOp::inferOutputFromInputIterSpaceMaps() {
  // SplatOp's output is independent of scalar input.
  // Return identity map for output rank (same as canonical).
  unsigned rank = getNumIterSpaceDims();
  return AffineMap::getMultiDimIdentityMap(rank, getContext());
}

AffineMap SplatOp::getInputIterSpaceMap(unsigned inputIdx) {
  // SplatOp's input is a scalar, not a tensor. Return a zero-result AffineMap
  // to signal "this input doesn't participate in iteration space propagation"
  // and prevent infinite loops in discover-iteration-space-info.
  unsigned iterSpaceRank = getNumIterSpaceDims();
  return AffineMap::get(iterSpaceRank, /*symbolCount=*/0, /*results=*/{},
                        getContext());
}

//===----------------------------------------------------------------------===//
// IterationDomainOpInterface implementations for MatmulOp and ContractionOp.
//===----------------------------------------------------------------------===//

SmallVector<utils::IteratorType> MatmulOp::getLoopIteratorTypes() {
  SmallVector<utils::IteratorType> iteratorTypes(getC().getType().getRank(),
                                                 utils::IteratorType::parallel);
  iteratorTypes.push_back(utils::IteratorType::reduction);
  return iteratorTypes;
}

SmallVector<AffineMap> MatmulOp::getOperandIndexingMaps() {
  AffineMap resultMap = getResultIndexingMaps().front();
  SmallVector<AffineExpr> lhs(resultMap.getResults()), rhs(lhs);
  AffineExpr k = getAffineDimExpr(resultMap.getNumDims() - 1, getContext());
  lhs.back() = k;
  rhs[rhs.size() - 2] = k;
  SmallVector<AffineMap> maps;
  for (ArrayRef<AffineExpr> coordinates :
       {ArrayRef<AffineExpr>(lhs), ArrayRef<AffineExpr>(rhs)}) {
    maps.push_back(
        AffineMap::get(resultMap.getNumDims(), 0, coordinates, getContext()));
  }
  if (getAcc()) {
    maps.push_back(resultMap);
  }
  return maps;
}

SmallVector<AffineMap> MatmulOp::getResultIndexingMaps() {
  unsigned rank = getC().getType().getRank();
  return {AffineMap::getFilteredIdentityMap(
      getContext(), rank + 1, [rank](AffineDimExpr dimension) {
        return dimension.getPosition() < rank;
      })};
}

SmallVector<utils::IteratorType> ContractionOp::getLoopIteratorTypes() {
  AffineMap resultMap = getResultIndexingMap();
  SmallVector<utils::IteratorType> iteratorTypes(
      resultMap.getNumDims(), utils::IteratorType::reduction);
  for (AffineExpr expr : resultMap.getResults()) {
    iteratorTypes[cast<AffineDimExpr>(expr).getPosition()] =
        utils::IteratorType::parallel;
  }
  return iteratorTypes;
}

SmallVector<AffineMap> ContractionOp::getResultIndexingMaps() {
  return {getResultIndexingMap()};
}

SmallVector<AffineMap> ContractionOp::getOperandIndexingMaps() {
  SmallVector<AffineMap> maps = {getLhsIndexingMap(), getRhsIndexingMap()};
  if (getAcc()) {
    maps.push_back(getResultIndexingMap());
  }
  return maps;
}

//===----------------------------------------------------------------------===//
// IterationDomainOpInterface implementations for SplatOp, ConstantOp and
// IotaOp: one parallel loop per result dimension.
//===----------------------------------------------------------------------===//

SmallVector<utils::IteratorType> SplatOp::getLoopIteratorTypes() {
  return getIteratorTypes(getOutput().getType().getRank());
}

SmallVector<AffineMap> SplatOp::getOperandIndexingMaps() {
  return {AffineMap::get(getOutput().getType().getRank(), 0, getContext())};
}

SmallVector<AffineMap> SplatOp::getResultIndexingMaps() {
  return {AffineMap::getMultiDimIdentityMap(getOutput().getType().getRank(),
                                            getContext())};
}

/// Returns the rank of the result of a constant, or zero for a scalar.
static int64_t getConstantRank(ConstantOp op) {
  auto type = dyn_cast<ShapedType>(op.getType());
  return type ? type.getRank() : 0;
}

SmallVector<utils::IteratorType> ConstantOp::getLoopIteratorTypes() {
  return getIteratorTypes(getConstantRank(*this));
}

SmallVector<AffineMap> ConstantOp::getOperandIndexingMaps() { return {}; }

SmallVector<AffineMap> ConstantOp::getResultIndexingMaps() {
  return {
      AffineMap::getMultiDimIdentityMap(getConstantRank(*this), getContext())};
}

SmallVector<utils::IteratorType> IotaOp::getLoopIteratorTypes() {
  return getIteratorTypes(getOutput().getType().getRank());
}

SmallVector<AffineMap> IotaOp::getOperandIndexingMaps() { return {}; }

SmallVector<AffineMap> IotaOp::getResultIndexingMaps() {
  return {AffineMap::getMultiDimIdentityMap(getOutput().getType().getRank(),
                                            getContext())};
}

// ===----------------------------------------------------------------------===//
// IotaOp
// ===----------------------------------------------------------------------===//

LogicalResult IotaOp::verify() {
  auto outputType = getResult().getType();
  auto dimension = static_cast<int64_t>(getDimension());
  if (dimension < 0 || dimension >= outputType.getRank()) {
    return emitOpError() << "dimension " << dimension
                         << " is out of bounds for tensor rank "
                         << outputType.getRank();
  }

  // Lowering emits cuda_tile.iota in an integer type (i32 for float results).
  // Static extent along the iota dimension must fit in that type.
  Type elemType = outputType.getElementType();
  unsigned iotaBits =
      elemType.isInteger() ? elemType.getIntOrFloatBitWidth() : 32U;
  uint64_t maxIotaValue;
  if (iotaBits >= 64) {
    maxIotaValue = std::numeric_limits<uint64_t>::max();
  } else if (elemType.isSignedInteger()) {
    maxIotaValue = (uint64_t{1} << (iotaBits - 1)) - 1;
  } else {
    maxIotaValue = (uint64_t{1} << iotaBits) - 1;
  }

  int64_t extent = outputType.getShape()[dimension];
  if (!ShapedType::isDynamic(extent) && extent > 0 &&
      static_cast<uint64_t>(extent - 1) > maxIotaValue) {
    return emitOpError() << "extent " << extent << " along iota dimension "
                         << dimension
                         << " exceeds the maximum value representable in the "
                         << "iota element type";
  }
  return success();
}

LogicalResult NegIOp::verify() {
  if (getOverflow() == IntegerOverflow::NUW) {
    return emitOpError("'no_unsigned_wrap' overflow flag is not supported");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// GatherOp
//===----------------------------------------------------------------------===//

/// Returns `extent` as text, with `?` for a dynamic extent.
static std::string extentToString(int64_t extent) {
  return ShapedType::isDynamic(extent) ? "?" : std::to_string(extent);
}

LogicalResult GatherOp::verify() {
  RankedTensorType srcType = getSrc().getType();
  RankedTensorType indicesType = getIndices().getType();
  RankedTensorType resultType = getResult().getType();
  int64_t rank = srcType.getRank();
  if (rank < 1) {
    return emitOpError("expects the source to have rank at least 1");
  }
  int64_t batchDims = getBatchDims();
  if (batchDims >= rank) {
    return emitOpError() << "expects batch_dims " << batchDims
                         << " to be less than the source rank " << rank;
  }

  ArrayRef<int64_t> dims = getDims();
  if (dims.empty()) {
    return emitOpError("expects dims to list at least one dimension");
  }
  SmallVector<bool> indexed(rank, false);
  for (auto [index, dim] : llvm::enumerate(dims)) {
    if (dim < batchDims || dim >= rank) {
      return emitOpError() << "expects dims entry #" << index << " (" << dim
                           << ") to be a non-batch source dimension, in ["
                           << batchDims << ", " << rank << ")";
    }
    if (indexed[dim]) {
      return emitOpError() << "expects dims to be distinct, but " << dim
                           << " is listed twice";
    }
    indexed[dim] = true;
  }

  if (indicesType.getRank() != batchDims + 2) {
    return emitOpError() << "expects indices to have rank " << batchDims + 2
                         << " (the batch dimensions, the windows, then the "
                            "start components), but got "
                         << indicesType.getRank();
  }
  int64_t components = indicesType.getDimSize(batchDims + 1);
  if (components != static_cast<int64_t>(dims.size())) {
    return emitOpError() << "expects indices to have " << dims.size()
                         << " start components, one per entry of dims, but "
                            "got "
                         << extentToString(components);
  }
  if (resultType.getRank() != rank + 1) {
    return emitOpError() << "expects the result to have rank " << rank + 1
                         << " (the batch dimensions, the windows, then one "
                            "dimension per non-batch source dimension), but "
                            "got "
                         << resultType.getRank();
  }

  for (int64_t dim = 0; dim < batchDims; ++dim) {
    int64_t extent = srcType.getDimSize(dim);
    if (indicesType.getDimSize(dim) != extent ||
        resultType.getDimSize(dim) != extent) {
      return emitOpError() << "expects batch dimension #" << dim
                           << " to have the same extent in the source, the "
                              "indices and the result, but got "
                           << extentToString(extent) << ", "
                           << extentToString(indicesType.getDimSize(dim))
                           << " and "
                           << extentToString(resultType.getDimSize(dim));
    }
  }
  int64_t windows = indicesType.getDimSize(batchDims);
  if (resultType.getDimSize(batchDims) != windows) {
    return emitOpError() << "expects result dimension #" << batchDims
                         << " to have extent " << extentToString(windows)
                         << ", the number of windows in the indices, but got "
                         << extentToString(resultType.getDimSize(batchDims));
  }
  for (int64_t dim = batchDims; dim < rank; ++dim) {
    int64_t window = resultType.getDimSize(dim + 1);
    int64_t extent = srcType.getDimSize(dim);
    if (ShapedType::isDynamic(window)) {
      // A dynamic window extent is the source extent, which only a window
      // starting at 0 can cover.
      if (!ShapedType::isDynamic(extent) || indexed[dim]) {
        return emitOpError()
               << "expects the window extent in source dimension #" << dim
               << " to be static, or dynamic only for a dynamic dimension "
                  "that is not in dims";
      }
      continue;
    }
    if (!ShapedType::isDynamic(extent) && window > extent) {
      return emitOpError() << "expects the window extent " << window
                           << " in source dimension #" << dim
                           << " not to exceed the source extent " << extent;
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// UpdateSliceOp
//===----------------------------------------------------------------------===//

SmallVector<OpFoldResult> UpdateSliceOp::getMixedStarts() {
  return getMixedValues(getStarts(), getDynamicStarts(), getContext());
}

void UpdateSliceOp::build(OpBuilder &builder, OperationState &state, Value dest,
                          Value update, ArrayRef<OpFoldResult> starts) {
  auto [staticStarts, dynamicStarts] = decomposeMixedValues(starts);
  build(builder, state, dest.getType(), dest, update, dynamicStarts,
        builder.getDenseI64ArrayAttr(staticStarts));
}

void UpdateSliceOp::build(OpBuilder &builder, OperationState &state, Value dest,
                          Value update, ArrayRef<int64_t> starts) {
  build(builder, state, dest.getType(), dest, update,
        /*dynamic_starts=*/ValueRange{}, builder.getDenseI64ArrayAttr(starts));
}

LogicalResult UpdateSliceOp::verify() {
  RankedTensorType destType = getDest().getType();
  RankedTensorType updateType = getUpdate().getType();
  // The ranks of the destination and the update are equal by the op's traits.
  int64_t rank = destType.getRank();

  ArrayRef<int64_t> starts = getStarts();
  if (static_cast<int64_t>(starts.size()) != rank) {
    return emitOpError() << "expects starts to have length equal to tensor "
                            "rank ("
                         << rank << ")";
  }
  if (failed(verifyListOfOperandsOrIntegers(getOperation(), "starts", rank,
                                            starts, getDynamicStarts()))) {
    return failure();
  }
  if (llvm::any_of(starts, [](int64_t start) {
        return !ShapedType::isDynamic(start) && start < 0;
      })) {
    return emitOpError("starts must be non-negative");
  }

  for (int64_t dim = 0; dim < rank; ++dim) {
    int64_t extent = destType.getDimSize(dim);
    int64_t window = updateType.getDimSize(dim);
    if (ShapedType::isDynamic(extent) || ShapedType::isDynamic(window)) {
      continue;
    }
    if (window > extent) {
      return emitOpError() << "expects the update extent " << window
                           << " in dimension #" << dim
                           << " not to exceed the destination extent "
                           << extent;
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// ScatterOp
//===----------------------------------------------------------------------===//

static ParseResult parseScatterOperands(
    OpAsmParser &parser,
    SmallVectorImpl<OpAsmParser::UnresolvedOperand> &operands) {
  if (succeeded(parser.parseOptionalLParen())) {
    if (parser.parseOperandList(operands) || parser.parseRParen()) {
      return failure();
    }
    return success();
  }
  return parser.parseOperand(operands.emplace_back());
}

static void printScatterOperands(OpAsmPrinter &printer, Operation *,
                                 OperandRange operands) {
  if (operands.size() == 1) {
    printer << operands.front();
    return;
  }
  printer << '(' << operands << ')';
}

static ParseResult parseScatterTypes(OpAsmParser &parser,
                                     SmallVectorImpl<Type> &types) {
  if (succeeded(parser.parseOptionalLParen())) {
    if (parser.parseTypeList(types) || parser.parseRParen()) {
      return failure();
    }
    return success();
  }
  return parser.parseType(types.emplace_back());
}

static void printScatterTypes(OpAsmPrinter &printer, Operation *,
                              TypeRange types) {
  if (types.size() == 1) {
    printer << types.front();
    return;
  }
  printer << '(' << types << ')';
}

static OptionalParseResult parseScatterBody(OpAsmParser &parser, Region &body) {
  if (failed(parser.parseOptionalLParen())) {
    return std::nullopt;
  }
  SmallVector<OpAsmParser::Argument> arguments;
  if (parser.parseArgumentList(arguments, OpAsmParser::Delimiter::None,
                               /*allowType=*/true) ||
      parser.parseRParen()) {
    return failure();
  }
  return parser.parseRegion(body, arguments);
}

static void printScatterBody(OpAsmPrinter &printer, Operation *op,
                             Region &body) {
  printReductionBody(printer, op, body);
}

LogicalResult ScatterOp::verify() {
  if (getDests().empty()) {
    return emitOpError("expects at least one destination");
  }
  if (getUpdates().size() != getDests().size() ||
      getResults().size() != getDests().size()) {
    return emitOpError() << "expects as many updates and results as "
                            "destinations, but got "
                         << getDests().size() << " destinations, "
                         << getUpdates().size() << " updates and "
                         << getResults().size() << " results";
  }
  auto destType = cast<RankedTensorType>(getDests().front().getType());
  auto updatesType = cast<RankedTensorType>(getUpdates().front().getType());
  RankedTensorType indicesType = getIndices().getType();
  for (unsigned i = 0; i < getNumDests(); ++i) {
    auto dest = cast<RankedTensorType>(getDests()[i].getType());
    auto update = cast<RankedTensorType>(getUpdates()[i].getType());
    if (dest.getShape() != destType.getShape()) {
      return emitOpError() << "expects every destination to have the shape of "
                              "destination #0, but destination #"
                           << i << " has type " << dest;
    }
    if (update.getShape() != updatesType.getShape()) {
      return emitOpError() << "expects every update to have the shape of "
                              "update #0, but update #"
                           << i << " has type " << update;
    }
    if (update.getElementType() != dest.getElementType()) {
      return emitOpError() << "expects update #" << i
                           << " to have the element type of destination #" << i
                           << ", but got " << update.getElementType() << " and "
                           << dest.getElementType();
    }
    if (getResults()[i].getType() != dest) {
      return emitOpError() << "expects result #" << i
                           << " to have the type of destination #" << i
                           << ", but got " << getResults()[i].getType()
                           << " and " << dest;
    }
  }

  int64_t rank = destType.getRank();
  if (rank < 1) {
    return emitOpError("expects the destination to have rank at least 1");
  }
  int64_t batchDims = getBatchDims();
  if (batchDims >= rank) {
    return emitOpError() << "expects batch_dims " << batchDims
                         << " to be less than the destination rank " << rank;
  }

  ArrayRef<int64_t> dims = getDims();
  if (dims.empty()) {
    return emitOpError("expects dims to list at least one dimension; use "
                       "update_slice to write at the origin");
  }
  SmallVector<bool> seen(rank, false);
  for (auto [index, dim] : llvm::enumerate(dims)) {
    if (dim < batchDims || dim >= rank) {
      return emitOpError() << "expects dims entry #" << index << " (" << dim
                           << ") to be a non-batch destination dimension, in ["
                           << batchDims << ", " << rank << ")";
    }
    if (seen[dim]) {
      return emitOpError() << "expects dims to be distinct, but " << dim
                           << " is listed twice";
    }
    seen[dim] = true;
  }

  if (indicesType.getRank() != batchDims + 2) {
    return emitOpError() << "expects indices to have rank " << batchDims + 2
                         << " (the batch dimensions, the windows, then the "
                            "start components), but got "
                         << indicesType.getRank();
  }
  if (indicesType.getDimSize(batchDims + 1) !=
      static_cast<int64_t>(dims.size())) {
    return emitOpError() << "expects indices to have " << dims.size()
                         << " start components, one per entry of dims, but got "
                         << extentToString(
                                indicesType.getDimSize(batchDims + 1));
  }
  if (updatesType.getRank() != rank + 1) {
    return emitOpError() << "expects updates to have rank " << rank + 1
                         << " (the batch dimensions, the windows, then one "
                            "dimension per non-batch destination dimension), "
                            "but got "
                         << updatesType.getRank();
  }
  for (int64_t dim = 0; dim < batchDims; ++dim) {
    int64_t destExtent = destType.getDimSize(dim);
    int64_t indexExtent = indicesType.getDimSize(dim);
    int64_t updateExtent = updatesType.getDimSize(dim);
    if (destExtent != indexExtent || destExtent != updateExtent) {
      return emitOpError() << "expects batch dimension #" << dim
                           << " to have the same extent in the destination, "
                              "the indices and the updates, but got "
                           << extentToString(destExtent) << ", "
                           << extentToString(indexExtent) << " and "
                           << extentToString(updateExtent);
    }
  }
  if (updatesType.getDimSize(batchDims) != indicesType.getDimSize(batchDims)) {
    return emitOpError()
           << "expects indices and updates to have the same number of windows, "
              "but got "
           << extentToString(indicesType.getDimSize(batchDims)) << " and "
           << extentToString(updatesType.getDimSize(batchDims));
  }
  for (int64_t dim = batchDims; dim < rank; ++dim) {
    int64_t window = updatesType.getDimSize(dim + 1);
    int64_t extent = destType.getDimSize(dim);
    if (!ShapedType::isDynamic(window) && !ShapedType::isDynamic(extent) &&
        window > extent) {
      return emitOpError() << "expects the window extent " << window
                           << " in dimension #" << dim
                           << " not to exceed the destination extent "
                           << extent;
    }
  }

  // The arithmetic combiners do not apply to booleans.
  ScatterCombiner combiner = getCombiner();
  if (combiner != ScatterCombiner::Replace &&
      combiner != ScatterCombiner::Custom) {
    for (Value dest : getDests()) {
      if (cast<RankedTensorType>(dest.getType())
              .getElementType()
              .isInteger(1)) {
        return emitOpError()
               << "expects the " << stringifyScatterCombiner(combiner)
               << " combiner to have a floating-point or "
                  "integer element type";
      }
    }
  }
  return success();
}

LogicalResult ScatterOp::verifyRegions() {
  bool custom = getCombiner() == ScatterCombiner::Custom;
  if (!custom) {
    if (!getBody().empty()) {
      return emitOpError() << "expects no body for the "
                           << stringifyScatterCombiner(getCombiner())
                           << " combiner";
    }
    return success();
  }
  if (getBody().empty()) {
    return emitOpError("expects a body for the custom combiner");
  }
  Block &block = getBody().front();
  // The body may end with a terminator of another dialect.
  auto yield = block.empty() ? nullptr : dyn_cast<YieldOp>(block.back());
  if (!yield) {
    return emitOpError("expects the body to end with nv_tensor_ir.yield");
  }
  unsigned count = getNumDests();
  if (block.getNumArguments() != 2 * count) {
    return emitOpError() << "expects the body to have " << 2 * count
                         << " arguments (the current values, then the "
                            "updates), but got "
                         << block.getNumArguments();
  }
  if (yield.getNumOperands() != count) {
    return emitOpError() << "expects the body to yield " << count
                         << " values, but got " << yield.getNumOperands();
  }
  // The op is pure, so erasing an unused scatter must not drop effects of its
  // body.
  Operation *effectful = nullptr;
  block.walk([&](Operation *nested) {
    if (isMemoryEffectFree(nested)) {
      return WalkResult::advance();
    }
    effectful = nested;
    return WalkResult::interrupt();
  });
  if (effectful) {
    return emitOpError() << "expects the body to have no memory effects, but "
                         << effectful->getName() << " may have some";
  }
  for (unsigned i = 0; i < count; ++i) {
    Type elementType =
        cast<RankedTensorType>(getDests()[i].getType()).getElementType();
    if (elementType.isSignedInteger() || elementType.isUnsignedInteger()) {
      elementType =
          IntegerType::get(getContext(), elementType.getIntOrFloatBitWidth());
    }
    for (unsigned argument : {i, i + count}) {
      if (block.getArgument(argument).getType() != elementType) {
        return emitOpError() << "expects body argument #" << argument
                             << " to have type " << elementType << ", but got "
                             << block.getArgument(argument).getType();
      }
    }
    if (yield.getOperand(i).getType() != elementType) {
      return emitOpError() << "expects yielded value #" << i << " to have type "
                           << elementType << ", but got "
                           << yield.getOperand(i).getType();
    }
  }
  return success();
}
