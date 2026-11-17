// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Support/TCutegen.h"

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Ptr/IR/PtrDialect.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

#include <optional>

using namespace mlir;
using namespace mlir::nv_tensor_ir;

// ODS-generated definitions.
#include "tensor_ir/Dialect/TensorDialect.cpp.inc"
#include "tensor_ir/Dialect/TensorOpInterfaces.cpp.inc"

namespace mlir::nv_tensor_ir {

tcutegen::Shape getShapeRef(RankedTensorType tensorType) {
  tcutegen::Shape shape;
  for (int64_t dim : tensorType.getShape()) {
    if (ShapedType::isDynamic(dim)) {
      shape.appendDynamic();
    } else {
      shape.append(dim);
    }
  }
  return shape;
}

} // namespace mlir::nv_tensor_ir

LogicalResult TensorIRDialect::verifyOperationAttribute(Operation *op,
                                                        NamedAttribute attr) {
  StringRef name = attr.getName().strref();
  if (name == getEntrypointMetadataAttrName()) {
    if (isa<GraphOp>(op) || !isa<FunctionOpInterface>(op) ||
        !isa<EntrypointMetadataAttr>(attr.getValue())) {
      return op->emitOpError("expects entrypoint_metadata on a host function");
    }
    return success();
  }
  if (name == getNativeEntrypointsAttrName()) {
    auto entries = dyn_cast<ArrayAttr>(attr.getValue());
    if (!isa<ModuleOp>(op) || !entries ||
        !llvm::all_of(entries, llvm::IsaPred<EntrypointMetadataAttr>)) {
      return op->emitOpError(
          "expects host_entrypoints to contain entrypoint metadata records");
    }
    return success();
  }
  if (name == getKernelMetadataAttrName()) {
    if (isa<GraphOp>(op) || !isa<FunctionOpInterface>(op) ||
        !isa<KernelMetadataAttr>(attr.getValue())) {
      return op->emitOpError("expects kernel_metadata on a device kernel");
    }
    return success();
  }
  if (name == getCudaTileCompilationAttrName()) {
    if (!isa<ModuleOp>(op) || !isa<CudaTileCompilationAttr>(attr.getValue())) {
      return op->emitOpError(
          "expects cuda_tile_compilation to be a CUDA Tile compilation "
          "attribute on a module");
    }
    return success();
  }
  return success();
}

static LogicalResult verifyTensorSignatureAttribute(Operation *op, Type type,
                                                    NamedAttribute attr,
                                                    bool isInput) {
  StringRef attrName = attr.getName().strref();
  StringRef displayName = attrName.rsplit('.').second;
  auto tensorType = dyn_cast<RankedTensorType>(type);

  auto requireTensorType = [&]() -> LogicalResult {
    if (tensorType) {
      return success();
    }
    return op->emitError()
           << "expects " << displayName
           << " attribute to be applied to tensor type, but got " << type;
  };

  if (attrName == TensorIRDialect::getMemLayoutAttrName()) {
    auto layout = dyn_cast<MemLayoutAttr>(attr.getValue());
    if (!layout) {
      return op->emitOpError()
             << "expects mem_layout is `#nv_tensor_ir.mem_layout`, but got "
             << attr.getValue();
    }
    // Bufferized function arguments carry their strides in the memref type.
    if (isa<MemRefType>(type)) {
      if (layout.hasStrides()) {
        return op->emitError()
               << "expects mem_layout on a memref to carry no strides, but got "
               << layout;
      }
      return success();
    }
    if (failed(requireTensorType())) {
      return failure();
    }
    if (!layout.hasStrides()) {
      return success();
    }

    // Strides describe a nonempty tensor with one stride per dimension.
    ArrayRef<int64_t> shape = tensorType.getShape();
    if (layout.getStrides().size() != shape.size() ||
        llvm::is_contained(shape, 0)) {
      return op->emitError()
             << "expects mem_layout strides to be valid for corresponding "
                "shape "
             << tensorType << ", but got " << layout;
    }

    // Reject stride=0 on input dimensions with shape != 1. Outputs are
    // unrestricted because their storage may intentionally represent a
    // broadcasted destination.
    if (isInput) {
      for (auto [stride, extent] :
           llvm::zip_equal(layout.getStrides(), shape)) {
        if (stride == 0 && extent != 1) {
          return op->emitError()
                 << "stride=0 is not allowed in graph input mem_layout on a "
                    "non-shape-1 dim (use shape=1 and an explicit broadcast "
                    "op instead), but got "
                 << layout << " with shape " << tensorType;
        }
      }
    }
    return success();
  }

  if (attrName == TensorIRDialect::getCostAttrName()) {
    if (failed(requireTensorType())) {
      return failure();
    }
    auto cost = dyn_cast<IntegerAttr>(attr.getValue());
    if (!cost) {
      return op->emitOpError()
             << "expects cost is `IntegerAttr`, but got " << attr.getValue();
    }
    int64_t costValue = cost.getInt();
    if (costValue != -1 && (costValue < 1 || costValue > 10)) {
      return op->emitError()
             << "expects cost to be -1 or between 1-10, but got " << costValue;
    }
    return success();
  }

  if (attrName == TensorIRDialect::getIterSpaceMapAttrName()) {
    if (failed(requireTensorType())) {
      return failure();
    }
    if (!isa<AffineMapAttr>(attr.getValue())) {
      return op->emitOpError()
             << "expects iter_space_map is `AffineMapAttr`, but got "
             << attr.getValue();
    }
    return success();
  }

  if (attrName == TensorIRDialect::getAllowTMAAttrName()) {
    // Memref arguments in bufferized functions also carry allow_tma attributes.
    if (!isa<MemRefType>(type) && failed(requireTensorType())) {
      return failure();
    }
    if (!isa<BoolAttr>(attr.getValue())) {
      return op->emitOpError()
             << "expects allow_tma is `BoolAttr`, but got " << attr.getValue();
    }
    return success();
  }

  if (attrName == TensorIRDialect::getIterSpaceIdAttrName()) {
    if (failed(requireTensorType())) {
      return failure();
    }
    if (!isa<IntegerAttr>(attr.getValue())) {
      return op->emitOpError()
             << "expects iter_space_id is `IntegerAttr`, but got "
             << attr.getValue();
    }
    return success();
  }

  if (attrName == TensorIRDialect::getIterSpaceIdsAttrName()) {
    if (failed(requireTensorType())) {
      return failure();
    }
    if (!isa<DenseI32ArrayAttr>(attr.getValue())) {
      return op->emitOpError()
             << "expects iter_space_ids is `DenseI32ArrayAttr`, but got "
             << attr.getValue();
    }
    return success();
  }

  if (attrName == TensorIRDialect::getIterSpaceDimDomainsAttrName()) {
    if (failed(requireTensorType())) {
      return failure();
    }
    if (!isa<IterSpaceDimDomainsAttr>(attr.getValue())) {
      return op->emitOpError() << "expects iter_space_dim_domains is "
                                  "`IterSpaceDimDomainsAttr`, but got "
                               << attr.getValue();
    }
    return success();
  }

  if (attrName == TensorIRDialect::getRuntimeContextAttrName()) {
    if (!isInput || !isa<UnitAttr>(attr.getValue())) {
      return op->emitOpError()
             << "expects runtime_context to be a unit attribute on an argument";
    }
    return success();
  }

  return op->emitOpError() << "does not support TensorIR signature attribute `"
                           << attrName << "`";
}

void TensorIRDialect::initialize() {
  registerTypes();

  addAttributes<
#define GET_ATTRDEF_LIST
#include "tensor_ir/Dialect/TensorAttrs.cpp.inc"
      >();

  addOperations<
#define GET_OP_LIST
#include "tensor_ir/Dialect/TensorOps.cpp.inc"
      >();
}

LogicalResult
TensorIRDialect::verifyRegionArgAttribute(Operation *op, unsigned regionIndex,
                                          unsigned argIndex,
                                          NamedAttribute argAttr) {
  auto function = cast<FunctionOpInterface>(op);
  assert(regionIndex == 0 && "function arguments must belong to region zero");
  return verifyTensorSignatureAttribute(
      op, function.getArgumentTypes()[argIndex], argAttr, /*isInput=*/true);
}

LogicalResult TensorIRDialect::verifyRegionResultAttribute(
    Operation *op, unsigned regionIndex, unsigned resultIndex,
    NamedAttribute resultAttr) {
  auto function = cast<FunctionOpInterface>(op);
  assert(regionIndex == 0 && "function results must belong to region zero");
  return verifyTensorSignatureAttribute(op,
                                        function.getResultTypes()[resultIndex],
                                        resultAttr, /*isInput=*/false);
}

DenseI8ResourceElementsAttr ModuleInfo::getNativeHostObject() const {
  return module->getAttrOfType<DenseI8ResourceElementsAttr>(
      TensorIRDialect::getNativeObjectAttrName());
}

ArrayAttr ModuleInfo::getNativeEntrypoints() const {
  return module->getAttrOfType<ArrayAttr>(
      TensorIRDialect::getNativeEntrypointsAttrName());
}

StringAttr ModuleInfo::getNativeTriple() const {
  return module->getAttrOfType<StringAttr>(
      TensorIRDialect::getNativeTripleAttrName());
}

CudaTileCompilationAttr ModuleInfo::getCudaTileCompilation() const {
  return module->getAttrOfType<CudaTileCompilationAttr>(
      TensorIRDialect::getCudaTileCompilationAttrName());
}

/// Parses a `TensorSourceAttr` offset: an integer literal or a `poly`
/// attribute.
static ParseResult parseOffset(AsmParser &parser, PolyExprAttr &offset) {
  int64_t constant;
  OptionalParseResult parsed = parser.parseOptionalInteger(constant);
  if (!parsed.has_value()) {
    return parser.parseAttribute(offset);
  }
  if (failed(*parsed)) {
    return failure();
  }
  offset = PolyExprAttr::getConstant(parser.getContext(), constant);
  return success();
}

/// Prints a constant offset as an integer literal, else as a `poly` attribute.
static void printOffset(AsmPrinter &printer, PolyExprAttr offset) {
  if (std::optional<int64_t> constant = offset.getConstantValue()) {
    printer << *constant;
  } else {
    printer << offset;
  }
}

#define GET_ATTRDEF_CLASSES
#include "tensor_ir/Dialect/TensorAttrs.cpp.inc"

//===----------------------------------------------------------------------===//
// MemLayoutAttr
//===----------------------------------------------------------------------===//

static constexpr int32_t kDefaultStrideWidth = 32;

MemLayoutAttr
nv_tensor_ir::MemLayoutAttr::get(MLIRContext *context,
                                 ArrayRef<int64_t> strides,
                                 std::optional<int64_t> alignment) {
  SmallVector<int64_t> divisibility(strides.size(), 1);
  SmallVector<int32_t> widths(strides.size(), kDefaultStrideWidth);
  return get(context, strides, divisibility, widths, alignment);
}

bool nv_tensor_ir::MemLayoutAttr::isDynamicStride(size_t dim) const {
  return ShapedType::isDynamic(getStrides()[dim]);
}

tcutegen::Stride nv_tensor_ir::MemLayoutAttr::getCuteStride() const {
  tcutegen::detail::RecursiveDimValues dims;
  for (size_t dim = 0, rank = getStrides().size(); dim < rank; ++dim) {
    dims.emplace_back(
        isDynamicStride(dim)
            ? tcutegen::detail::DimValue::getDynamic(getDivisibility()[dim],
                                                     getWidths()[dim])
            : tcutegen::detail::DimValue::getStatic(getStrides()[dim]));
  }
  return tcutegen::Stride(std::move(dims));
}

LogicalResult nv_tensor_ir::MemLayoutAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, ArrayRef<int64_t> strides,
    ArrayRef<int64_t> divisibility, ArrayRef<int32_t> widths,
    std::optional<int64_t> alignment) {
  if (divisibility.size() != strides.size() ||
      widths.size() != strides.size()) {
    return emitError() << "expects one divisor and one width per stride";
  }
  if (strides.empty() && !alignment) {
    return emitError() << "expects strides or an alignment";
  }
  if (alignment && *alignment < 1) {
    return emitError() << "expects alignment >= 1, but got " << *alignment;
  }
  for (auto [stride, divisor, width] :
       llvm::zip_equal(strides, divisibility, widths)) {
    if (!ShapedType::isDynamic(stride)) {
      if (stride < 0) {
        return emitError() << "expects non-negative static strides, but got "
                           << stride;
      }
      if (divisor != 1 || width != kDefaultStrideWidth) {
        return emitError()
               << "expects a static stride to carry no divisor or width";
      }
      continue;
    }
    if (divisor < 1 || !llvm::isPowerOf2_64(divisor)) {
      return emitError() << "expects a dynamic stride divisor to be a "
                            "positive power of two, but got "
                         << divisor;
    }
    if (width != 32 && width != 64) {
      return emitError()
             << "expects a dynamic stride width of 32 or 64, but got " << width;
    }
  }
  return success();
}

/// Parses one stride: an integer, `?`, or `?<entry, ...>` where an entry is a
/// signless integer type (the width) or `div = N`.
static ParseResult parseStride(AsmParser &parser,
                               SmallVectorImpl<int64_t> &strides,
                               SmallVectorImpl<int64_t> &divisibility,
                               SmallVectorImpl<int32_t> &widths) {
  if (failed(parser.parseOptionalQuestion())) {
    int64_t stride;
    if (parser.parseInteger(stride)) {
      return failure();
    }
    if (stride < 0) {
      return parser.emitError(parser.getCurrentLocation())
             << "expects non-negative static strides, but got " << stride;
    }
    strides.push_back(stride);
    divisibility.push_back(1);
    widths.push_back(kDefaultStrideWidth);
    return success();
  }
  int64_t divisor = 1;
  int32_t width = kDefaultStrideWidth;
  if (succeeded(parser.parseOptionalLess())) {
    bool hasDivisor = false;
    bool hasWidth = false;
    auto parseEntry = [&]() -> ParseResult {
      SMLoc loc = parser.getCurrentLocation();
      if (succeeded(parser.parseOptionalKeyword("div"))) {
        if (hasDivisor) {
          return parser.emitError(loc, "duplicate stride divisor");
        }
        hasDivisor = true;
        return failure(parser.parseEqual() || parser.parseInteger(divisor));
      }
      Type type;
      if (parser.parseType(type)) {
        return failure();
      }
      auto integer = dyn_cast<IntegerType>(type);
      if (!integer || !integer.isSignless()) {
        return parser.emitError(
            loc, "expected a signless integer stride width or `div`");
      }
      if (hasWidth) {
        return parser.emitError(loc, "duplicate stride width");
      }
      hasWidth = true;
      width = integer.getWidth();
      return success();
    };
    if (parser.parseCommaSeparatedList(parseEntry) || parser.parseGreater()) {
      return failure();
    }
  }
  strides.push_back(ShapedType::kDynamic);
  divisibility.push_back(divisor);
  widths.push_back(width);
  return success();
}

Attribute nv_tensor_ir::MemLayoutAttr::parse(AsmParser &parser, Type) {
  SmallVector<int64_t> strides;
  SmallVector<int64_t> divisibility;
  SmallVector<int32_t> widths;
  std::optional<int64_t> alignment;
  bool hasStrides = false;
  auto parseField = [&]() -> ParseResult {
    SMLoc loc = parser.getCurrentLocation();
    StringRef keyword;
    if (parser.parseKeyword(&keyword) || parser.parseEqual()) {
      return failure();
    }
    if (keyword == "strides") {
      if (hasStrides) {
        return parser.emitError(loc, "duplicate mem_layout strides");
      }
      hasStrides = true;
      return parser.parseCommaSeparatedList(
          AsmParser::Delimiter::Square,
          [&]() { return parseStride(parser, strides, divisibility, widths); });
    }
    if (keyword == "alignment") {
      if (alignment) {
        return parser.emitError(loc, "duplicate mem_layout alignment");
      }
      int64_t value;
      if (parser.parseInteger(value)) {
        return failure();
      }
      alignment = value;
      return success();
    }
    return parser.emitError(loc, "expected `strides` or `alignment`");
  };
  if (parser.parseLess() || parser.parseCommaSeparatedList(parseField) ||
      parser.parseGreater()) {
    return {};
  }
  return parser.getChecked<MemLayoutAttr>(parser.getContext(), strides,
                                          divisibility, widths, alignment);
}

void nv_tensor_ir::MemLayoutAttr::print(AsmPrinter &printer) const {
  printer << "<";
  if (hasStrides()) {
    printer << "strides = [";
    for (size_t dim = 0, rank = getStrides().size(); dim < rank; ++dim) {
      if (dim != 0) {
        printer << ", ";
      }
      if (!isDynamicStride(dim)) {
        printer << getStrides()[dim];
        continue;
      }
      printer << "?";
      int32_t width = getWidths()[dim];
      int64_t divisor = getDivisibility()[dim];
      if (width == kDefaultStrideWidth && divisor == 1) {
        continue;
      }
      printer << "<";
      if (width != kDefaultStrideWidth) {
        printer << "i" << width;
      }
      if (divisor != 1) {
        if (width != kDefaultStrideWidth) {
          printer << ", ";
        }
        printer << "div = " << divisor;
      }
      printer << ">";
    }
    printer << "]";
  }
  if (std::optional<int64_t> alignment = getAlignment()) {
    if (hasStrides()) {
      printer << ", ";
    }
    printer << "alignment = " << *alignment;
  }
  printer << ">";
}
