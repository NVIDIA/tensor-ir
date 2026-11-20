// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Dialect/TensorIRAttrs.h"
#include "tensor_ir/Options/OptionsEnums.h"
#include "tensor_ir/Support/TCutegen.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectImplementation.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/Debug.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>

#define DEBUG_TYPE "tensor-layout-attrs"

// ODS-generated definitions.
#include "tensor_ir/Dialect/TensorAttrInterfaces.cpp.inc"

namespace mlir::nv_tensor_ir {

namespace tcg = mlir::nv_tensor_ir::tcutegen;

namespace {

constexpr int64_t kDynamic = mlir::ShapedType::kDynamic;

} // namespace

LogicalResult
CudaTileBinaryAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                           DenseI8ResourceElementsAttr data,
                           CudaTileBinaryFormat format, StringRef target,
                           DenseI32ArrayAttr bytecodeVersion) {
  if (!data || data.getType().getRank() != 1 ||
      data.getType().getNumElements() == 0) {
    return emitError()
           << "CUDA Tile binary requires a nonempty rank-one i8 resource";
  }
  if (target.empty()) {
    return emitError() << "CUDA Tile binary target must be nonempty";
  }
  if (bytecodeVersion) {
    auto version = bytecodeVersion.asArrayRef();
    if (format != CudaTileBinaryFormat::TileIR || version.size() != 3 ||
        version[0] < 0 || version[0] > 255 || version[1] < 0 ||
        version[1] > 255 || version[2] < 0 || version[2] > 65535) {
      return emitError() << "TileIR bytecode version requires uint8 "
                            "major/minor and uint16 tag components";
    }
  }
  return success();
}

/// Kernel signatures may carry host-computed views, whose offsets are either
/// dynamic or fit in signed i32. Entrypoint memrefs have static zero offsets.
static LogicalResult
verifyLogicalSignature(function_ref<InFlightDiagnostic()> emitError,
                       FunctionType signature, bool allowOffsets) {
  SmallVector<Type> arguments(signature.getInputs());
  llvm::append_range(arguments, signature.getResults());
  for (Type type : arguments) {
    auto memref = dyn_cast<MemRefType>(type);
    Type elementType = memref ? memref.getElementType() : type;
    bool nativeInteger =
        (isa<IndexType>(elementType) ||
         (elementType.isSignlessInteger() &&
          llvm::is_contained(ArrayRef<unsigned>{1, 8, 16, 32, 64},
                             elementType.getIntOrFloatBitWidth())));
    if (!isValidElementType(elementType) && !nativeInteger) {
      return emitError() << "logical signature requires supported scalar or "
                            "memref element types";
    }
    if (!memref) {
      continue;
    }
    auto layout = memref.getLayout();
    auto strided = dyn_cast<StridedLayoutAttr>(layout);
    if (!strided && !layout.isIdentity()) {
      return emitError() << "logical memref layout must be identity or strided";
    }
    int64_t offset = strided ? strided.getOffset() : 0;
    if (allowOffsets && !ShapedType::isDynamic(offset) &&
        (offset < INT32_MIN || offset > INT32_MAX)) {
      return emitError()
             << "logical kernel memref offset must fit in signed i32";
    }
    if (!allowOffsets && offset != 0) {
      return emitError()
             << "logical memref layout must have static zero offset";
    }
    if (strided && llvm::any_of(strided.getStrides(), [](int64_t stride) {
          return stride < 0 && !ShapedType::isDynamic(stride);
        })) {
      return emitError()
             << "logical memref strides must be non-negative or dynamic";
    }
  }
  return success();
}

LogicalResult
KernelMetadataAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                           StringRef kernelName, FunctionType signature,
                           bool usesPDL, DenseI32ArrayAttr staticGrid) {
  if (kernelName.empty()) {
    return emitError() << "kernel name must be nonempty";
  }
  if (staticGrid && (staticGrid.size() != 3 ||
                     llvm::any_of(staticGrid.asArrayRef(),
                                  [](int32_t dim) { return dim < 1; }))) {
    return emitError()
           << "static grid must have three dimensions of at least one";
  }
  return verifyLogicalSignature(emitError, signature, /*allowOffsets=*/true);
}

LogicalResult
CudaTileCompilationAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                CudaTileBinaryAttr binary, ArrayAttr kernels,
                                StringAttr remarks) {
  if (!binary) {
    return emitError() << "CUDA Tile compilation requires a binary";
  }
  if (!kernels || !llvm::all_of(kernels, llvm::IsaPred<KernelMetadataAttr>)) {
    return emitError() << "CUDA Tile compilation requires an array of kernel "
                          "metadata records";
  }
  return success();
}

LogicalResult
EntrypointMetadataAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                               StringRef name, FunctionType signature) {
  if (name.empty()) {
    return emitError() << "entrypoint name must be nonempty";
  }
  return verifyLogicalSignature(emitError, signature, /*allowOffsets=*/false);
}

bool isValidElementType(Type type) {
  if (auto intTy = dyn_cast<IntegerType>(type)) {
    if (intTy.getWidth() == 1) {
      return true;
    }
    if (intTy.isSignless()) {
      return false;
    }
    switch (intTy.getWidth()) {
    case 8:
    case 16:
    case 32:
    case 64:
      return true;
    default:
      return false;
    }
  }
  return isa<FloatType>(type);
}

bool isArithmeticFloatType(Type type) {
  return isa<Float16Type, BFloat16Type, Float32Type, Float64Type,
             Float8E4M3FNType, Float8E5M2Type>(type);
}

Type getComputeElementType(Type elementType) {
  if (isArithmeticFloatType(elementType) &&
      cast<FloatType>(elementType).getWidth() < 32) {
    return Float32Type::get(elementType.getContext());
  }
  return elementType;
}

namespace {

/// Calculate product of dimension sizes, yields one for an empty range.
/// Returns `kDynamic` if any sizes are non-positive.
int64_t product(ArrayRef<int64_t> values) {
  if (llvm::any_of(values, [](int64_t v) { return v <= 0; })) {
    return kDynamic;
  }
  return std::accumulate(values.begin(), values.end(), int64_t(1),
                         std::multiplies<int64_t>());
}

/// Calculate the number of runtime-backed dynamic values in a cutegen layout.
/// Dynamic shape leaves with static zero stride are logical broadcast extents
/// and do not consume a runtime value from the source tensor descriptor.
size_t countDynamicSizes(const tcg::Layout &layout) {
  using RecursiveDimValue = tcg::detail::RecursiveDimValue;
  std::function<size_t(const RecursiveDimValue &, const RecursiveDimValue &)>
      countDynamic = [&](const RecursiveDimValue &shape,
                         const RecursiveDimValue &stride) {
        assert(shape.isLeaf() == stride.isLeaf() &&
               "layout shape and stride must be congruent");
        if (!shape.isLeaf()) {
          assert(shape.getValues().size() == stride.getValues().size() &&
                 "layout shape and stride must be congruent");
          size_t count = 0;
          for (auto [shapePart, stridePart] :
               llvm::zip_equal(shape.getValues(), stride.getValues())) {
            count += countDynamic(shapePart, stridePart);
          }
          return count;
        }

        bool isLogicalBroadcast =
            !shape.isStatic() && stride.isStatic() && stride.as_int() == 0;
        return static_cast<size_t>(!shape.isStatic() && !isLogicalBroadcast) +
               static_cast<size_t>(!stride.isStatic());
      };

  size_t count = 0;
  for (auto [shape, stride] : llvm::zip_equal(layout.shape().getValues(),
                                              layout.stride().getValues())) {
    count += countDynamic(shape, stride);
  }
  return count;
}

SmallVector<int32_t> getIdentityDynamicValueMapping(const tcg::Layout &layout) {
  SmallVector<int32_t> result(countDynamicSizes(layout));
  std::iota(result.begin(), result.end(), 0);
  return result;
}

/// Build an iteration space that is compatible with every input shape.
/// Example: (128,4) and (4,128) have a common iteration space of (4,32,4).
llvm::FailureOr<SmallVector<int64_t>>
getCommonIterationSpace(SmallVector<SmallVector<int64_t>> shapes) {
  SmallVector<int64_t> result;
  while (!shapes[0].empty()) {
    // Select smallest shape size at each iteration.
    // Negative size denotes a dynamic dimension.
    int64_t div = shapes[0].back();
    for (const auto &shape : shapes) {
      if (!shape.empty()) {
        div = std::min(div, shape.back());
      }
    }
    result.push_back(div);
    bool expectDynamic = div <= 0;

    // Update the remaining parts vector.
    for (auto &shape : shapes) {
      if (shape.empty()) {
        continue;
      }
      // If the current dimension is dynamic, expect all shapes to be dynamic.
      // Otherwise, the dimension must be divisible by the current size.
      int64_t size = shape.back();
      bool isDynamic = size <= 0;
      if (expectDynamic ? !isDynamic : isDynamic || size % div != 0) {
        return llvm::failure();
      }
      // Reduce the dimension size or remove it.
      if (size != div) {
        shape.back() /= div;
      } else {
        shape.pop_back();
      }
    }
  }

  // Add remaining unit dimensions (if present).
  int unitDims = 0;
  for (const auto &shape : shapes) {
    if (product(shape) != 1) {
      return llvm::failure();
    }
    unitDims = std::max(unitDims, static_cast<int>(shape.size()));
  }
  while (unitDims--) {
    result.push_back(1);
  }

  // The resulting shape which was built in reverse order, fix it.
  std::reverse(result.begin(), result.end());
  return result;
}

/// Apply a function to each underlying source and return as a vector.
llvm::FailureOr<SmallVector<LayoutSourceAttrInterface>>
mapSources(ArrayRef<LayoutSourceAttrInterface> sources,
           const std::function<LayoutSourceAttrInterface(
               const LayoutSourceAttrInterface &)> &fn) {
  SmallVector<LayoutSourceAttrInterface> newSources;
  newSources.reserve(sources.size());
  for (const auto &src : sources) {
    LayoutSourceAttrInterface newSrc = fn(src);
    if (!newSrc) {
      return llvm::failure();
    }
    newSources.push_back(newSrc);
  }
  return newSources;
}

/// Find the boundary whose trailing dimensions have the requested product.
/// Return the rank for an empty trailing range.
llvm::FailureOr<size_t> findDimensionWithSuffixProduct(ArrayRef<int64_t> shape,
                                                       int64_t product) {
  int64_t accum = 1;
  for (size_t i = shape.size(); i > 0; --i) {
    if (product == accum) {
      return i;
    }
    accum *= shape[i - 1];
  }
  if (product == accum) {
    return 0;
  }
  return llvm::failure();
}

/// Compose a layout with a target shape in logical order. Coalesced source and
/// target modes are consumed from fastest to slowest, then the target modes are
/// restored to their original order.
tcg::Layout composition(const tcg::Layout &layout, const tcg::Shape &target) {
  tcg::Layout coalesced = tcg::coalesce(layout);
  if (tcg::has_error(coalesced)) {
    return coalesced;
  }

  std::vector<tcg::Layout> result;
  std::vector<tcg::Layout> mode;
  auto appendMode = [&]() {
    if (mode.size() == 1) {
      result.push_back(mode[0]);
    } else if (mode.size() > 1) {
      std::reverse(mode.begin(), mode.end());
      result.push_back(tcg::make_layout(mode));
    }
  };

  size_t layoutRemaining = tcg::rank(coalesced);
  size_t targetRemaining = tcg::rank(target);
  std::optional<tcg::Layout> layoutPart;
  std::optional<tcg::Shape> targetPart;

  while ((layoutPart.has_value() || layoutRemaining > 0) &&
         (targetPart.has_value() || targetRemaining > 0)) {
    if (!layoutPart.has_value()) {
      layoutPart = tcg::get(coalesced, --layoutRemaining);
    }
    if (!targetPart.has_value()) {
      appendMode();
      mode.clear();
      targetPart = *std::next(target.begin(), --targetRemaining);
    }

    if (tcg::is_static(*targetPart)) {
      if (!tcg::is_static(layoutPart->shape())) {
        LLVM_DEBUG(llvm::dbgs()
                   << "Composition failed: current layout is dynamic\n");
        return tcg::Layout(tcg::CgErrorT{});
      }

      int64_t layoutSize = tcg::static_size(layoutPart->shape());
      int64_t targetSize = tcg::static_size(*targetPart);
      if (layoutSize <= targetSize) {
        if (targetSize % layoutSize != 0) {
          LLVM_DEBUG(llvm::dbgs() << "Composition failed: target size is not "
                                     "divisible by layout size\n");
          return tcg::Layout(tcg::CgErrorT{});
        }
        mode.push_back(*layoutPart);
        layoutPart = std::nullopt;
        targetPart =
            layoutSize != targetSize
                ? std::make_optional(tcg::Shape(targetSize / layoutSize))
                : std::nullopt;
      } else {
        if (layoutSize % targetSize != 0) {
          LLVM_DEBUG(llvm::dbgs() << "Composition failed: layout size is not "
                                     "divisible by target size\n");
          return tcg::Layout(tcg::CgErrorT{});
        }
        if (!tcg::is_static(layoutPart->stride())) {
          LLVM_DEBUG(llvm::dbgs() << "Composition failed: layout stride is "
                                     "dynamic\n");
          return tcg::Layout(tcg::CgErrorT{});
        }
        int64_t stride = tcg::static_size(layoutPart->stride());
        mode.emplace_back(tcg::Shape(targetSize),
                          tcg::Stride(targetSize > 1 ? stride : 0));
        layoutPart = tcg::Layout(tcg::Shape(layoutSize / targetSize),
                                 tcg::Stride(stride * targetSize));
        targetPart = std::nullopt;
      }
    } else {
      if (tcg::is_static(layoutPart->shape())) {
        LLVM_DEBUG(llvm::dbgs()
                   << "Composition failed: current layout is static\n");
        return tcg::Layout(tcg::CgErrorT{});
      }
      mode.push_back(*layoutPart);
      layoutPart = std::nullopt;
      targetPart = std::nullopt;
    }
  }

  bool layoutHasLeadingDimensions = false;
  while (layoutRemaining > 0) {
    const tcg::Layout part = tcg::get(coalesced, --layoutRemaining);
    bool hasUnitSize =
        tcg::is_static(part.shape()) && tcg::static_size(part.shape()) == 1;
    layoutHasLeadingDimensions |= !hasUnitSize;
  }

  bool targetHasLeadingDimensions = false;
  int unitDimensionCount = 0;
  while (targetRemaining > 0) {
    const tcg::Shape part = *std::next(target.begin(), --targetRemaining);
    bool hasUnitSize = tcg::is_static(part) && tcg::static_size(part) == 1;
    targetHasLeadingDimensions |= !hasUnitSize;
    unitDimensionCount += hasUnitSize;
  }

  if (layoutPart.has_value() || layoutHasLeadingDimensions ||
      targetPart.has_value() || targetHasLeadingDimensions) {
    LLVM_DEBUG(llvm::dbgs()
               << "Composition failed: mismatching layout and target sizes\n");
    return tcg::Layout(tcg::CgErrorT{});
  }

  appendMode();
  while (unitDimensionCount--) {
    result.emplace_back(tcg::Shape(1), tcg::Stride(0));
  }
  std::reverse(result.begin(), result.end());
  return tcg::make_layout(result);
}

} // namespace

bool isTensorType(Type type) {
  auto tensorType = dyn_cast<RankedTensorType>(type);
  if (!tensorType || !isValidElementType(tensorType.getElementType())) {
    return false;
  }
  Attribute encoding = tensorType.getEncoding();
  if (!encoding) {
    return true;
  }
  return false;
}

//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// PolyExprAttr
//===----------------------------------------------------------------------===//

namespace {

/// The CSR arrays of a canonical polynomial, as stored in PolyExprAttr.
struct PolyExprArrays {
  SmallVector<int64_t> coefficients;
  SmallVector<uint32_t> offsets{0};
  SmallVector<uint32_t> variables;
  SmallVector<uint32_t> exponents;
};

} // namespace

/// Flattens `expr` into `arrays`. Fails if a coefficient does not fit in
/// `int64_t`.
static LogicalResult flattenPolyExpr(PolyExpr expr, PolyExprArrays &arrays) {
  for (PolyExpr::Term term : expr) {
    if (term.coefficient < std::numeric_limits<int64_t>::min() ||
        term.coefficient > std::numeric_limits<int64_t>::max()) {
      return failure();
    }
    arrays.coefficients.push_back(static_cast<int64_t>(term.coefficient));
    for (const Power &power : term.powers) {
      arrays.variables.push_back(power.variable);
      arrays.exponents.push_back(power.exponent);
    }
    arrays.offsets.push_back(arrays.variables.size());
  }
  return success();
}

/// Converts the CSR arrays to a polynomial in `context`. The result is
/// canonicalized, whatever the order of the input.
static PolyExpr buildPolyExpr(PolyExprContext &context,
                              ArrayRef<int64_t> coefficients,
                              ArrayRef<uint32_t> offsets,
                              ArrayRef<uint32_t> variables,
                              ArrayRef<uint32_t> exponents) {
  PolyExpr::Storage storage;
  for (int64_t coefficient : coefficients) {
    storage.coefficients.emplace_back(coefficient);
  }
  storage.offsets.assign(offsets.begin(), offsets.end());
  for (auto [variable, exponent] : llvm::zip_equal(variables, exponents)) {
    storage.powers.push_back({variable, exponent});
  }
  return PolyExpr::get(context, storage);
}

LogicalResult PolyExprAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                   ArrayRef<int64_t> coefficients,
                                   ArrayRef<uint32_t> offsets,
                                   ArrayRef<uint32_t> variables,
                                   ArrayRef<uint32_t> exponents) {
  if (offsets.size() != coefficients.size() + 1 || offsets.front() != 0 ||
      offsets.back() != variables.size() ||
      variables.size() != exponents.size()) {
    return emitError() << "Inconsistent polynomial storage";
  }

  // The arrays are canonical iff they are what the polynomial they describe
  // flattens to.
  PolyExprContext context;
  PolyExprArrays canonical;
  if (PolyExpr expr =
          buildPolyExpr(context, coefficients, offsets, variables, exponents);
      !expr || failed(flattenPolyExpr(expr, canonical)) ||
      canonical.coefficients != coefficients || canonical.offsets != offsets ||
      canonical.variables != variables || canonical.exponents != exponents) {
    return emitError() << "Polynomial is not in canonical form";
  }
  return success();
}

PolyExprAttr PolyExprAttr::get(MLIRContext *context, PolyExpr expr) {
  PolyExprArrays arrays;
  if (!expr || failed(flattenPolyExpr(expr, arrays))) {
    return nullptr;
  }
  return get(context, arrays.coefficients, arrays.offsets, arrays.variables,
             arrays.exponents);
}

PolyExpr PolyExprAttr::getExpr(PolyExprContext &context) const {
  return buildPolyExpr(context, getCoefficients(), getOffsets(), getVariables(),
                       getExponents());
}

PolyExprAttr PolyExprAttr::getConstant(MLIRContext *context, int64_t value) {
  if (value == 0) {
    return get(context, ArrayRef<int64_t>{}, ArrayRef<uint32_t>{0},
               ArrayRef<uint32_t>{}, ArrayRef<uint32_t>{});
  }
  return get(context, ArrayRef<int64_t>{value}, ArrayRef<uint32_t>{0, 0},
             ArrayRef<uint32_t>{}, ArrayRef<uint32_t>{});
}

std::optional<int64_t> PolyExprAttr::getConstantValue() const {
  PolyExprContext context;
  return getExpr(context).getConstantInt64();
}

Attribute PolyExprAttr::parse(AsmParser &parser, Type) {
  // The text contains `^<exponent>`, which the lexer turns into block-id-like
  // tokens that AsmParser cannot consume. Parse the raw spelling of the
  // attribute instead; the dialect parser then resumes after the attribute,
  // whatever the parser position is. Attributes are always parsed through the
  // dialect, so `parser` is a DialectAsmParser.
  StringRef spec = static_cast<DialectAsmParser &>(parser).getFullSymbolSpec();
  size_t begin = spec.find('<');
  size_t end = spec.rfind('>');
  if (begin == StringRef::npos || end == StringRef::npos || end < begin) {
    parser.emitError(parser.getNameLoc(), "expected '<' polynomial '>'");
    return {};
  }

  PolyExprContext context;
  PolyExpr expr = PolyExpr::parse(context, spec.slice(begin + 1, end).trim());
  if (!expr) {
    parser.emitError(parser.getNameLoc(), "invalid polynomial: ")
        << spec.slice(begin + 1, end).trim();
    return {};
  }
  PolyExprAttr attr = PolyExprAttr::get(parser.getContext(), expr);
  if (!attr) {
    parser.emitError(parser.getNameLoc(),
                     "polynomial coefficient does not fit in int64: ")
        << spec.slice(begin + 1, end).trim();
  }
  return attr;
}

void PolyExprAttr::print(AsmPrinter &printer) const {
  PolyExprContext context;
  printer << '<';
  getExpr(context).printStored(printer.getStream());
  printer << '>';
}

//===----------------------------------------------------------------------===//
// TensorSourceAttr
//===----------------------------------------------------------------------===//

/// Checks the TensorSourceAttr invariants on `layout` and
/// `dynamicValueMapping`. Reports a violation through `emitError` unless it is
/// null.
static LogicalResult
verifyTensorSource(llvm::function_ref<InFlightDiagnostic()> emitError,
                   StringRef layout, ArrayRef<int32_t> dynamicValueMapping) {
  auto fail = [&](const Twine &message) -> LogicalResult {
    if (emitError) {
      return emitError() << message;
    }
    return failure();
  };

  auto cgLayout = tcg::from_string<tcg::Layout>(layout);
  if (!cgLayout.has_value()) {
    return fail("Invalid layout: " + layout);
  }

  if (tcg::depth(*cgLayout) > 2) {
    return fail("Unsupported layout: " + layout);
  }

  size_t dynamicSizes = countDynamicSizes(*cgLayout);
  if (dynamicSizes != dynamicValueMapping.size()) {
    return fail("Layout has " + Twine(dynamicSizes) + " dynamic size(s) but " +
                Twine(dynamicValueMapping.size()) +
                " dynamic offset(s) provided");
  }

  if (dynamicSizes > 0) {
    SmallVector<bool> mark(dynamicSizes, false);
    for (int32_t offset : dynamicValueMapping) {
      if (size_t(offset) < dynamicSizes) {
        mark[offset] = true;
      }
    }
    bool isPermutation = llvm::all_of(mark, [](bool m) { return m; });
    if (!isPermutation) {
      return fail("Dynamic offsets must be in the range [0.." +
                  Twine(dynamicSizes) + ") and unique");
    }
  }

  return success();
}

LogicalResult
TensorSourceAttr::verify(::llvm::function_ref<InFlightDiagnostic()> emitError,
                         int32_t tensorId, PolyExprAttr offset,
                         llvm::StringRef layout,
                         ArrayRef<int32_t> dynamicValueMapping) {
  return verifyTensorSource(emitError, layout, dynamicValueMapping);
}

PolyExpr TensorSourceAttr::getOffsetExpr(PolyExprContext &context) const {
  return getOffset().getExpr(context);
}

std::optional<int64_t> TensorSourceAttr::getStaticOffset() const {
  return getOffset().getConstantValue();
}

tcg::Layout TensorSourceAttr::getCuteLayout() const {
  auto result = tcg::from_string<tcg::Layout>(getLayout());
  if (!result) {
    return tcg::Layout(tcg::CgErrorT{});
  }
  return *result;
}

SmallVector<int64_t> TensorSourceAttr::getShape() const {
  auto layout = getCuteLayout();
  const auto &shape = layout.shape();
  size_t rank = tcg::rank(shape);
  SmallVector<int64_t> result;
  result.reserve(rank);
  for (size_t i = 0; i < rank; ++i) {
    auto dim = tcg::get(shape, i);
    result.push_back(tcg::is_static(dim) ? tcg::static_size(dim) : kDynamic);
  }
  return result;
}

LayoutSourceAttrInterface
TensorSourceAttr::reshape(ArrayRef<int64_t> newShape) const {
  tcg::Shape targetShape;
  for (int64_t dim : newShape) {
    if (dim > 0) {
      targetShape.append(dim);
    } else {
      targetShape.appendDynamic();
    }
  }

  tcg::Layout result = composition(getCuteLayout(), targetShape);
  if (tcg::has_error(result)) {
    LLVM_DEBUG(llvm::dbgs() << "Cannot reshape: composition failed\n");
    return nullptr;
  }

  // An invalid reshape is not an error: layout searches may try another
  // reshape after this one fails.
  std::string layout = result.toString();
  if (failed(verifyTensorSource(/*emitError=*/nullptr, layout,
                                getDynamicValueMapping()))) {
    return nullptr;
  }
  return TensorSourceAttr::get(getContext(), getTensorId(), getOffset(), layout,
                               getDynamicValueMapping());
}

LayoutSourceAttrInterface
TensorSourceAttr::broadcast(ArrayRef<int64_t> newShape) const {
  // Check that new shape is valid.
  SmallVector<int64_t> currentShape = getShape();
  bool isValid =
      currentShape.size() == newShape.size() &&
      llvm::all_of(llvm::zip_equal(currentShape, newShape), [](auto pair) {
        auto [oldDim, newDim] = pair;
        return oldDim == newDim ||
               (oldDim == 1 && (newDim > 0 || ShapedType::isDynamic(newDim)));
      });
  if (!isValid) {
    return nullptr;
  }

  // Build resulting layout.
  auto layout = getCuteLayout();
  tcg::Shape resultShape;
  tcg::Stride resultStride;
  for (size_t i = 0; i < newShape.size(); ++i) {
    bool isExpanded = currentShape[i] == 1 && newShape[i] != 1;
    if (!isExpanded) {
      auto shapePart = *std::next(layout.shape().begin(), i);
      auto stridePart = *std::next(layout.stride().begin(), i);
      resultShape.append(std::move(shapePart));
      resultStride.append(std::move(stridePart));
      continue;
    }

    if (ShapedType::isDynamic(newShape[i])) {
      resultShape.appendDynamic();
    } else {
      resultShape.append(newShape[i]);
    }
    resultStride.append(0);
  }

  tcg::Layout newLayout(resultShape, resultStride);
  if (tcg::has_error(newLayout)) {
    return nullptr;
  }
  return TensorSourceAttr::get(getContext(), getTensorId(), getOffset(),
                               newLayout.toString(), getDynamicValueMapping());
}

LayoutSourceAttrInterface
TensorSourceAttr::transpose(ArrayRef<int64_t> permutation) const {
  // Check that permutation is valid.
  auto layout = getCuteLayout();
  size_t rank = tcg::rank(layout);

  SmallVector<bool> mark(rank);
  for (int64_t dim : permutation) {
    if (static_cast<size_t>(dim) < rank) {
      mark[dim] = true;
    }
  }
  if (permutation.size() != rank ||
      llvm::any_of(mark, [](bool m) { return !m; })) {
    return nullptr;
  }

  // Transpose the dynamic offsets, if necessary.
  SmallVector<int32_t> dynamicValueMapping(getDynamicValueMapping().begin(),
                                           getDynamicValueMapping().end());
  if (!dynamicValueMapping.empty()) {
    SmallVector<int32_t> dynamicResult(rank * 2, -1);
    auto src = dynamicValueMapping.begin();
    auto dst = dynamicResult.begin();

    // Rearrange dynamic dimensions.
    SmallVector<int32_t> dynamicDims(rank, -1);
    for (size_t i = 0; i < rank; ++i) {
      auto shape = tcg::get(layout.shape(), i);
      auto stride = tcg::get(layout.stride(), i);
      bool isLogicalBroadcast = !tcg::is_static(shape) &&
                                tcg::is_static(stride) && stride.as_int() == 0;
      if (!tcg::is_static(shape) && !isLogicalBroadcast) {
        assert(src != dynamicValueMapping.end() &&
               "Incorrect dynamic value mapping");
        dynamicDims[i] = *src++;
      }
    }
    for (size_t idx : permutation) {
      *dst++ = dynamicDims[idx];
    }

    // Rearrange dynamic strides.
    SmallVector<int32_t> dynamicStrides(rank, -1);
    for (size_t i = 0; i < rank; ++i) {
      if (!tcg::is_static(tcg::get(layout.stride(), i))) {
        assert(src != dynamicValueMapping.end() &&
               "Incorrect dynamic value mapping");
        dynamicStrides[i] = *src++;
      }
    }
    for (size_t idx : permutation) {
      *dst++ = dynamicStrides[idx];
    }

    // Build new dynamic offsets.
    dynamicValueMapping.clear();
    llvm::copy_if(dynamicResult, std::back_inserter(dynamicValueMapping),
                  [](int32_t offset) { return offset >= 0; });
  }

  // Build resulting layout.
  std::vector<tcg::Layout> parts;
  parts.reserve(rank);
  for (size_t idx : permutation) {
    parts.push_back(tcg::get(layout, idx));
  }

  auto newLayout = tcg::make_layout(parts);
  return TensorSourceAttr::get(getContext(), getTensorId(), getOffset(),
                               newLayout.toString(), dynamicValueMapping);
}

LayoutSourceAttrInterface
TensorSourceAttr::slice(ArrayRef<int64_t> starts, ArrayRef<int64_t> limits,
                        ArrayRef<int64_t> strides) const {
  // Check that arguments are valid.
  auto layout = getCuteLayout();
  size_t rank = tcg::rank(layout);

  if (starts.size() != rank || limits.size() != rank ||
      strides.size() != rank) {
    return nullptr;
  }
  for (size_t i = 0; i < rank; ++i) {
    auto part = tcg::get(layout, i);
    if (!tcg::is_static(part)) {
      LLVM_DEBUG(llvm::dbgs()
                 << "Cannot slice: dynamic dimension (" << i << ")\n");
      return nullptr;
    }
    if (starts[i] < 0 || limits[i] <= starts[i] || strides[i] <= 0 ||
        limits[i] > tcg::static_size(part.shape())) {
      return nullptr;
    }
  }

  // Build new layout with slice applied to each dimension.
  std::vector<tcg::Layout> parts;
  parts.reserve(rank);
  int64_t sliceOffset = 0;

  for (size_t i = 0; i < rank; ++i) {
    int64_t start = starts[i];
    int64_t end = limits[i];
    int64_t step = strides[i];
    int64_t count = (end - start + step - 1) / step;
    auto dimLayout = tcg::get(layout, i);

    // Simple case: single layout dimension.
    // Example: (16):(2) [4,8,2] -> (2):(4) offset 8
    if (tcg::depth(dimLayout) == 0) {
      int64_t newSize = count;
      int64_t newStride = step * dimLayout.stride().as_int();
      parts.emplace_back(newSize, newSize > 1 ? newStride : 0);
      sliceOffset += dimLayout(tcg::Coord(start)).as_int();
      continue;
    }

    // Complex case: multiple layout dimensions.
    // Decompose the slice start index into layout coordinates.
    auto coord = tcg::idx2crd(start, dimLayout.shape());
    sliceOffset += dimLayout(coord).as_int();

    // Iteratively descend into each layout dimension and build the resulting
    // layout components. The resulting rank could be smaller than the original.
    std::vector<tcg::Layout> subParts;
    for (size_t j = tcg::rank(coord); j-- > 0;) {
      // Extracted layout must be flat (parent layout depth is 2).
      auto subLayout = tcg::get(dimLayout, j);
      int64_t limit = subLayout.shape().as_int();
      int64_t stride = subLayout.stride().as_int();
      int64_t start = tcg::get(coord, j).as_int();

      // Case 1: all elements fit into the current layout dimension.
      // Example: ..x.x.x.    layout: (8,2):(1,8)
      //          ........    slice:  [2:7:2]
      if (start + (count - 1) * step < limit) {
        subParts.emplace_back(count, count > 1 ? step * stride : 0);
        break;
      }

      // Case 2: multiple elements fill the current layout dimension.
      // Example: .x.x.x.x    layout: (8,2):(1,8)
      //          .x.x.x.x    slice:  [1:16:2]
      int64_t fits = limit / step;
      if (limit % step == 0 && // next line has the same start position
          start < step &&      // no extra padding on the left side
          count % fits == 0 && // each line has the same number of elements
          fits > 1             // has multiple elements in the line
      ) {
        subParts.emplace_back(fits, step * stride);
        count /= fits;
        step = 1;
        continue;
      }

      // Case 3: one element per multiple rows.
      // Example: ....x...    layout: (8,3):(1,8)
      //          ........    slice:  [4:21:16]
      //          ....x...
      if (step % limit == 0) {
        step /= limit;
        continue;
      }

      // No other slicing patterns are supported.
      LLVM_DEBUG(llvm::dbgs() << "Cannot slice: unsupported pattern\n");
      return nullptr;
    }

    // Add the dimension layout to the resulting layout.
    std::reverse(subParts.begin(), subParts.end());
    parts.push_back(subParts.size() > 1 ? tcg::make_layout(subParts)
                                        : std::move(subParts[0]));
  }

  auto newLayout = tcg::make_layout(parts);
  PolyExprContext context;
  PolyExpr offset =
      getOffsetExpr(context) + PolyExpr::getConstant(context, sliceOffset);
  PolyExprAttr offsetAttr = PolyExprAttr::get(getContext(), offset);
  if (!offsetAttr) {
    return nullptr;
  }
  return TensorSourceAttr::get(getContext(), getTensorId(), offsetAttr,
                               newLayout.toString(),
                               /*dynamicValueMapping=*/{});
}

TensorSourceAttr TensorSourceAttr::dynamicSlice(
    ArrayRef<int64_t> starts, ArrayRef<int32_t> dynamicArguments,
    ArrayRef<int64_t> limits, ArrayRef<int64_t> strides) const {
  auto layout = getCuteLayout();
  size_t rank = tcg::rank(layout);
  if (starts.size() != rank || limits.size() != rank ||
      strides.size() != rank ||
      static_cast<size_t>(llvm::count_if(starts, ShapedType::isDynamic)) !=
          dynamicArguments.size()) {
    return nullptr;
  }

  // Dynamic starts are applied to the pointer, so their dimensions must be
  // simple: one static mode with a static stride.
  SmallVector<int64_t> staticStarts(starts);
  SmallVector<int64_t> dynamicStrides;
  for (size_t i = 0; i < rank; ++i) {
    if (!ShapedType::isDynamic(starts[i])) {
      continue;
    }
    auto part = tcg::get(layout, i);
    if (!tcg::is_static(part) || tcg::depth(part) != 0) {
      LLVM_DEBUG(llvm::dbgs() << "Cannot slice: dimension " << i
                              << " is not flat for a dynamic start\n");
      return nullptr;
    }
    dynamicStrides.push_back(part.stride().as_int());
    staticStarts[i] = 0;
  }

  // Apply the slice with the dynamic starts replaced by zero.
  auto sliced =
      dyn_cast_or_null<TensorSourceAttr>(slice(staticStarts, limits, strides));
  if (!sliced) {
    return nullptr;
  }
  if (dynamicArguments.empty()) {
    return sliced;
  }

  // Each dynamic start moves the pointer by `start * stride` elements.
  PolyExprContext context;
  PolyExpr offset = sliced.getOffsetExpr(context);
  for (auto [argument, stride] :
       llvm::zip_equal(dynamicArguments, dynamicStrides)) {
    if (argument < 0) {
      return nullptr;
    }
    offset += PolyExpr::getConstant(context, stride) *
              PolyExpr::getSymbol(context, static_cast<VariableId>(argument));
  }
  PolyExprAttr offsetAttr = PolyExprAttr::get(getContext(), offset);
  if (!offsetAttr) {
    return nullptr;
  }
  return TensorSourceAttr::get(getContext(), sliced.getTensorId(), offsetAttr,
                               sliced.getLayout(),
                               sliced.getDynamicValueMapping());
}

LayoutSourceAttrInterface TensorSourceAttr::normalize() const {
  // Coalesce the CuTe layout.
  auto layout = getCuteLayout();
  auto flat = tcg::coalesce(layout);

  // Ensure we have a proper layout (not a scalar).
  if (tcg::depth(flat) == 0) {
    flat = tcg::make_layout(std::vector{flat});
  }

  LLVM_DEBUG(llvm::dbgs() << "Normalized " << getLayout() << " to "
                          << flat.toString() << "\n");

  // Verify that the number of dynamic sizes is the same after normalization.
  if (countDynamicSizes(flat) != getDynamicValueMapping().size()) {
    LLVM_DEBUG(llvm::dbgs()
               << "Cannot normalize: number of dynamic sizes changed\n");
    return nullptr;
  }

  return TensorSourceAttr::get(getContext(), getTensorId(), getOffset(),
                               flat.toString(), getDynamicValueMapping());
}

//===----------------------------------------------------------------------===//
// ScanSliceInputAttr and ScanSliceSourceAttr
//===----------------------------------------------------------------------===//

LogicalResult
ScanSliceInputAttr::verify(::llvm::function_ref<InFlightDiagnostic()> emitError,
                           TensorSourceAttr source, int64_t scanDimension,
                           int64_t scanExtent, int64_t scanStride) {
  if (scanDimension < 0) {
    return emitError() << "ScanSlice input dimension must be non-negative";
  }
  if (scanExtent <= 0) {
    return emitError() << "ScanSlice input extent must be positive";
  }
  if (scanStride == kDynamic) {
    return emitError() << "ScanSlice input stride must be static";
  }
  return success();
}

LogicalResult ScanSliceSourceAttr::verify(
    ::llvm::function_ref<InFlightDiagnostic()> emitError,
    LayoutSourceAttrInterface carry, DenseI64ArrayAttr outputDimensions,
    ArrayAttr inputs) {
  if (inputs.empty()) {
    return emitError() << "ScanSlice source requires at least one side input";
  }
  SmallVector<int64_t> carryShape = carry.getShape();
  for (Attribute inputAttr : inputs) {
    auto input = dyn_cast<ScanSliceInputAttr>(inputAttr);
    if (!input) {
      return emitError()
             << "ScanSlice source inputs must be scan_slice input attributes";
    }
    if (failed(
            getScanSliceInputAxes(carryShape, input.getSource().getShape()))) {
      return emitError() << "ScanSlice input non-unit dimensions must match a "
                            "prefix of the non-unit carry dimensions";
    }
  }
  for (int64_t dimension : outputDimensions.asArrayRef()) {
    if (dimension < 0) {
      return emitError() << "ScanSlice output dimensions must be non-negative";
    }
  }
  return success();
}

SmallVector<int64_t> ScanSliceSourceAttr::getShape() const {
  return getCarry().getShape();
}

LayoutSourceAttrInterface
ScanSliceSourceAttr::reshape(ArrayRef<int64_t> newShape) const {
  // Region conversion uses the logical carry axes directly. Until it can
  // transport those axes, reject transformations that change their profile.
  if (!llvm::equal(newShape, getShape())) {
    return nullptr;
  }
  return *this;
}

LayoutSourceAttrInterface
ScanSliceSourceAttr::broadcast(ArrayRef<int64_t> newShape) const {
  return reshape(newShape);
}

LayoutSourceAttrInterface
ScanSliceSourceAttr::transpose(ArrayRef<int64_t> permutation) const {
  if (permutation.size() != getShape().size()) {
    return nullptr;
  }
  for (auto [index, dimension] : llvm::enumerate(permutation)) {
    if (dimension != static_cast<int64_t>(index)) {
      return nullptr;
    }
  }
  return *this;
}

LayoutSourceAttrInterface
ScanSliceSourceAttr::slice(ArrayRef<int64_t> starts, ArrayRef<int64_t> limits,
                           ArrayRef<int64_t> strides) const {
  auto shape = getShape();
  if (starts.size() != shape.size() || limits.size() != shape.size() ||
      strides.size() != shape.size()) {
    return nullptr;
  }
  for (auto [start, limit, stride, extent] :
       llvm::zip_equal(starts, limits, strides, shape)) {
    if (start != 0 || limit != extent || stride != 1) {
      return nullptr;
    }
  }
  return *this;
}

LayoutSourceAttrInterface ScanSliceSourceAttr::normalize() const {
  // The region currently lowers directly in logical carry coordinates.
  // Preserve every axis, including unit axes, as a normalization constraint.
  // CompositeSourceAttr combines this profile with the other graph sources;
  // this does not select the scan_slice carry as the graph's carrier anchor.
  SmallVector<int64_t> normalizedShape = getShape();
  auto normalizeSource = [&](LayoutSourceAttrInterface source) {
    source = source.normalize();
    if (source && source.getShape() != normalizedShape) {
      source = source.reshape(normalizedShape);
    }
    return source;
  };
  LayoutSourceAttrInterface carry = normalizeSource(getCarry());
  if (!carry) {
    return nullptr;
  }
  // Side inputs retain their native slice shapes and physical strides. They
  // do not participate in the surrounding graph's iteration-space normalization.
  return ScanSliceSourceAttr::get(getContext(), carry, getOutputDimensions(),
                                  getInputs());
}

//===----------------------------------------------------------------------===//
// CompositeSourceAttr
//===----------------------------------------------------------------------===//

LogicalResult CompositeSourceAttr::verify(
    ::llvm::function_ref<InFlightDiagnostic()> emitError,
    ArrayRef<LayoutSourceAttrInterface> sources) {
  if (sources.empty()) {
    return emitError() << "Composite source has no children";
  }

  auto firstSource = sources[0];
  SmallVector<int64_t> firstShape = firstSource.getShape();
  for (size_t i = 1; i < sources.size(); ++i) {
    if (sources[i].getShape() != firstShape) {
      return emitError() << "Underlying sources must have the same shape";
    }
  }

  return success();
}

SmallVector<int64_t> CompositeSourceAttr::getShape() const {
  return getSource(0).getShape();
}

LayoutSourceAttrInterface
CompositeSourceAttr::reshape(ArrayRef<int64_t> newShape) const {
  auto newSources =
      mapSources(getSources(), [&](LayoutSourceAttrInterface child) {
        return child.reshape(newShape);
      });
  return succeeded(newSources)
             ? CompositeSourceAttr::get(getContext(), *newSources)
             : nullptr;
}

LayoutSourceAttrInterface
CompositeSourceAttr::broadcast(ArrayRef<int64_t> newShape) const {
  auto newSources =
      mapSources(getSources(), [&](const LayoutSourceAttrInterface &src) {
        return src.broadcast(newShape);
      });
  return succeeded(newSources)
             ? CompositeSourceAttr::get(getContext(), *newSources)
             : nullptr;
}

LayoutSourceAttrInterface
CompositeSourceAttr::transpose(ArrayRef<int64_t> permutation) const {
  auto newSources =
      mapSources(getSources(), [&](const LayoutSourceAttrInterface &src) {
        return src.transpose(permutation);
      });
  return succeeded(newSources)
             ? CompositeSourceAttr::get(getContext(), *newSources)
             : nullptr;
}

LayoutSourceAttrInterface
CompositeSourceAttr::slice(ArrayRef<int64_t> starts, ArrayRef<int64_t> limits,
                           ArrayRef<int64_t> strides) const {
  auto newSources =
      mapSources(getSources(), [&](const LayoutSourceAttrInterface &src) {
        return src.slice(starts, limits, strides);
      });
  return succeeded(newSources)
             ? CompositeSourceAttr::get(getContext(), *newSources)
             : nullptr;
}

LayoutSourceAttrInterface CompositeSourceAttr::normalize() const {
  // Normalize underlying sources.
  auto normalizedSources =
      mapSources(getSources(), [](const LayoutSourceAttrInterface &src) {
        return src.normalize();
      });
  if (!succeeded(normalizedSources)) {
    return nullptr;
  }

  // Collect the normalized shapes.
  SmallVector<SmallVector<int64_t>> shapes;
  shapes.reserve(normalizedSources->size());
  for (LayoutSourceAttrInterface src : *normalizedSources) {
    shapes.push_back(src.getShape());
  }

  // Infer a common iteration space for all inputs.
  auto iterSpace = getCommonIterationSpace(std::move(shapes));
  if (llvm::failed(iterSpace)) {
    LLVM_DEBUG(llvm::dbgs() << "Cannot normalize composite source\n");
    return nullptr;
  }

  LLVM_DEBUG({
    llvm::dbgs() << "Common iteration space: (";
    llvm::interleaveComma(*iterSpace, llvm::dbgs());
    llvm::dbgs() << ")\n";
  });

  // Reshape the sources to the common shape.
  for (LayoutSourceAttrInterface &src : *normalizedSources) {
    if (src.getShape() != *iterSpace) {
      src = src.reshape(*iterSpace);
      if (!src) {
        return nullptr;
      }
    }
  }

  return CompositeSourceAttr::get(getContext(), *normalizedSources);
}

//===----------------------------------------------------------------------===//
// ConcatSourceAttr
//===----------------------------------------------------------------------===//

LogicalResult
ConcatSourceAttr::verify(::llvm::function_ref<InFlightDiagnostic()> emitError,
                         int64_t dimension,
                         ArrayRef<LayoutSourceAttrInterface> sources,
                         ArrayRef<int32_t> argumentIndex) {
  if (sources.empty()) {
    return emitError() << "Concat source has no children";
  }

  if (llvm::any_of(sources, [](const LayoutSourceAttrInterface &src) {
        return product(src.getShape()) == kDynamic;
      })) {
    return emitError() << "Dynamic shapes for concatenation are not supported";
  }

  auto firstSource = sources[0];
  SmallVector<int64_t> testShape = firstSource.getShape();
  if (static_cast<size_t>(dimension) >= testShape.size()) {
    return emitError() << "Concatenation dimension is invalid";
  }

  for (size_t i = 1; i < sources.size(); ++i) {
    SmallVector<int64_t> shape = sources[i].getShape();
    if (static_cast<size_t>(dimension) < shape.size()) {
      testShape[dimension] = shape[dimension];
    }
    if (shape != testShape) {
      return emitError() << "Concatenated sources must have the same shape, "
                            "except for the concatenation dimension";
    }
  }

  if (!argumentIndex.empty() && argumentIndex.size() != sources.size()) {
    return emitError() << "Argument index must have the same size as sources";
  }

  return success();
}

SmallVector<int64_t> ConcatSourceAttr::getShape() const {
  SmallVector<int64_t> result = getSource(0).getShape();
  for (size_t i = 1; i < size(); ++i) {
    SmallVector<int64_t> shape = getSource(i).getShape();
    result[getDimension()] += shape[getDimension()];
  }
  return result;
}

LayoutSourceAttrInterface
ConcatSourceAttr::reshape(ArrayRef<int64_t> newShape) const {
  // Concat dimension cannot be joined on the right.
  // The split point in the new shape must separate dimensions.
  SmallVector<int64_t> shape = getShape();
  const int64_t *concatDim = shape.begin() + getDimension();
  int64_t sizeLeft = product({shape.begin(), concatDim});
  int64_t sizeConcat = *concatDim;
  int64_t sizeRight = product({concatDim + 1, shape.end()});
  auto newSplit =
      findDimensionWithSuffixProduct(newShape, sizeConcat * sizeRight);

  if (llvm::failed(newSplit) ||
      product(newShape) != sizeLeft * sizeConcat * sizeRight) {
    LLVM_DEBUG(llvm::dbgs()
               << "Cannot reshape: join of concatenated dimension\n");
    return nullptr;
  }

  assert(sizeConcat > 1 && "Concat dimension cannot have unit size");
  size_t newDimension = *newSplit;

  SmallVector<int64_t> partShape(newShape.begin(), newShape.end());
  auto newSources =
      mapSources(getSources(), [&](LayoutSourceAttrInterface child) {
        // An uneven concat split makes the underlying reshape invalid.
        SmallVector<int64_t> childShape = child.getShape();
        partShape[newDimension] = newShape[newDimension] *
                                  childShape[getDimension()] /
                                  shape[getDimension()];
        return child.reshape(partShape);
      });

  return succeeded(newSources)
             ? ConcatSourceAttr::get(getContext(), newDimension, *newSources,
                                     getArgumentIndex())
             : nullptr;
}

LayoutSourceAttrInterface
ConcatSourceAttr::broadcast(ArrayRef<int64_t> newShape) const {
  // Concat dimension cannot be broadcasted.
  SmallVector<int64_t> shape = getShape();
  if (newShape.size() != shape.size() ||
      shape[getDimension()] != newShape[getDimension()]) {
    return nullptr;
  }

  // Apply broadcast operation to each underlying source.
  SmallVector<int64_t> partShape(newShape.begin(), newShape.end());
  auto newSources =
      mapSources(getSources(), [&](const LayoutSourceAttrInterface &src) {
        SmallVector<int64_t> srcShape = src.getShape();
        partShape[getDimension()] = srcShape[getDimension()];
        return src.broadcast(partShape);
      });
  return succeeded(newSources)
             ? ConcatSourceAttr::get(getContext(), getDimension(), *newSources,
                                     getArgumentIndex())
             : nullptr;
}

LayoutSourceAttrInterface
ConcatSourceAttr::transpose(ArrayRef<int64_t> permutation) const {
  // Find new position of the concat dimension.
  int64_t newDimension =
      llvm::find(permutation, getDimension()) - permutation.begin();

  // Apply transpose operation to each underlying source.
  auto newSources =
      mapSources(getSources(), [&](const LayoutSourceAttrInterface &src) {
        return src.transpose(permutation);
      });
  return succeeded(newSources)
             ? ConcatSourceAttr::get(getContext(), newDimension, *newSources,
                                     getArgumentIndex())
             : nullptr;
}

LayoutSourceAttrInterface
ConcatSourceAttr::slice(ArrayRef<int64_t> starts, ArrayRef<int64_t> limits,
                        ArrayRef<int64_t> strides) const {
  // Verify slice of the concat dimension.
  size_t index = static_cast<size_t>(getDimension());
  int64_t start = index < starts.size() ? starts[index] : -1;
  int64_t end = index < limits.size() ? limits[index] : -1;
  int64_t step = index < strides.size() ? strides[index] : -1;

  SmallVector<int64_t> shape = getShape();
  if (start < 0 || end <= start || step <= 0 || end > shape[index]) {
    return nullptr;
  }

  // Build argument index (if implicit).
  SmallVector<int32_t> argIndex(getArgumentIndex());
  if (argIndex.empty()) {
    argIndex.resize(getSources().size());
    std::iota(argIndex.begin(), argIndex.end(), 0);
  }
  SmallVector<int32_t> newIndex;

  // Iterate over the concat dimension and build new sources.
  SmallVector<LayoutSourceAttrInterface> newSources;
  SmallVector<int64_t> partStarts(starts);
  SmallVector<int64_t> partLimits(limits);
  SmallVector<int64_t> partStrides(strides);

  for (const auto &[part, argNo] : llvm::zip_equal(getSources(), argIndex)) {
    SmallVector<int64_t> partShape = part.getShape();

    // Skip sources to the left of the range.
    int64_t size = partShape[index];
    if (start >= size) {
      start -= size;
      end -= size;
      continue;
    }

    // Apply slice operation to the current source.
    partStarts[index] = start;
    partLimits[index] = std::min(end, size);
    partStrides[index] = step;
    auto result = part.slice(partStarts, partLimits, partStrides);
    if (!result) {
      return nullptr;
    }
    newSources.push_back(result);
    newIndex.push_back(argNo);

    // Adjust start and end slice positions.
    // Early stop if the next start position is outside the range.
    int64_t tail = (size - start) % step;
    start = tail ? step - tail : 0;
    if (size + start >= end) {
      break;
    }
    end -= size;
  }

  // Do not set argument index if no sources were removed.
  if (getArgumentIndex().empty() && newIndex.size() == argIndex.size()) {
    newIndex.clear();
  }
  return ConcatSourceAttr::get(getContext(), getDimension(), newSources,
                               newIndex);
}

LayoutSourceAttrInterface ConcatSourceAttr::normalize() const {
  // Normalize underlying sources.
  auto normalizedSources =
      mapSources(getSources(), [&](const LayoutSourceAttrInterface &src) {
        return src.normalize();
      });
  if (!succeeded(normalizedSources)) {
    return nullptr;
  }

  // Collect the source and normalized shapes.
  SmallVector<int64_t> concatShape = getShape();
  SmallVector<SmallVector<int64_t>> sourceShapes;
  SmallVector<SmallVector<int64_t>> normalizedShapes;
  for (size_t i = 0; i < size(); ++i) {
    sourceShapes.push_back(getSource(i).getShape());
    normalizedShapes.push_back((*normalizedSources)[i].getShape());
  }

  // Calculate GCD of the concat dimension sizes.
  // Each concat dimension may be reduced by this factor.
  int64_t gcd = sourceShapes[0][getDimension()];
  for (size_t i = 1; i < size(); ++i) {
    gcd = std::gcd(gcd, sourceShapes[i][getDimension()]);
  }

  // Every shape can be decomposed into (left, size / gcd, gcd * right).
  const int64_t *split = concatShape.begin() + getDimension();
  int64_t sizeLeft = product({concatShape.begin(), split});
  int64_t sizeConcat = *split;
  int64_t sizeRight = product({split + 1, concatShape.end()});
  LLVM_DEBUG(llvm::dbgs() << "Concat profile: [" << sizeLeft << ", "
                          << sizeConcat << "/" << gcd << ", " << gcd << "*"
                          << sizeRight << "]\n");

  // Make sure the concat dimension is separate in each shape.
  for (auto [i, partNormalizedShape] : llvm::enumerate(normalizedShapes)) {

    // Let `s : ℕ := prod(part_shape);`. Facts:
    // - `sizePart | s`
    // - `gcd | sizePart`
    // - `sizeRight | s`
    // - `sizeLeft | s`
    // The following are factorizations of `s`:
    // - `normShape`,
    // - `profile := (sizeLeft, sizePart / gcd, gcd * sizeRight)`
    //
    // We compute the coursest common refinement(`CCR(normShape, profile)`,
    // which is the maximal element in the poset of ordered
    // factorizations of `s` this is a refinement of `normShape` and `profile`.
    // This refinement may not exist (e.g. `normShape`
    // and `profile` may have misaligned cuts), but it is unique when it does
    // exist.
    //
    // Why compute the CCR? Note we can interpret "coarsest" to mean "maximally
    // coalesced". We chose "profile" ensure that the resulting factorization,
    // when it exists, is guaranteed to separate the left/right parts.
    //
    // Note that 'sizePart * sizeRight` is in the suffix product of `profile`
    // and therefore it is in the suffix product of `CCR(normShape, profile)`.
    // This gives us the index of the dimension which divides left/right parts
    // in the CCR.
    const int64_t sizePart = sourceShapes[i][getDimension()];
    SmallVector<int64_t> profile{sizePart / gcd};
    if (sizeLeft > 1) {
      profile.insert(profile.begin(), sizeLeft);
    }
    if (gcd * sizeRight > 1) {
      profile.push_back(gcd * sizeRight);
    }

    // Compute the `CCR(normShape, profile)`.
    FailureOr<SmallVector<int64_t>> result =
        getCommonIterationSpace({partNormalizedShape, profile});
    if (llvm::failed(result)) {
      LLVM_DEBUG(llvm::dbgs()
                 << "Cannot normalize concat source [" << i << "]\n");
      return nullptr;
    }

    // Find the concat dimension index. This is guaranteed to succeed -- *result
    // is a refinement of partNormalizedShape.
    FailureOr<unsigned> it =
        findDimensionWithSuffixProduct(*result, sizePart * sizeRight);
    if (failed(it)) {
      LLVM_DEBUG(llvm::dbgs()
                 << "CCR is not a refinement of the part's normalized shape\n");
      return nullptr;
    }
    if (sizePart / gcd == 1) {
      (*it)--;
    }

    // Update the target shape.
    (*result)[*it] = sizeConcat / gcd;
    partNormalizedShape = std::move(*result);
  }

  // Infer a common iteration space for all inputs.
  auto iterSpace = getCommonIterationSpace(std::move(normalizedShapes));
  if (!llvm::succeeded(iterSpace)) {
    LLVM_DEBUG(llvm::dbgs() << "Cannot normalize concat source\n");
    return nullptr;
  }

  LLVM_DEBUG({
    llvm::dbgs() << "Common iteration space [concat]: (";
    llvm::interleaveComma(*iterSpace, llvm::dbgs());
    llvm::dbgs() << ")\n";
  });

  // Find the new concat dimension.
  // When only a single source is present, do not move the split point.
  auto newSplit =
      findDimensionWithSuffixProduct(*iterSpace, sizeConcat * sizeRight);
  assert(llvm::succeeded(newSplit));
  int64_t newDimension = *newSplit - (sizeConcat == gcd);

  // Reshape the underlying sources, replacing the concat dimension size.
  SmallVector<int64_t> partShape(*iterSpace);
  int idx = 0;
  for (LayoutSourceAttrInterface &src : *normalizedSources) {
    int64_t partSize = sourceShapes[idx++][getDimension()];
    partShape[newDimension] = partSize / gcd;
    if (src.getShape() != partShape) {
      src = src.reshape(partShape);
      if (!src) {
        return nullptr;
      }
    }
  }

  return ConcatSourceAttr::get(getContext(), newDimension, *normalizedSources,
                               getArgumentIndex());
}

//===----------------------------------------------------------------------===//
// ReductionSourceAttr
//===----------------------------------------------------------------------===//

LogicalResult ReductionSourceAttr::verify(
    ::llvm::function_ref<InFlightDiagnostic()> emitError, llvm::StringRef view,
    LayoutSourceAttrInterface source) {
  auto cgView = tcg::from_string<tcg::Layout>(view);
  if (!cgView.has_value()) {
    return emitError() << "Invalid view: " << view;
  }
  if (tcg::rank(*cgView) == 0) {
    return emitError() << "Reduction view must have at least one dimension: "
                       << view;
  }
  if (!tcg::is_static(cgView->stride())) {
    return emitError() << "Reduction view must have static strides: " << view;
  }

  auto reductionLayout = tcg::get(*cgView, tcg::rank(*cgView) - 1);
  if (!tcg::is_static(reductionLayout.shape())) {
    return emitError() << "Dynamic reduction dimensions are not supported: "
                       << view;
  }

  SmallVector<int64_t> sourceShape = source.getShape();
  if (llvm::any_of(sourceShape, ShapedType::isDynamic)) {
    return success();
  }

  // Verify that the view is valid for the provided source.
  // It must have the same total size and the strides must be within the bounds.
  auto flat = tcg::flatten(*cgView);
  std::vector<tcg::Layout> parts;
  for (size_t i = 0; i < tcg::rank(flat); ++i) {
    auto part = tcg::get(flat, i);
    if (part.stride().as_int() != 0 && part.shape().as_int() != 1) {
      parts.push_back(part);
    }
  }
  llvm::sort(parts, [](const tcg::Layout &a, const tcg::Layout &b) {
    return a.stride().as_int() < b.stride().as_int();
  });
  int64_t physicalSize = 1;
  int64_t expectedStride = parts.empty() ? 0 : parts.front().stride().as_int();
  bool isContiguous = !parts.empty() || product(sourceShape) == 1;
  for (const tcg::Layout &part : parts) {
    int64_t partSize = part.shape().as_int();
    isContiguous &= part.stride().as_int() == expectedStride;
    isContiguous &=
        !llvm::MulOverflow(expectedStride, partSize, expectedStride);
    isContiguous &= !llvm::MulOverflow(physicalSize, partSize, physicalSize);
  }
  if (!isContiguous || physicalSize != product(sourceShape)) {
    return emitError() << "Invalid view for the source: " << view;
  }

  return success();
}

tcg::Layout ReductionSourceAttr::getCuteLayout() const {
  auto result = tcg::from_string<tcg::Layout>(getView());
  if (!result) {
    return tcg::Layout(tcg::CgErrorT{});
  }
  return *result;
}

int64_t ReductionSourceAttr::getReductionSize() const {
  return product(getReductionShape());
}

SmallVector<int64_t> ReductionSourceAttr::getReductionShape() const {
  auto layout = getCuteLayout();
  auto last = tcg::get(layout, tcg::rank(layout) - 1);
  SmallVector<int64_t> result;
  for (size_t i = 0, n = tcg::rank(last); i < n; ++i) {
    result.push_back(tcg::static_size(last, i));
  }
  return result;
}

SmallVector<int64_t> ReductionSourceAttr::getShape() const {
  auto layout = getCuteLayout();
  SmallVector<int64_t> result;
  for (size_t i = 0, n = tcg::rank(layout) - 1; i < n; ++i) {
    auto dim = tcg::get(layout.shape(), i);
    result.push_back(tcg::is_static(dim) ? tcg::static_size(dim) : kDynamic);
  }
  return result;
}

LayoutSourceAttrInterface
ReductionSourceAttr::reshape(ArrayRef<int64_t> newShape) const {
  auto view = getCuteLayout();
  auto viewAttr = TensorSourceAttr::get(getContext(), 0, 0, getView(),
                                        getIdentityDynamicValueMapping(view));
  SmallVector<int64_t> shape(newShape.begin(), newShape.end());
  shape.push_back(getReductionSize());
  auto newAttr = dyn_cast_or_null<TensorSourceAttr>(viewAttr.reshape(shape));
  if (!newAttr) {
    return nullptr;
  }
  // Only the result is reshaped. Preserve the contracting dimensions so later
  // source rebuilding does not merge noncontiguous reduction axes.
  auto reshaped = newAttr.getCuteLayout();
  std::vector<tcg::Layout> parts;
  for (size_t i = 0; i + 1 < tcg::rank(reshaped); ++i) {
    parts.push_back(tcg::get(reshaped, i));
  }
  parts.push_back(tcg::get(view, tcg::rank(view) - 1));
  return ReductionSourceAttr::get(
      getContext(), tcg::make_layout(parts).toString(), getSource());
}

LayoutSourceAttrInterface
ReductionSourceAttr::broadcast(ArrayRef<int64_t> newShape) const {
  auto view = getCuteLayout();
  auto viewAttr = TensorSourceAttr::get(getContext(), 0, 0, getView(),
                                        getIdentityDynamicValueMapping(view));
  SmallVector<int64_t> shape(newShape.begin(), newShape.end());
  shape.push_back(getReductionSize());
  auto newAttr = dyn_cast_or_null<TensorSourceAttr>(viewAttr.broadcast(shape));
  return newAttr ? ReductionSourceAttr::get(getContext(),
                                            newAttr.getCuteLayout().toString(),
                                            getSource())
                 : nullptr;
}

LayoutSourceAttrInterface
ReductionSourceAttr::transpose(ArrayRef<int64_t> permutation) const {
  auto view = getCuteLayout();
  auto viewAttr = TensorSourceAttr::get(getContext(), 0, 0, getView(),
                                        getIdentityDynamicValueMapping(view));
  SmallVector<int64_t> temp(permutation.begin(), permutation.end());
  temp.push_back(permutation.size());
  auto newAttr = dyn_cast_or_null<TensorSourceAttr>(viewAttr.transpose(temp));
  return newAttr ? ReductionSourceAttr::get(getContext(),
                                            newAttr.getCuteLayout().toString(),
                                            getSource())
                 : nullptr;
}

namespace {

/// A slice of one output dimension: `[start, limit)` with `step`.
struct DimSlice {
  int64_t start;
  int64_t limit;
  int64_t step;

  /// Number of elements selected by the slice.
  int64_t count() const { return 1 + (limit - start - 1) / step; }
  bool isIdentity(int64_t size) const {
    return start == 0 && limit == size && step == 1;
  }
};

/// Resize leaves of a view whose non-broadcast leaves tile a dense index range
/// (as ordered by their strides) and recompute the strides so the range stays
/// dense. `newSizes` has one entry per leaf in depth-first order. Returns
/// nullopt if the view is not dense or is not static.
std::optional<tcg::Layout> resizeDenseView(const tcg::Layout &view,
                                           ArrayRef<int64_t> newSizes) {
  if (!tcg::is_static(view)) {
    return std::nullopt;
  }
  auto flat = tcg::flatten(view);
  size_t numLeaves = tcg::rank(flat);
  assert(newSizes.size() == numLeaves && "expects a size for each leaf");

  SmallVector<int64_t> sizes, strides;
  for (size_t i = 0; i < numLeaves; ++i) {
    auto leaf = tcg::get(flat, i);
    sizes.push_back(leaf.shape().as_int());
    strides.push_back(leaf.stride().as_int());
  }

  // Order the leaves that occupy index space (non-unit, non-broadcast).
  SmallVector<size_t> order;
  for (size_t i = 0; i < numLeaves; ++i) {
    if (strides[i] != 0 && sizes[i] != 1) {
      order.push_back(i);
    }
  }
  llvm::sort(order,
             [&](size_t a, size_t b) { return strides[a] < strides[b]; });

  // Verify density and compute the new strides.
  SmallVector<int64_t> newStrides = strides;
  int64_t base = order.empty() ? 1 : strides[order.front()];
  int64_t oldStride = base, newStride = base;
  for (size_t i : order) {
    if (strides[i] != oldStride) {
      return std::nullopt;
    }
    newStrides[i] = newStride;
    oldStride *= sizes[i];
    newStride *= newSizes[i];
  }
  // Unit leaves do not occupy index space, so their stride is irrelevant.
  for (size_t i = 0; i < numLeaves; ++i) {
    if (newSizes[i] == 1) {
      newStrides[i] = 0;
    }
  }

  // Rebuild the view with the new leaf sizes and strides (depth-first order).
  size_t next = 0;
  std::function<tcg::Layout(const tcg::Layout &)> rebuild =
      [&](const tcg::Layout &layout) -> tcg::Layout {
    if (tcg::depth(layout) == 0) {
      size_t idx = next++;
      return tcg::Layout(newSizes[idx], newStrides[idx]);
    }
    std::vector<tcg::Layout> parts;
    for (size_t i = 0, n = tcg::rank(layout); i < n; ++i) {
      parts.push_back(rebuild(tcg::get(layout, i)));
    }
    return tcg::make_layout(parts);
  };
  return rebuild(view);
}

/// Check slice arguments against the spatial modes of `view` and compute the
/// new leaf sizes. Fills `leafSlices` with the slice of every leaf that is
/// sliced non-trivially (keyed by the flat leaf index).
bool collectLeafSlices(const tcg::Layout &view, ArrayRef<int64_t> starts,
                       ArrayRef<int64_t> limits, ArrayRef<int64_t> strides,
                       SmallVectorImpl<int64_t> &newSizes,
                       llvm::DenseMap<size_t, DimSlice> &leafSlices) {
  size_t rank = tcg::rank(view) - 1;
  if (starts.size() != rank || limits.size() != rank ||
      strides.size() != rank || !tcg::is_static(view)) {
    return false;
  }
  auto flat = tcg::flatten(view);
  for (size_t i = 0, n = tcg::rank(flat); i < n; ++i) {
    newSizes.push_back(tcg::get(flat, i).shape().as_int());
  }
  size_t leaf = 0; // Flat index of the first leaf of mode `i`.
  for (size_t i = 0; i < rank; ++i) {
    auto mode = tcg::get(view, i);
    size_t firstLeaf = leaf;
    leaf += tcg::rank(tcg::flatten(mode));

    int64_t size = tcg::static_size(mode);
    DimSlice slice{starts[i], limits[i], strides[i]};
    if (starts[i] < 0 || limits[i] <= starts[i] || strides[i] <= 0 ||
        limits[i] > size) {
      return false;
    }
    if (slice.isIdentity(size)) {
      continue;
    }
    // Only a single leaf (uniform stride) can be sliced.
    if (tcg::depth(mode) != 0) {
      LLVM_DEBUG(llvm::dbgs() << "Cannot slice: dimension " << i
                              << " has no uniform stride\n");
      return false;
    }
    newSizes[firstLeaf] = slice.count();
    leafSlices[firstLeaf] = slice;
  }
  return true;
}

/// Slice dimension `dim` of `source`.
LayoutSourceAttrInterface sliceSourceDim(LayoutSourceAttrInterface source,
                                         size_t dim, const DimSlice &slice) {
  SmallVector<int64_t> shape = source.getShape();
  SmallVector<int64_t> starts(shape.size(), 0), limits = shape,
                                                steps(shape.size(), 1);
  starts[dim] = slice.start;
  limits[dim] = slice.limit;
  steps[dim] = slice.step;
  return source.slice(starts, limits, steps);
}

} // namespace

LayoutSourceAttrInterface
ReductionSourceAttr::slice(ArrayRef<int64_t> starts, ArrayRef<int64_t> limits,
                           ArrayRef<int64_t> strides) const {
  // Only spatial dimensions can be sliced. A sliced dimension must be a single
  // view leaf (uniform stride) that covers a whole dimension of the source, so
  // the slice can be pushed down to the source.
  auto view = getCuteLayout();
  SmallVector<int64_t> newSizes;
  llvm::DenseMap<size_t, DimSlice> leafSlices;
  if (!collectLeafSlices(view, starts, limits, strides, newSizes, leafSlices)) {
    return nullptr;
  }
  if (leafSlices.empty()) {
    return *this;
  }

  // Row-major strides of the source dimensions in the view index space.
  LayoutSourceAttrInterface source = getSource();
  SmallVector<int64_t> sourceShape = source.getShape();
  if (llvm::is_contained(sourceShape, kDynamic)) {
    return nullptr;
  }
  SmallVector<int64_t> sourceStrides(sourceShape.size(), 1);
  for (size_t i = sourceShape.size(); i-- > 1;) {
    sourceStrides[i - 1] = sourceStrides[i] * sourceShape[i];
  }

  auto flat = tcg::flatten(view);
  for (auto [leaf, slice] : leafSlices) {
    int64_t size = tcg::get(flat, leaf).shape().as_int();
    int64_t stride = tcg::get(flat, leaf).stride().as_int();
    if (stride == 0) {
      continue; // Broadcast: only the extent changes.
    }
    std::optional<size_t> dim;
    for (size_t j = 0; j < sourceShape.size(); ++j) {
      if (sourceStrides[j] == stride && sourceShape[j] == size) {
        dim = j;
        break;
      }
    }
    if (!dim) {
      LLVM_DEBUG(llvm::dbgs() << "Cannot slice: leaf " << leaf
                              << " is not a whole source dimension\n");
      return nullptr;
    }
    source = sliceSourceDim(source, *dim, slice);
    if (!source) {
      return nullptr;
    }
  }

  auto newView = resizeDenseView(view, newSizes);
  if (!newView) {
    return nullptr;
  }
  return ReductionSourceAttr::get(getContext(), newView->toString(), source);
}

LayoutSourceAttrInterface ReductionSourceAttr::normalize() const {
  LLVM_DEBUG(llvm::dbgs() << "Computing iteration space for reduction\n");
  [[maybe_unused]] llvm::StringRef kDebugIndent = "    ";
  LayoutSourceAttrInterface underlying = getSource();
  int64_t reductionSize = getReductionSize();

  // Dynamic outer dimensions are already represented in the reduction view.
  // Preserve that view while normalizing the underlying source. Reduction
  // extents and all strides remain static, as enforced by verification.
  if (!tcg::is_static(getCuteLayout().shape())) {
    underlying = underlying.normalize();
    return underlying
               ? ReductionSourceAttr::get(getContext(), getView(), underlying)
               : nullptr;
  }

  // [1] Separate broadcasted and non-broadcasted layout components.
  tcg::Layout flat = tcg::coalesce(getCuteLayout());
  SmallVector<tcg::Layout> broadcasted;
  SmallVector<std::pair<size_t, tcg::Layout>> nonBroadcasted;

  int64_t accum = 1;
  for (size_t i = tcg::rank(flat); i-- > 0;) {
    auto part = tcg::get(flat, i);
    int64_t size = part.shape().as_int();
    if (part.stride().as_int() != 0 || size == 1) {
      accum *= size;
      nonBroadcasted.push_back({0, std::move(part)});
    } else {
      broadcasted.push_back(tcg::Layout(size, accum));
    }
  }
  std::reverse(nonBroadcasted.begin(), nonBroadcasted.end());
  for (size_t i = 0; i < nonBroadcasted.size(); ++i) {
    nonBroadcasted[i].first = i;
  }

  // [2] Reshape the underlying source, if necessary.
  SmallVector<int64_t> newShape;
  llvm::sort(nonBroadcasted, [](const auto &lhs, const auto &rhs) {
    return lhs.second.stride().as_int() > rhs.second.stride().as_int();
  });
  for (const auto &part : nonBroadcasted) {
    newShape.push_back(part.second.shape().as_int());
  }

  if (underlying.getShape() != newShape) {
    LLVM_DEBUG({
      llvm::dbgs() << kDebugIndent << "Reshaping underlying source to (";
      llvm::interleaveComma(newShape, llvm::dbgs());
      llvm::dbgs() << ")\n";
    });
    underlying = underlying.reshape(newShape);
    if (!underlying) {
      LLVM_DEBUG(llvm::dbgs() << "Reshape of the underlying source failed\n");
      return nullptr;
    }
  }

  // [3] Transpose the underlying source, if necessary.
  SmallVector<int64_t> permutation(newShape.size(), -1);
  bool needsTranspose = false;
  for (size_t i = 0; i < permutation.size(); ++i) {
    size_t j = nonBroadcasted[i].first;
    permutation[j] = i;
    needsTranspose |= j != i;
  }

  if (needsTranspose) {
    LLVM_DEBUG({
      llvm::dbgs() << kDebugIndent
                   << "Transposing underlying dimensions with {";
      llvm::interleaveComma(permutation, llvm::dbgs());
      llvm::dbgs() << "}\n";
    });
    underlying = underlying.transpose(permutation);
    if (!underlying) {
      LLVM_DEBUG(llvm::dbgs() << "Transpose of the underlying source failed\n");
      return nullptr;
    }
  }

  // [4] Normalize the underlying source.
  underlying = underlying.normalize();
  if (!underlying) {
    LLVM_DEBUG(llvm::dbgs()
               << "Normalization of the underlying source failed\n");
    return nullptr;
  }

  LLVM_DEBUG({
    llvm::dbgs() << kDebugIndent << "Normalized underlying: (";
    llvm::interleaveComma(underlying.getShape(), llvm::dbgs());
    llvm::dbgs() << ")\n";
  });

  // [5] Calculate the target shape for the output.
  SmallVector<int64_t> target;
  SmallVector<int64_t> trailingShape;
  int64_t prev = reductionSize;
  for (const auto &part : broadcasted) {
    int64_t size = part.stride().as_int() / prev;
    if (size > 1) {
      trailingShape.push_back(size);
    }
    prev *= size;
  }
  int64_t rest = accum / prev;
  if (rest > 1 || broadcasted.empty()) {
    target.push_back(rest);
  }
  target.append(trailingShape.rbegin(), trailingShape.rend());
  target.push_back(reductionSize);

  LLVM_DEBUG({
    llvm::dbgs() << kDebugIndent << "Target shape: (";
    llvm::interleaveComma(target, llvm::dbgs());
    llvm::dbgs() << ")\n";
  });

  // [6] Calculate the iteration space and reshape.
  auto iterSpace = getCommonIterationSpace({underlying.getShape(), target});
  if (llvm::failed(iterSpace)) {
    LLVM_DEBUG(llvm::dbgs() << "Cannot infer shape for iteration space\n");
    return nullptr;
  }

  LLVM_DEBUG({
    llvm::dbgs() << kDebugIndent << "Resulting shape: (";
    llvm::interleaveComma(*iterSpace, llvm::dbgs());
    llvm::dbgs() << ")\n";
  });

  if (underlying.getShape() != *iterSpace) {
    underlying = underlying.reshape(*iterSpace);
    if (!underlying) {
      return nullptr;
    }
  }

  // [7] Build the resulting view layout components.
  std::vector<tcg::Layout> parts;
  accum = 1;
  for (int64_t size : llvm::reverse(*iterSpace)) {
    parts.insert(parts.begin(), tcg::Layout(size, accum));
    accum *= size;
  }
  for (const tcg::Layout &part : broadcasted) {
    auto pos =
        findDimensionWithSuffixProduct(*iterSpace, part.stride().as_int());
    assert(llvm::succeeded(pos));
    parts.insert(parts.begin() + *pos, tcg::Layout(part.shape().as_int(), 0));
  }

  // Separate the reduction dimensions.
  std::vector<tcg::Layout> last;
  accum = 1;
  do {
    auto &part = parts.back();
    last.insert(last.begin(), part);
    accum *= part.shape().as_int();
    parts.pop_back();
  } while (accum < reductionSize);
  parts.push_back(tcg::make_layout(last));

  // Print the resulting iteration space.
  LLVM_DEBUG({
    SmallVector<int64_t> tempShape;
    for (size_t i = 0, n = parts.size() - 1; i < n; ++i) {
      tempShape.push_back(parts[i].shape().as_int());
    }
    llvm::dbgs() << kDebugIndent << "Iteration space: (";
    llvm::interleaveComma(tempShape, llvm::dbgs());
    llvm::dbgs() << ")\n";
  });

  // Build the resulting reduction source.
  auto viewLayout = tcg::make_layout(parts);
  return ReductionSourceAttr::get(getContext(), viewLayout.toString(),
                                  underlying);
}

//===----------------------------------------------------------------------===//
// MatmulSourceAttr
//===----------------------------------------------------------------------===//

namespace {

/// Return coalesced layout where each sub-layout belongs to a single group
/// in the given profile. Returns std::nullopt if a mode cannot be split along
/// the group boundaries (e.g. a reshaped and transposed view whose stride does
/// not divide the cumulative group size).
std::optional<tcg::Layout> normalizeLayout(const tcg::Layout &layout,
                                           ArrayRef<int64_t> profile) {
  auto flat = tcg::coalesce(layout);
  std::vector<tcg::Layout> parts;
  for (size_t i = 0, n = tcg::rank(flat); i < n; ++i) {
    // Extract shape/stride from the layout.
    auto part = tcg::get(flat, i);
    int64_t shape = part.shape().as_int();
    int64_t stride = part.stride().as_int();

    // Keep the broadcasted dimensions.
    if (stride == 0) {
      parts.push_back(part);
      continue;
    }

    // Split the layout into logical groups (defined by the profile). Physical
    // strides still determine which groups a mode spans, while suffix products
    // identify the last-dimension-fastest group boundaries.
    int64_t accum = 1;
    std::vector<tcg::Layout> splitParts;
    for (int64_t size : llvm::reverse(profile)) {
      // Skip groups not matching the layout.
      accum *= size;
      if (stride >= accum) {
        continue;
      }
      if (shape * stride <= accum) {
        splitParts.emplace_back(shape, stride);
        break;
      }
      // More groups are matching the layout.
      if (accum % stride != 0) {
        LLVM_DEBUG(llvm::dbgs()
                   << "Cannot split layout mode (" << shape << ":" << stride
                   << ") at group boundary " << accum << "\n");
        return std::nullopt;
      }
      int64_t n = accum / stride;
      if (shape % n != 0) {
        return std::nullopt;
      }
      splitParts.emplace_back(n, stride);
      shape /= n;
      stride *= n;
    }
    parts.insert(parts.end(), splitParts.rbegin(), splitParts.rend());
  }
  return tcg::make_layout(parts);
}

/// Extract and sort shape sizes for the given stride range.
SmallVector<int64_t> extractSizes(const tcg::Layout &layout, int64_t start,
                                  int64_t size) {
  // Filter layout components matching the range.
  std::vector<tcg::Layout> parts;
  for (size_t i = 0, n = tcg::rank(layout); i < n; ++i) {
    auto part = tcg::get(layout, i);
    int64_t stride = part.stride().as_int();
    if (stride >= start && stride < start * size) {
      parts.push_back(part);
    }
  }
  // Operand shapes use last-dimension-fastest factor order. For example,
  // batch factors (2,3):(3,1) must stay (2,3), not become (3,2).
  // A transposed output view can expose both factors separately.
  llvm::sort(parts, [](const auto &lhs, const auto &rhs) {
    return lhs.stride().as_int() > rhs.stride().as_int();
  });

  SmallVector<int64_t> result;
  for (size_t i = 0; i < parts.size(); ++i) {
    result.push_back(parts[i].shape().as_int());
  }
  return result;
}

/// Split a normalized source shape at the operand group boundaries.
llvm::FailureOr<SmallVector<int64_t>>
splitNormalizedShape(ArrayRef<int64_t> shape, ArrayRef<int64_t> profile) {
  // Remove unit dimensions (helper).
  auto removeUnitDimensions = [](ArrayRef<int64_t> shape) {
    return SmallVector<int64_t>(
        llvm::make_filter_range(shape, [](int64_t n) { return n != 1; }));
  };
  return getCommonIterationSpace(
      {removeUnitDimensions(shape), removeUnitDimensions(profile)});
};

/// Appends strides of a group of operand dimensions, given the stride of the
/// innermost one.
void appendOperandStrides(SmallVectorImpl<int64_t> &out,
                          ArrayRef<int64_t> shape, int64_t baseStride) {
  SmallVector<int64_t> strides;
  int64_t stride = baseStride;
  for (int64_t size : llvm::reverse(shape)) {
    strides.push_back(stride);
    stride *= size;
  }
  out.append(strides.rbegin(), strides.rend());
}

/// Returns the strides that the LHS dimensions of a matmul take in its view.
llvm::FailureOr<SmallVector<int64_t>>
getLhsExpectedStrides(MatmulSourceAttr attr) {
  SmallVector<int64_t> result;
  SmallVector<int64_t> shape = attr.getLhs().getShape();
  auto m = findDimensionWithSuffixProduct(shape, attr.getM() * attr.getK());
  auto k = findDimensionWithSuffixProduct(shape, attr.getK());
  if (failed(m) || failed(k)) {
    return llvm::failure();
  }
  int64_t mnk = attr.getM() * attr.getN() * attr.getK();
  appendOperandStrides(result, ArrayRef(shape).take_front(*m), mnk);
  appendOperandStrides(result, ArrayRef(shape).slice(*m, *k - *m),
                       attr.getN() * attr.getK());
  appendOperandStrides(result, ArrayRef(shape).drop_front(*k), 1);
  return result;
}

/// Returns the strides that the RHS dimensions of a matmul take in its view.
llvm::FailureOr<SmallVector<int64_t>>
getRhsExpectedStrides(MatmulSourceAttr attr) {
  SmallVector<int64_t> result;
  SmallVector<int64_t> shape = attr.getRhs().getShape();
  auto k = findDimensionWithSuffixProduct(shape, attr.getK() * attr.getN());
  auto n = findDimensionWithSuffixProduct(shape, attr.getN());
  if (failed(k) || failed(n)) {
    return llvm::failure();
  }
  int64_t mnk = attr.getM() * attr.getN() * attr.getK();
  appendOperandStrides(result, ArrayRef(shape).take_front(*k), mnk);
  appendOperandStrides(result, ArrayRef(shape).slice(*k, *n - *k), 1);
  appendOperandStrides(result, ArrayRef(shape).drop_front(*n), attr.getK());
  return result;
}

/// Build map of strides to dimension index for the output view layout.
std::unordered_map<int64_t, size_t>
buildDimensionMap(const tcg::Layout &layout) {
  std::unordered_map<int64_t, size_t> result;
  auto flat = tcg::flatten(layout);
  for (size_t i = 0, n = tcg::rank(flat); i < n; ++i) {
    int64_t stride = tcg::get(flat, i).stride().as_int();
    result.insert({stride, i});
  }
  return result;
}

} // namespace

LogicalResult
MatmulSourceAttr::verify(::llvm::function_ref<InFlightDiagnostic()> emitError,
                         StringRef view, int64_t b, int64_t m, int64_t n,
                         int64_t k, LayoutSourceAttrInterface lhs,
                         LayoutSourceAttrInterface rhs) {
  auto cgView = tcg::from_string<tcg::Layout>(view);
  if (!cgView.has_value()) {
    return emitError() << "Invalid view: " << view;
  }
  if (!tcg::is_static(*cgView)) {
    return emitError() << "Matmul view must have static shape and stride: "
                       << view;
  }

  SmallVector<int64_t> lhsShape = lhs.getShape();
  if (product(lhsShape) == kDynamic) {
    return emitError() << "Dynamic shapes for matmul are not supported";
  }
  if (product(lhsShape) != b * m * k) {
    return emitError() << "Incorrect underlying LHS layout";
  }

  SmallVector<int64_t> rhsShape = rhs.getShape();
  if (product(rhsShape) == kDynamic) {
    return emitError() << "Dynamic shapes for matmul are not supported";
  }
  if (product(rhsShape) != b * n * k) {
    return emitError() << "Incorrect underlying RHS layout";
  }

  int64_t viewSize = 1;
  auto flat = tcg::flatten(*cgView);
  for (size_t i = 0, n = tcg::rank(flat); i < n; ++i) {
    auto part = tcg::get(flat, i);
    if (part.stride().as_int() != 0) {
      viewSize *= part.shape().as_int();
    }
  }
  if (viewSize != b * m * n * k) {
    return emitError() << "Incorrect matmul view size";
  }

  return success();
}

tcg::Layout MatmulSourceAttr::getCuteLayout() const {
  auto result = tcg::from_string<tcg::Layout>(getView());
  if (!result) {
    return tcg::Layout(tcg::CgErrorT{});
  }
  return *result;
}

SmallVector<int64_t> MatmulSourceAttr::getContractingShape() const {
  auto layout = getCuteLayout();
  auto last = tcg::get(layout, tcg::rank(layout) - 1);
  SmallVector<int64_t> result;
  for (size_t i = 0, n = tcg::rank(last); i < n; ++i) {
    result.push_back(tcg::static_size(last, i));
  }
  return result;
}

llvm::FailureOr<SmallVector<size_t>>
MatmulSourceAttr::getLhsDimensionMap() const {
  // For a scalar source, the expected operand strides may not match any
  // stride in the normalized matmul view. Map its retained unit axes directly
  // to the K=1 mode instead of using stride matching.
  SmallVector<int64_t> shape = getLhs().getShape();
  if (getK() == 1 && llvm::all_of(shape, [](int64_t n) { return n == 1; })) {
    size_t contractingDimension = tcg::rank(tcg::flatten(getCuteLayout())) - 1;
    return SmallVector<size_t>(shape.size(), contractingDimension);
  }
  auto expected = getLhsExpectedStrides(*this);
  if (failed(expected)) {
    return llvm::failure();
  }
  // Map strides to output dimensions.
  SmallVector<size_t> result;
  auto dimensionMap = buildDimensionMap(getCuteLayout());
  for (int64_t stride : *expected) {
    auto it = dimensionMap.find(stride);
    if (it == dimensionMap.end()) {
      LLVM_DEBUG(llvm::dbgs() << "Cannot find output dimension for stride "
                              << stride << " (LHS)\n");
      return llvm::failure();
    }
    result.push_back(it->second);
  }
  return result;
}

llvm::FailureOr<SmallVector<size_t>>
MatmulSourceAttr::getRhsDimensionMap() const {
  // As for the LHS, a scalar source's expected strides may not match the view.
  // Map its retained unit axes directly to the synthetic K=1 mode.
  SmallVector<int64_t> shape = getRhs().getShape();
  if (getK() == 1 && llvm::all_of(shape, [](int64_t n) { return n == 1; })) {
    size_t contractingDimension = tcg::rank(tcg::flatten(getCuteLayout())) - 1;
    return SmallVector<size_t>(shape.size(), contractingDimension);
  }
  auto expected = getRhsExpectedStrides(*this);
  if (failed(expected)) {
    return llvm::failure();
  }
  // Map strides to output dimensions.
  SmallVector<size_t> result;
  auto dimensionMap = buildDimensionMap(getCuteLayout());
  for (int64_t stride : *expected) {
    auto it = dimensionMap.find(stride);
    if (it == dimensionMap.end()) {
      LLVM_DEBUG(llvm::dbgs() << "Cannot find output dimension for stride "
                              << stride << " (RHS)\n");
      return llvm::failure();
    }
    result.push_back(it->second);
  }
  return result;
}

SmallVector<int64_t> MatmulSourceAttr::getShape() const {
  auto layout = getCuteLayout();
  SmallVector<int64_t> result;
  for (size_t i = 0, n = tcg::rank(layout) - 1; i < n; ++i) {
    result.push_back(tcg::static_size(layout, i));
  }
  return result;
}

LayoutSourceAttrInterface
MatmulSourceAttr::reshape(ArrayRef<int64_t> newShape) const {
  auto viewAttr = TensorSourceAttr::get(getContext(), 0, 0, getView(), {});
  SmallVector<int64_t> shape(newShape.begin(), newShape.end());
  shape.push_back(getK());
  auto newAttr = dyn_cast_or_null<TensorSourceAttr>(viewAttr.reshape(shape));
  return newAttr
             ? MatmulSourceAttr::get(getContext(),
                                     newAttr.getCuteLayout().toString(), getB(),
                                     getM(), getN(), getK(), getLhs(), getRhs())
             : nullptr;
}

LayoutSourceAttrInterface
MatmulSourceAttr::broadcast(ArrayRef<int64_t> newShape) const {
  auto viewAttr = TensorSourceAttr::get(getContext(), 0, 0, getView(), {});
  SmallVector<int64_t> shape(newShape.begin(), newShape.end());
  shape.push_back(getK());
  auto newAttr = dyn_cast_or_null<TensorSourceAttr>(viewAttr.broadcast(shape));
  return newAttr
             ? MatmulSourceAttr::get(getContext(),
                                     newAttr.getCuteLayout().toString(), getB(),
                                     getM(), getN(), getK(), getLhs(), getRhs())
             : nullptr;
}

LayoutSourceAttrInterface
MatmulSourceAttr::transpose(ArrayRef<int64_t> permutation) const {
  auto viewAttr = TensorSourceAttr::get(getContext(), 0, 0, getView(), {});
  SmallVector<int64_t> temp(permutation.begin(), permutation.end());
  temp.push_back(permutation.size());
  auto newAttr = dyn_cast_or_null<TensorSourceAttr>(viewAttr.transpose(temp));
  return newAttr
             ? MatmulSourceAttr::get(getContext(),
                                     newAttr.getCuteLayout().toString(), getB(),
                                     getM(), getN(), getK(), getLhs(), getRhs())
             : nullptr;
}

LayoutSourceAttrInterface
MatmulSourceAttr::slice(ArrayRef<int64_t> starts, ArrayRef<int64_t> limits,
                        ArrayRef<int64_t> strides) const {
  // Only spatial dimensions can be sliced. A sliced dimension must be a single
  // view leaf (uniform stride) that corresponds to a whole dimension of the
  // LHS (M), RHS (N), or both (batch) operands.
  auto view = getCuteLayout();
  SmallVector<int64_t> newSizes;
  llvm::DenseMap<size_t, DimSlice> leafSlices;
  if (!collectLeafSlices(view, starts, limits, strides, newSizes, leafSlices)) {
    return nullptr;
  }
  if (leafSlices.empty()) {
    return *this;
  }

  // Operand dimensions are located by their expected view stride. Unlike
  // getLhs/RhsDimensionMap, this does not require every operand dimension to
  // have a view leaf: unit dimensions (e.g. a batch sliced down to size 1) have
  // zero stride in the view and are never the target of a slice.
  auto lhsStrides = getLhsExpectedStrides(*this);
  auto rhsStrides = getRhsExpectedStrides(*this);
  if (failed(lhsStrides) || failed(rhsStrides)) {
    return nullptr;
  }

  auto flat = tcg::flatten(view);
  LayoutSourceAttrInterface lhs = getLhs(), rhs = getRhs();
  SmallVector<int64_t> lhsShape = lhs.getShape(), rhsShape = rhs.getShape();
  int64_t newB = getB(), newM = getM(), newN = getN();
  for (auto [leaf, slice] : leafSlices) {
    int64_t size = tcg::get(flat, leaf).shape().as_int();
    int64_t stride = tcg::get(flat, leaf).stride().as_int();
    int64_t count = slice.count();
    if (stride == 0) {
      continue; // Broadcast: only the extent changes.
    }

    // Classify the leaf by the stride range it occupies in the logical view.
    int64_t &extent = stride >= getM() * getN() * getK() ? newB
                      : stride >= getN() * getK()        ? newM
                                                         : newN;
    bool isBatch = stride >= getM() * getN() * getK();
    bool isLhs = isBatch || stride >= getN() * getK();
    bool isRhs = isBatch || (!isLhs && stride >= getK());
    if (!isLhs && !isRhs) {
      return nullptr;
    }
    extent = extent / size * count;

    auto apply = [&](ArrayRef<int64_t> expected, ArrayRef<int64_t> shape,
                     LayoutSourceAttrInterface &source) {
      for (size_t dim = 0; dim < expected.size(); ++dim) {
        if (expected[dim] == stride && shape[dim] == size) {
          source = sliceSourceDim(source, dim, slice);
          return static_cast<bool>(source);
        }
      }
      return false;
    };
    if ((isLhs && !apply(*lhsStrides, lhsShape, lhs)) ||
        (isRhs && !apply(*rhsStrides, rhsShape, rhs))) {
      LLVM_DEBUG(llvm::dbgs() << "Cannot slice: leaf " << leaf
                              << " is not a whole operand dimension\n");
      return nullptr;
    }
  }

  auto newView = resizeDenseView(view, newSizes);
  if (!newView) {
    return nullptr;
  }
  return MatmulSourceAttr::get(getContext(), newView->toString(), newB, newM,
                               newN, getK(), lhs, rhs);
}

LayoutSourceAttrInterface MatmulSourceAttr::normalize() const {
  LLVM_DEBUG(llvm::dbgs() << "Computing iteration space for matmul\n");
  [[maybe_unused]] static constexpr llvm::StringRef kTab = "    ";

  // Retain normalized producers as well as their shapes. In particular, a
  // reduction operand must preserve the source reordering done by normalize().
  auto lhsResult = getLhs().normalize();
  auto rhsResult = getRhs().normalize();
  if (!lhsResult || !rhsResult) {
    return nullptr;
  }

  // [1] Compute LHS iteration space and get boundaries.
  auto lhsIterSpace =
      splitNormalizedShape(lhsResult.getShape(), {getB(), getM(), getK()});
  if (llvm::failed(lhsIterSpace)) {
    LLVM_DEBUG(llvm::dbgs() << "Cannot normalize LHS source\n");
    return nullptr;
  }

  auto lhsM = findDimensionWithSuffixProduct(*lhsIterSpace, getM() * getK());
  auto lhsK = findDimensionWithSuffixProduct(*lhsIterSpace, getK());
  assert(llvm::succeeded(lhsM) && llvm::succeeded(lhsK));

  // [2] Compute RHS iteration space and get boundaries.
  auto rhsIterSpace =
      splitNormalizedShape(rhsResult.getShape(), {getB(), getK(), getN()});
  if (llvm::failed(rhsIterSpace)) {
    LLVM_DEBUG(llvm::dbgs() << "Cannot normalize RHS source\n");
    return nullptr;
  }

  auto rhsK = findDimensionWithSuffixProduct(*rhsIterSpace, getK() * getN());
  auto rhsN = findDimensionWithSuffixProduct(*rhsIterSpace, getN());
  assert(llvm::succeeded(rhsK) && llvm::succeeded(rhsN));

  // [3] Normalize output layout.
  auto outputOrNone =
      normalizeLayout(getCuteLayout(), {getB(), getM(), getN(), getK()});
  if (!outputOrNone) {
    LLVM_DEBUG(llvm::dbgs() << "Cannot normalize output layout\n");
    return nullptr;
  }
  tcg::Layout output = *outputOrNone;
  LLVM_DEBUG(llvm::dbgs() << kTab << "Normalized output layout: "
                          << output.toString() << "\n");

  // [4] Compute iteration space for batch dimensions.
  SmallVector<int64_t> batchShape;
  if (getB() > 1) {
    SmallVector<int64_t> lhsBatch(lhsIterSpace->begin(),
                                  lhsIterSpace->begin() + *lhsM);
    SmallVector<int64_t> rhsBatch(rhsIterSpace->begin(),
                                  rhsIterSpace->begin() + *rhsK);
    SmallVector<int64_t> outBatch =
        extractSizes(output, getM() * getN() * getK(), getB());
    auto batchIterSpace =
        getCommonIterationSpace({lhsBatch, rhsBatch, outBatch});
    if (llvm::failed(batchIterSpace)) {
      LLVM_DEBUG(llvm::dbgs() << "Cannot infer shape for batch dimensions\n");
      return nullptr;
    }
    batchShape = std::move(*batchIterSpace);
    LLVM_DEBUG({
      llvm::dbgs() << kTab << "Batch dimensions: (";
      llvm::interleaveComma(batchShape, llvm::dbgs());
      llvm::dbgs() << ")\n";
    });
  }

  // [5] Compute iteration space for LHS noncontracting dimension.
  SmallVector<int64_t> lhsNoncontracting(lhsIterSpace->begin() + *lhsM,
                                         lhsIterSpace->begin() + *lhsK);
  SmallVector<int64_t> outLhs = extractSizes(output, getN() * getK(), getM());
  auto mShape = getCommonIterationSpace({lhsNoncontracting, outLhs});
  if (llvm::failed(mShape)) {
    LLVM_DEBUG(llvm::dbgs()
               << "Cannot infer shape for LHS noncontracting dimension\n");
    return nullptr;
  }
  LLVM_DEBUG({
    llvm::dbgs() << kTab << "Noncontracting LHS: (";
    llvm::interleaveComma(*mShape, llvm::dbgs());
    llvm::dbgs() << ")\n";
  });

  // [6] Compute iteration space for RHS noncontracting dimension.
  SmallVector<int64_t> rhsNoncontracting(rhsIterSpace->begin() + *rhsN,
                                         rhsIterSpace->end());
  SmallVector<int64_t> outRhs = extractSizes(output, getK(), getN());
  auto nShape = getCommonIterationSpace({rhsNoncontracting, outRhs});
  if (llvm::failed(nShape)) {
    LLVM_DEBUG(llvm::dbgs()
               << "Cannot infer shape for RHS noncontracting dimension\n");
    return nullptr;
  }
  LLVM_DEBUG({
    llvm::dbgs() << kTab << "Noncontracting RHS: (";
    llvm::interleaveComma(*nShape, llvm::dbgs());
    llvm::dbgs() << ")\n";
  });

  // [7] Compute iteration space for contracting dimension.
  SmallVector<int64_t> lhsContracting(lhsIterSpace->begin() + *lhsK,
                                      lhsIterSpace->end());
  SmallVector<int64_t> rhsContracting(rhsIterSpace->begin() + *rhsK,
                                      rhsIterSpace->begin() + *rhsN);
  auto kShape = getCommonIterationSpace({lhsContracting, rhsContracting});
  if (llvm::failed(kShape)) {
    LLVM_DEBUG(llvm::dbgs()
               << "Cannot infer shape for contracting dimension\n");
    return nullptr;
  }
  LLVM_DEBUG({
    llvm::dbgs() << kTab << "Contracting dimension: (";
    llvm::interleaveComma(*kShape, llvm::dbgs());
    llvm::dbgs() << ")\n";
  });

  // [8] Reshape LHS underlying source, if necessary.
  SmallVector<int64_t> lhsTarget = batchShape;
  lhsTarget.insert(lhsTarget.end(), mShape->begin(), mShape->end());
  lhsTarget.insert(lhsTarget.end(), kShape->begin(), kShape->end());
  if (lhsTarget.empty()) {
    lhsTarget.push_back(1);
  }

  if (lhsResult.getShape() != lhsTarget) {
    lhsResult = lhsResult.reshape(lhsTarget);
    if (!lhsResult) {
      LLVM_DEBUG(llvm::dbgs() << "Reshape of the LHS source failed\n");
      return nullptr;
    }
  }

  // [9] Reshape RHS underlying source, if necessary.
  SmallVector<int64_t> rhsTarget = batchShape;
  rhsTarget.insert(rhsTarget.end(), kShape->begin(), kShape->end());
  rhsTarget.insert(rhsTarget.end(), nShape->begin(), nShape->end());
  if (rhsTarget.empty()) {
    rhsTarget.push_back(1);
  }

  if (rhsResult.getShape() != rhsTarget) {
    rhsResult = rhsResult.reshape(rhsTarget);
    if (!rhsResult) {
      LLVM_DEBUG(llvm::dbgs() << "Reshape of the RHS source failed\n");
      return nullptr;
    }
  }

  // [10] Build the resulting view layout.
  SmallVector<int64_t> profile = batchShape;
  profile.insert(profile.end(), mShape->begin(), mShape->end());
  profile.insert(profile.end(), nShape->begin(), nShape->end());
  profile.insert(profile.end(), kShape->begin(), kShape->end());

  auto viewLayoutOrNone = normalizeLayout(getCuteLayout(), profile);
  if (!viewLayoutOrNone) {
    LLVM_DEBUG(llvm::dbgs() << "Cannot normalize output layout\n");
    return nullptr;
  }
  tcg::Layout viewLayout = *viewLayoutOrNone;
  LLVM_DEBUG(llvm::dbgs() << kTab << "Resulting output layout: "
                          << viewLayout.toString() << "\n");

  // Separate the contracting dimensions.
  if (kShape->size() > 1) {
    size_t rank = tcg::rank(viewLayout);
    size_t split = rank - kShape->size();
    auto contracting = tcg::take(split, rank, viewLayout);
    viewLayout = tcg::take(0, split, viewLayout);
    viewLayout.append(contracting);
  } else if (kShape->empty()) {
    viewLayout.append(tcg::Layout(1, 0));
  }

  // Build the resulting matmul source.
  return MatmulSourceAttr::get(getContext(), viewLayout.toString(), getB(),
                               getM(), getN(), getK(), lhsResult, rhsResult);
}

//===----------------------------------------------------------------------===//
// IterSpaceDimDomainsAttr
//===----------------------------------------------------------------------===//

/// Format: `[<state>, <state>, ...]` where each `<state>` is `undef` or `def`.
/// Example: `[def, undef, def]`

Attribute IterSpaceDimDomainsAttr::parse(AsmParser &parser, Type type) {
  if (parser.parseLSquare()) {
    return {};
  }

  SmallVector<DimState> values;
  if (parser.parseCommaSeparatedList([&]() -> ParseResult {
        StringRef keyword;
        if (parser.parseKeyword(&keyword)) {
          return failure();
        }
        auto value = symbolizeDimState(keyword);
        if (!value) {
          parser.emitError(parser.getCurrentLocation(),
                           "unknown dimension state keyword: ")
              << keyword;
          return failure();
        }
        values.push_back(*value);
        return success();
      })) {
    return {};
  }

  if (parser.parseRSquare()) {
    return {};
  }

  return IterSpaceDimDomainsAttr::get(parser.getContext(), values);
}

void IterSpaceDimDomainsAttr::print(AsmPrinter &printer) const {
  printer << "[";
  llvm::interleaveComma(getValue(), printer, [&](DimState state) {
    printer << stringifyDimState(state);
  });
  printer << "]";
}

} // namespace mlir::nv_tensor_ir
