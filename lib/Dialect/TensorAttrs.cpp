// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Dialect/TensorIRAttrs.h"
#include "tensor_ir/Options/OptionsEnums.h"

#include "mlir/IR/BuiltinTypes.h"

#include <cstdint>

namespace mlir::nv_tensor_ir {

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

} // namespace mlir::nv_tensor_ir
