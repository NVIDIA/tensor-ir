// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSORIR_DIALECT_TENSORATTRS_TD
#define TENSORIR_DIALECT_TENSORATTRS_TD

include "tensor_ir/Dialect/TensorDialect.td"
include "tensor_ir/Dialect/TensorEnums.td"
include "mlir/IR/TensorEncoding.td"

def ExpRoundingModeAttr
    : EnumAttr<TensorIR_Dialect, ExpRoundingMode, "exp_rounding_mode"> {
  let assemblyFormat = "`<` $value `>`";
}

def TriangleAttr : EnumAttr<TensorIR_Dialect, Triangle, "triangle"> {
  let assemblyFormat = "`<` $value `>`";
}

def TilePaddingAttr
    : EnumAttr<TensorIR_Dialect, TilePadding, "tile_padding"> {
  let summary = "Padding value for partially out-of-bounds tile loads";
  let assemblyFormat = "`<` $value `>`";
}

def ReductionModeAttr : EnumAttr<TensorIR_Dialect, ReductionMode, "reduction_mode"> {
  let assemblyFormat = "`<` $value `>`";
}

def RoundingModeAttr : EnumAttr<TensorIR_Dialect, RoundingMode, "rounding_mode"> {
  let assemblyFormat = "`<` $value `>`";
}

def IntegerOverflowAttr
    : EnumAttr<TensorIR_Dialect, IntegerOverflow, "overflow"> {
  let assemblyFormat = "`<` $value `>`";
}

def InputPrecisionAttr
    : EnumAttr<TensorIR_Dialect, InputPrecision, "input_precision"> {
  let assemblyFormat = "`<` $value `>`";
}

class TensorIRAttr<string name, string attrMnemonic, list<Trait> traits=[]> : AttrDef<TensorIR_Dialect, name, traits> {
  let mnemonic = attrMnemonic;
}

def CudaTileBinaryAttr : TensorIRAttr<"CudaTileBinary", "cuda_tile_binary"> {
  let summary = "Compiled CUDA Tile device resource and its interpretation";
  let description = [{
    Describes the device code in a `CudaTileCompilationAttr`. `data` references a
    nonempty, rank-one i8 resource containing TileIR bytecode or a cubin, as
    selected by `format` (`tileir` or `cubin`). `target` identifies the
    kernel's SM architecture and portability contract.

    `bytecodeVersion`, when present, contains the TileIR version's major, minor,
    and tag components. It is absent for cubins and for bytecode whose version
    is unknown. The major and minor components fit in uint8, and the tag fits
    in uint16.
  }];
  let parameters = (ins "DenseI8ResourceElementsAttr":$data,
                        EnumParameter<CudaTileBinaryFormat>:$format,
                        StringRefParameter<"">:$target,
                        OptionalParameter<"DenseI32ArrayAttr">:$bytecodeVersion);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

def EntrypointMetadataAttr : TensorIRAttr<"EntrypointMetadata", "entrypoint_metadata"> {
  let summary = "Host entrypoint name and logical input/result signature";
  let description = [{
    Preserves the logical entrypoint of a host function as
    `nv_tensor_ir.entrypoint_metadata`. `name` is the entrypoint name runtimes
    select it by, such as the source graph name, and names its exported host
    symbols. Result destinations remain results in `signature` even when
    bufferization appends them to the function's arguments.

    Each record in a module's `nv_tensor_ir.host_entrypoints` list names an
    exported host symbol instead, with the signature of its entrypoint.
  }];
  let parameters = (ins StringRefParameter<"">:$name, "FunctionType":$signature);
  let genVerifyDecl = 1;
  let assemblyFormat = "`<` struct(params) `>`";
}

def KernelMetadataAttr : TensorIRAttr<"KernelMetadata", "kernel_metadata"> {
  let summary = "Kernel symbol, logical argument ABI, and launch metadata";
  let description = [{
    Carries a device kernel's logical ABI as
    `nv_tensor_ir.kernel_metadata`. Compiled records are collected in the
    module's `CudaTileCompilationAttr` in kernel ordinal order. `kernel_name`
    identifies the device kernel symbol. `signature` describes inputs and
    result destinations as scalar types or memrefs. Identity layouts denote
    implicit contiguous strides. Explicit strided layouts may describe host
    views: their offsets are dynamic or fit in signed i32.

    `uses_pdl` records whether the device entrypoint waits on a grid dependency
    and supports programmatic dependent launch.

    `static_grid`, when present, holds the x, y, and z launch grid dimensions,
    each at least one, that every launch of the kernel uses. It is absent when
    only the host code can compute the grid.
  }];
  let parameters = (ins
      StringRefParameter<"">:$kernel_name,
      "FunctionType":$signature,
      "bool":$uses_pdl,
      OptionalParameter<"DenseI32ArrayAttr">:$static_grid);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

def CudaTileCompilationAttr : TensorIRAttr<"CudaTileCompilation", "cuda_tile_compilation"> {
  let summary = "Compiled CUDA Tile device code, kernel records, and remarks";
  let description = [{
    Stores the result of `tir-cuda-tile-to-binary` under the module's
    `nv_tensor_ir.cuda_tile_compilation` attribute. `binary` describes the
    compiled device resource. `kernels` contains `KernelMetadataAttr` records
    in kernel ordinal order, or is empty when the input has no logical kernel
    metadata. Optional `remarks` contains LLVM optimization remark YAML.
  }];
  let parameters = (ins "CudaTileBinaryAttr":$binary,
                        "ArrayAttr":$kernels,
                        OptionalParameter<"StringAttr">:$remarks);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

def MemLayoutAttr : TensorIRAttr<"MemLayout", "mem_layout"> {
  let summary = "Memory layout of a TensorIR boundary buffer";
  let description = [{
    The value of the `nv_tensor_ir.mem_layout` argument and result attribute
    of an `nv_tensor_ir.graph` and of a bufferized function. It describes the
    storage behind a boundary tensor or memref with two optional fields:

    - `strides` lists one stride per tensor dimension, measured in elements. A
      stride is either a static non-negative integer or `?`, a stride known
      only at run time. A dynamic stride may carry the integer width of its
      run-time value (`i32` by default) and a positive power-of-two divisor of
      its value (1 by default). A tensor without strides is row-major. On a
      memref (where no explicit layout means the identity layout), only a
      non-identity strided layout may repeat its stride list here, and that
      list must match the memref type's layout.
    - `alignment` is the guaranteed byte alignment of the buffer's base
      pointer. Without it, the alignment is the element size.

    ```mlir
    nv_tensor_ir.graph @g(
        %a: tensor<?x?xf16> {nv_tensor_ir.mem_layout =
              #nv_tensor_ir.mem_layout<strides = [?<div = 8>, 1], alignment = 16>},
        %b: tensor<?x?x?xf16> {nv_tensor_ir.mem_layout =
              #nv_tensor_ir.mem_layout<strides = [?<i64>, 1, ?<i64, div = 16>]>},
        %c: tensor<4x8xf16> {nv_tensor_ir.mem_layout =
              #nv_tensor_ir.mem_layout<alignment = 16>})
    ```

    `strides` holds `ShapedType::kDynamic` for a dynamic stride, and is empty
    when the layout has no strides. Static strides have divisor 1 and width
    32.
  }];
  let parameters = (ins
    ArrayRefParameter<"int64_t", "stride per dimension">:$strides,
    ArrayRefParameter<"int64_t", "divisor per dimension">:$divisibility,
    ArrayRefParameter<"int32_t", "integer width per dimension">:$widths,
    OptionalParameter<"std::optional<int64_t>", "base pointer alignment in bytes">:$alignment
  );
  let builders = [
    AttrBuilder<(ins "::llvm::ArrayRef<int64_t>":$strides,
                     CArg<"std::optional<int64_t>", "std::nullopt">:$alignment)>
  ];
  let extraClassDeclaration = [{
    /// Returns true if the layout lists strides.
    bool hasStrides() const { return !getStrides().empty(); }

    /// Returns true if the stride of `dim` is known only at run time.
    bool isDynamicStride(size_t dim) const;

    /// The strides as a cutegen stride with the same divisors and widths.
    ::mlir::nv_tensor_ir::tcutegen::Stride getCuteStride() const;
  }];
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

def TensorIR_FloatAttr : Attr<CPred<"::llvm::isa<::mlir::FloatAttr>($_self)">, "TensorIR floating-point attribute"> {
  let storageType = [{ ::mlir::FloatAttr }];
  let returnType = [{ ::llvm::APFloat }];
  let convertFromStorage = "$_self.getValue()";
  let constBuilderCall = "::mlir::FloatAttr::get($_builder.getF32Type(), $0)";
}

#endif // TENSORIR_DIALECT_TENSORATTRS_TD
