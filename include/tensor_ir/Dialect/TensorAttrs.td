// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSORIR_DIALECT_TENSORATTRS_TD
#define TENSORIR_DIALECT_TENSORATTRS_TD

include "tensor_ir/Dialect/TensorDialect.td"
include "tensor_ir/Dialect/TensorEnums.td"
include "tensor_ir/Dialect/TensorAttrInterfaces.td"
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
      its value (1 by default). A tensor without strides is row-major. Memref
      arguments carry their strides in the memref type and have none here.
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

def PolyExprAttr : TensorIRAttr<"PolyExpr", "poly"> {
  let summary = "Multi-variate integer polynomial in symbols `s<N>`";
  let description = [{
    A polynomial with integer coefficients over symbols `s0, s1, ...`, such
    as `s0*s1^2 + 2*s1^4*s4^2`. What a symbol stands for is up to the user of
    the attribute.

    The attribute does not hold a `PolyExpr`: a `PolyExpr` is a handle into a
    mutable `PolyExprContext`, which an attribute must not reference. It
    instead stores the canonical term list in compressed-sparse-row form,
    mirroring `PolyExpr::Storage`:

    - `coefficients[i]` is the (non-zero) coefficient of term `i`.
    - Term `i` has the powers `variables[j]^exponents[j]` for `j` in
      `[offsets[i], offsets[i + 1])`, with ascending variables and exponents
      of at least one. A constant term has no powers.
    - `offsets` has one more element than `coefficients` and starts at zero.
    - Terms are in `PolyExpr`'s canonical order, so equal polynomials are
      the same attribute.

    `get(context, expr)` builds the attribute from a `PolyExpr`, and
    `getExpr(polyContext)` converts it back to a `PolyExpr` in any context.
    Coefficients must fit in `int64_t`.

    The assembly format is the text of `PolyExpr::printStored`. Terms and
    whitespace may be written in any order and spacing when parsing.

    Example: #nv_tensor_ir.poly<s0*s1^2 + 2*s1^4*s4^2>
  }];
  let parameters = (ins ArrayRefParameter<"int64_t">:$coefficients,
                        ArrayRefParameter<"uint32_t">:$offsets,
                        ArrayRefParameter<"uint32_t">:$variables,
                        ArrayRefParameter<"uint32_t">:$exponents);
  // The syntax is the text of `PolyExpr::printStored`, which contains `^`. The
  // lexer turns `^<exponent>` into a block-id token that `AsmParser` cannot
  // consume, so no declarative format (not even `custom<>`) can parse it; the
  // C++ parser reads the raw spelling instead.
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    /// Builds the attribute for `expr`. Returns null if `expr` is invalid or a
    /// coefficient does not fit in `int64_t`.
    static PolyExprAttr get(::mlir::MLIRContext *context, PolyExpr expr);

    /// Builds the constant polynomial `value`.
    static PolyExprAttr getConstant(::mlir::MLIRContext *context,
                                    int64_t value);

    /// Converts the attribute to a polynomial in `context`.
    PolyExpr getExpr(PolyExprContext &context) const;

    /// Returns the value if the polynomial is a constant (including zero).
    std::optional<int64_t> getConstantValue() const;
  }];
}

def TensorSourceAttr : TensorIRAttr<"TensorSource", "tensor_source",
    [DeclareAttrInterfaceMethods<LayoutSourceAttrInterface>]> {
  let summary = [{
    Represents a simple layout annotation for an input (source) tensor.
  }];
  let description = [{
    Represents a simple layout annotation for an input (source) tensor.

    `tensor_id` is the index of the input argument that this layout applies to.

    `offset` is the offset of the current layout in the input tensor. This is
    primarily used for slice-like operations.

    `layout` is the actual layout annotation for the Tensor. This represents
    how the tensor is laid out in the memory.

    `layout` should be a valid string representation of a tcutegen::Layout.

    `dynamicValueMapping` specifies the mapping from runtime-backed dynamic
    dimensions in the layout to their corresponding runtime values. A dynamic
    shape dimension with static zero stride is a logical broadcast extent and
    does not consume a runtime value from this tensor. For a layout with N other
    dynamic dimensions (marked by `?` in either shape or strides), this must be
    a permutation of [0, 1, ..., N-1], indicating which runtime argument
    provides each dynamic value. The permutation allows flexible ordering when
    multiple tensors share dynamic dimensions in different orders. Empty for
    tensors with no runtime-backed dynamic dimensions.

    `offset` is the element offset of the view into the tensor, a `PolyExprAttr`
    in symbols `s<N>`, each denoting the value of graph argument #N (an
    `index` argument), e.g. `34` or `16*s1 + s2`. Static slices add constants
    to it; dynamic slicing adds its starts scaled by the sliced dimension's
    stride, and the grid formation evaluates the polynomial when lowering the
    source load. Only graph arguments are tracked so that the attribute stays
    self-contained. It is printed as an integer literal when constant.

    Example: tensor_source<1, 0, "(?,?):(?,1)", [0, 1, 2]>
    - References block argument #1 (graph input index)
    - The element offset is 0 (slice op may update this)
    - Layout has rank 2 with shape=(?, ?), strides=(?, 1)
    - Three dynamic values: shape[0], shape[1], stride[0]
    - dynamicValueMapping=[0,1,2] means the sequential runtime values following the
      tensor pointer define the dynamic sizes (transpose op may update this)
  }];
  let parameters = (ins "int32_t":$tensor_id,
                        "PolyExprAttr":$offset,
                        StringRefParameter<"">:$layout,
                        OptionalArrayRefParameter<"int32_t">:$dynamicValueMapping);
  // Printed as `<id, offset, "layout"[, [mapping]]>`, where `offset` is an
  // integer literal if constant and a `poly` attribute otherwise.
  let assemblyFormat = "`<` $tensor_id `,` custom<Offset>($offset) `,` $layout "
                       "(`,` `[` $dynamicValueMapping^ `]`)? `>`";
  let genVerifyDecl = 1;
  let builders = [
    // Builds a source with a constant offset.
    AttrBuilder<(ins
        "int32_t":$tensor_id, "int64_t":$offset, "::llvm::StringRef":$layout,
        "::llvm::ArrayRef<int32_t>":$dynamicValueMapping), [{
      return $_get($_ctxt, tensor_id,
                   PolyExprAttr::getConstant($_ctxt, offset), layout,
                   dynamicValueMapping);
    }]>
  ];

  let extraClassDeclaration = [{
    /// Get the CuTe layout from the layout string.
    tcutegen::Layout getCuteLayout() const;

    /// Returns the offset polynomial in `context`.
    PolyExpr getOffsetExpr(PolyExprContext &context) const;

    /// Returns the offset if it is a constant, nullopt if it depends on
    /// runtime values.
    std::optional<int64_t> getStaticOffset() const;

    /// Slices a source whose dimensions are all flat (single-mode CuTe
    /// layouts) when some starts are runtime values. `starts[i]` is a constant
    /// start or `ShapedType::kDynamic`; each dynamic start is the value of the
    /// graph argument in the matching entry of `dynamicArguments`. A dynamic
    /// start's dimension must be flat and static, and `limits[i]` is then its
    /// slice extent counted from a start of zero. Constant starts apply to the
    /// offset as in `slice`, dynamic starts are added to the offset
    /// scaled by the dimension's stride. Returns null if unsupported.
    TensorSourceAttr dynamicSlice(::llvm::ArrayRef<int64_t> starts,
                                  ::llvm::ArrayRef<int32_t> dynamicArguments,
                                  ::llvm::ArrayRef<int64_t> limits,
                                  ::llvm::ArrayRef<int64_t> strides) const;
  }];
}

def ScanSliceInputAttr : TensorIRAttr<"ScanSliceInput", "scan_slice_input"> {
  let summary = "Describes one streaming input of a scan_slice";
  let description = [{
    Describes one scan_slice side input after its scanned axis has been removed.
    `source` retains the native slice shape and physical strides. The scan
    dimension, extent, and physical stride remain separate because that axis is
    traversed sequentially and is not part of the parallel iteration space.
  }];
  let parameters = (ins "TensorSourceAttr":$source,
                        "int64_t":$scanDimension,
                        "int64_t":$scanExtent,
                        "int64_t":$scanStride);
  let assemblyFormat = "`<` `source` `=` qualified($source) `,` "
                       "`dim` `=` $scanDimension `,` "
                       "`extent` `=` $scanExtent `,` "
                       "`stride` `=` $scanStride `>`";
  let genVerifyDecl = 1;
}

def ScanSliceSourceAttr : TensorIRAttr<"ScanSliceSource", "scan_slice_source",
    [DeclareAttrInterfaceMethods<LayoutSourceAttrInterface>]> {
  let summary = "Represents the carry-centric layout of a scan_slice";
  let description = [{
    Represents a scan_slice as an iteration-space boundary. `carry` is the only
    source that participates in the surrounding graph's layout propagation.
    Each entry in `inputs` retains a streaming side input in its native slice
    coordinates. `output_dimensions` identifies the sequential axis inserted
    into each non-carry scan_slice result.

    Side-input slices retain their original dimension profiles during
    normalization. Their non-unit dimensions map in order to a prefix of the
    non-unit carry dimensions; unit dimensions do not consume a carry axis.

    Normalization preserves the carry's logical dimension profile, including
    unit dimensions, because region operations currently lower in those
    coordinates. Shape-changing reshape/broadcast, non-identity transpose,
    and nontrivial slice transformations are unsupported.
  }];
  let parameters = (ins
      "LayoutSourceAttrInterface":$carry,
      "DenseI64ArrayAttr":$outputDimensions,
      "ArrayAttr":$inputs);
  let assemblyFormat = "`<` `carry` `=` qualified($carry) `,` "
                       "`output_dims` `=` $outputDimensions `,` "
                       "`inputs` `=` $inputs `>`";
  let genVerifyDecl = 1;
}

def CompositeSourceAttr : TensorIRAttr<"CompositeSource", "composite_source",
    [DeclareAttrInterfaceMethods<LayoutSourceAttrInterface>]> {
  let summary = "Represents a collection of layouts for a tensor.";
  let description = [{
    Represents a collection of layouts for a tensor.

    `sources` is a list of underlying source attributes, each of which are
    needed for the operation that this layout annotation is applied to.
  }];
  let parameters = (ins ArrayRefParameter<"LayoutSourceAttrInterface">:$sources);
  let assemblyFormat = "`<` $sources `>`";
  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    /// Get the number of sources.
    size_t size() const { return getSources().size(); }

    /// Get a specific source attribute.
    LayoutSourceAttrInterface getSource(size_t index) const { return getSources()[index]; }
  }];
}

def ConcatSourceAttr : TensorIRAttr<"ConcatSource", "concat_source",
    [DeclareAttrInterfaceMethods<LayoutSourceAttrInterface>]> {
  let summary = "Represents a concatenation of multiple layouts in a single dimension.";
  let description = [{
    Represents a concatenation of multiple layouts in a single dimension.

    `dimension` is the index of the concatenated dimension in the layout sources.
    Note that the layout rank might be different from the tensor rank, so this
    index is not the same as the op dimension.

    `sources` is a list of underlying source attributes concatenated in a single
    dimension with index `dimension`. The shapes of the sources should be equal,
    except for the concatenation dimension.

    `argumentIndex` is a list of argument indices corresponding to the sources
    (has the same rank, when present). This is only set in case some of the
    operands are removed by the slice operation.
  }];
  let parameters = (ins "int64_t":$dimension,
                        ArrayRefParameter<"LayoutSourceAttrInterface">:$sources,
                        OptionalArrayRefParameter<"int32_t">:$argumentIndex);
  let assemblyFormat = "`<` `dim` `=` $dimension `,` $sources (`,` `[` $argumentIndex^ `]`)? `>`";
  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    /// Get the number of sources.
    size_t size() const { return getSources().size(); }

    /// Get a specific source attribute.
    LayoutSourceAttrInterface getSource(size_t index) const { return getSources()[index]; }
  }];
}

def ReductionSourceAttr : TensorIRAttr<"ReductionSource", "reduction_source",
    [DeclareAttrInterfaceMethods<LayoutSourceAttrInterface>]> {
  let summary = "Represents a reduction view on the underlying source.";
  let description = [{
    Represents a reduction view on the underlying source.

    `source` is the underlying source attribute and `view` is a CuTe layout that
    maps the dimensions of the input to the output. The last dimension of the
    view is the reduction dimension.
  }];
  let parameters = (ins StringRefParameter<"">:$view, "LayoutSourceAttrInterface":$source);
  let assemblyFormat = "`<` $view `,` $source `>`";
  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    /// Get the CuTe layout from the view layout string.
    tcutegen::Layout getCuteLayout() const;

    /// Get the reduction size.
    int64_t getReductionSize() const;

    /// Get the reduction shape.
    SmallVector<int64_t> getReductionShape() const;
  }];
}

def MatmulSourceAttr : TensorIRAttr<"MatmulSource", "matmul_source",
    [DeclareAttrInterfaceMethods<LayoutSourceAttrInterface>]> {
  let summary = "Represents a matmul layout.";
  let description = [{
    Represents a matmul layout.

    `lhs` and `rhs` are the underlying source layouts, and `view` defines a
    logical view for [B, M, N, K] shape, where batch dimensions are optional.
    The shape of the layout matches the operation output shape, and the strides
    define the logical dimension type:
    - [M * N * K, inf) range: batch dimensions;
    - [N * K, M * N * K) range: LHS noncontracting dimension;
    - [K, N * K) range: RHS noncontracting dimension;
    - [1, K) range: contracting dimension.
  }];
  let parameters = (ins StringRefParameter<"">:$view,
                        "int64_t":$b, "int64_t":$m, "int64_t":$n, "int64_t":$k,
                        "LayoutSourceAttrInterface":$lhs,
                        "LayoutSourceAttrInterface":$rhs);
  let assemblyFormat = "`<` $view `,` $b `,` $m `,` $n `,` $k `,` $lhs `,` $rhs `>`";
  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    /// Get the CuTe layout from the view layout string.
    tcutegen::Layout getCuteLayout() const;

    /// Get the contracting shape.
    SmallVector<int64_t> getContractingShape() const;

    /// Get LHS dimension mapping.
    llvm::FailureOr<SmallVector<size_t>> getLhsDimensionMap() const;

    /// Get RHS dimension mapping.
    llvm::FailureOr<SmallVector<size_t>> getRhsDimensionMap() const;
  }];
}

def IterSpaceDimDomainsAttr : TensorIRAttr<"IterSpaceDimDomains", "iter_space_dim_domains"> {
  let summary = "Array of dimension domain states for the iteration space";
  let description = [{
    Represents the domain state of each dimension in the iteration space.
    Used to track whether each dimension's domain has been defined.
  }];

  let parameters = (ins ArrayRefParameter<"::mlir::nv_tensor_ir::DimState">:$value);
  let hasCustomAssemblyFormat = 1;
}

def TensorIR_FloatAttr : Attr<CPred<"::llvm::isa<::mlir::FloatAttr>($_self)">, "TensorIR floating-point attribute"> {
  let storageType = [{ ::mlir::FloatAttr }];
  let returnType = [{ ::llvm::APFloat }];
  let convertFromStorage = "$_self.getValue()";
  let constBuilderCall = "::mlir::FloatAttr::get($_builder.getF32Type(), $0)";
}

#endif // TENSORIR_DIALECT_TENSORATTRS_TD
