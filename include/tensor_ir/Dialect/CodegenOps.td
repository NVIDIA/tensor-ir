// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSORIR_DIALECT_CODEGENOPS_TD
#define TENSORIR_DIALECT_CODEGENOPS_TD

/// This file is included from TensorOps.td after the TensorIR operation base,
/// types, and attributes are defined.
include "mlir/IR/CommonTypeConstraints.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Normalized computation
//===----------------------------------------------------------------------===//

def TensorIR_ComputeInputType
    : AnyTypeOf<[TensorIR_TensorType, AnyFloat, AnyInteger, Index],
                "TensorIR tensor or scalar">;

def TensorIR_TileShapeAttr
    : ConfinedAttr<DenseI32ArrayAttr,
                   [DenseArrayStrictlyPositive<DenseI32ArrayAttr>]>;

def TensorIR_ComputeOp : TensorIR_Op<"compute", [
    SingleBlockImplicitTerminator<"YieldOp">, IsolatedFromAbove,
    RecursiveMemoryEffects, RecursivelySpeculatable, OpAsmOpInterface,
    DeclareOpInterfaceMethods<RegionBranchOpInterface, [
      "getEntrySuccessorOperands", "getSuccessorInputs",
      "getRegionInvocationBounds"]>]> {
  let summary = "Computation over one normalized iteration space";
  let description = [{
    Encloses one computation produced by `tir-normalize`. Results that do not
    come from `scan_slice` span the shared iteration space that grid formation
    partitions into tiles, except that a result may project a dimension to
    extent one; the computation's values are uniform along projected
    dimensions. `scan_slice` side results keep their streaming shapes.

    The body has one argument per input, in operand order, and ends with
    `yield`, whose operands become the results. All values used by the body
    must be passed as inputs or defined inside it. In a bufferized program,
    tensor inputs are `bufferization.to_tensor` loads of buffer views, and each
    result is materialized into a buffer view. Scalar inputs carry program
    scalars and runtime extents.

    `tile_candidates` lists the tile shapes proposed by `tile-analyzer`, best
    first. `tile_size` is the tile shape chosen by `tile-selection`; grid
    formation partitions the iteration space with it and replaces the
    operation with the tiled grid. A tile shape has one positive extent per
    iteration-space dimension. The computation fixes the extent along a
    dimension that a result projects: one tile covers it, so that exactly one
    tile stores each result element.

    ```mlir
    %a_t = memref.reinterpret_cast %a to offset: [0], sizes: [16, 4],
        strides: [1, 16] : memref<4x16xf32> to memref<16x4xf32, strided<[1, 16]>>
    %a_v = bufferization.to_tensor %a_t
        : memref<16x4xf32, strided<[1, 16]>> to tensor<16x4xf32>
    %sum = compute(%a_v) <tile_size = [16, 4]>
        : (tensor<16x4xf32>) -> tensor<16x4xf32> {
    ^bb0(%x: tensor<16x4xf32>):
      %0 = add %x, %x : tensor<16x4xf32>
      yield %0 : tensor<16x4xf32>
    }
    ```
  }];
  let arguments = (ins
    Variadic<TensorIR_ComputeInputType>:$inputs,
    OptionalAttr<TensorIR_TileShapeAttr>:$tile_size,
    OptionalAttr<TypedArrayAttrBase<TensorIR_TileShapeAttr,
                                    "array of positive tile shapes">>:$tile_candidates
  );
  let results = (outs Variadic<TensorIR_TensorType>:$results);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "`(` $inputs `)` prop-dict attr-dict `:` "
                       "functional-type($inputs, $results) $body";
  let hasRegionVerifier = 1;
  let extraClassDeclaration = [{
    static StringRef getDefaultDialect() {
      return TensorIRDialect::getDialectNamespace();
    }

    /// Iteration-space extents. Non-streaming results share them, except that
    /// a result may project a dimension to a unit extent.
    SmallVector<int64_t> getIterationShape();

    /// The tile extent that the computation fixes along each iteration-space
    /// dimension, or zero where it is free. Fails if a result projects a
    /// dynamic dimension.
    FailureOr<SmallVector<int64_t>> getFixedTileSizes();

    /// Verifies that `tileShape` tiles the iteration space: one positive extent
    /// per dimension, equal to the fixed extents.
    LogicalResult verifyTileShape(ArrayRef<int64_t> tileShape);
  }];
}

//===----------------------------------------------------------------------===//
// Device launch
//===----------------------------------------------------------------------===//

def TensorIR_LaunchOp : TensorIR_Op<"launch", [
    AttrSizedOperandSegments,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>,
    MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Launch a graph or compiled device entry";
  let description = [{
    Launches the referenced TensorIR graph or CUDA Tile entry with the supplied
    grid, block, and shared-memory configuration. Graph launches pass backend
    arguments and lower to GPU launches.

    CUDA Tile launches pass logical scalar/memref arguments. Host lowering
    expands these into device parameters and invokes the runtime callback on
    the caller's stream. The callback consumes parameters synchronously and
    enqueues device work. CUDA Tile launches do not accept clusters or an
    explicit stream.
  }];
  let hasVerifier = 1;
  let arguments = (ins SymbolRefAttr:$kernel,
      Index:$gridSizeX, Index:$gridSizeY, Index:$gridSizeZ,
      Index:$blockSizeX, Index:$blockSizeY, Index:$blockSizeZ,
      I32:$dynamicSharedMemorySize,
      Variadic<AnyType>:$kernelOperands,
      Optional<Index>:$clusterSizeX, Optional<Index>:$clusterSizeY,
      Optional<Index>:$clusterSizeZ, Optional<AnyType>:$stream);
  let assemblyFormat = [{
    $kernel (`clusters` `in` `(` $clusterSizeX^ `,` $clusterSizeY `,` $clusterSizeZ `)`)?
    `blocks` `in` `(` $gridSizeX `,` $gridSizeY `,` $gridSizeZ `)`
    `threads` `in` `(` $blockSizeX `,` $blockSizeY `,` $blockSizeZ `)`
    `shared` $dynamicSharedMemorySize
    (`args` `(` $kernelOperands^ `:` type($kernelOperands) `)`)?
    (`stream` $stream^ `:` type($stream))? attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// Tiled-memory operations
//===----------------------------------------------------------------------===//

/// The memref describes the complete logical view, independently of tile shape.
class TensorIR_TiledMemoryOp<string mnemonic, list<Trait> traits = []>
    : TensorIR_Op<mnemonic, traits> {
  let extraClassDeclaration = [{
    SmallVector<OpFoldResult> getMixedIndices();
  }];
  let hasVerifier = 1;
}

def TensorIR_LoadOp : TensorIR_TiledMemoryOp<"load"> {
  let summary = "Load a tensor tile from a strided memref view";
  let description = [{
    Loads a tile from `view`. The view and tile have the same rank and element
    type. `tile_indices` specifies tile coordinates. For tile shape T, tile
    coordinates I, and local element j, the logical
    coordinate is x[d] = I[d] * T[d] + j[d]. The address is the memref's aligned
    base plus its offset plus sum(x[d] * stride[d]), measured in elements.

    Static indices are nonnegative; dynamic entries in `static_indices` consume
    index operands in order. View sizes, offset and coordinates must be
    nonnegative, and strides must be strictly positive. For dynamic strides,
    positivity is a runtime precondition. An element is in bounds when
    x[d] < size[d] in every dimension. Out-of-bounds elements do not read memory
    and use `padding`, or unspecified values when padding is absent. Nonzero
    padding modes require floating-point elements.

    A dimension with view extent 1, tile extent 1 and static tile coordinate 0
    is degenerate. Accesses of rank greater than one have no degenerate
    dimensions; producers drop them from the view and reshape the tile.

    `alignment` guarantees power-of-two byte alignment of the view origin.
    `allow_tma` is a performance hint; false forbids TMA for this access.
  }];
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$view,
                       Variadic<Index>:$indices,
                       DenseI64ArrayAttr:$static_indices,
                       IntValidAlignment<I64Attr>:$alignment,
                       OptionalAttr<TilePaddingAttr>:$padding,
                       DefaultValuedAttr<BoolAttr, "true">:$allow_tma);
  let results = (outs TensorIR_TensorType:$tile);
  let assemblyFormat = [{
    $view `tile_indices` custom<DynamicIndexList>($indices, $static_indices)
    `,` `alignment` $alignment (`,` `padding` $padding^)?
    (`allow_tma` $allow_tma^)? attr-dict
    `:` type($view) `to` type($tile)
  }];
  let builders = [OpBuilder<(ins "Type":$tile, "Value":$view,
      "ArrayRef<OpFoldResult>":$indices, "IntegerAttr":$alignment,
      "TilePaddingAttr":$padding, "bool":$allowTma)>];
}

def TensorIR_GatherLoadOp : TensorIR_Op<"gather_load"> {
  let summary = "Load a tile of elements at computed offsets of a memref";
  let description = [{
    Loads element `i` of the result from `offsets[i]` elements past the origin
    of `source`: its aligned base plus its offset. The strides and sizes of
    `source` are not used; the offsets must address elements of the
    allocation. Where `mask` is false, no memory is read and the element is
    `padding`, or unspecified when padding is absent. Nonzero padding modes
    require floating-point elements.

    `offsets` and `mask` have the shape of the result.

    ```mlir
    %rows = nv_tensor_ir.gather_load %table[%offsets] mask %inBounds padding <zero>
        : memref<?x128xf32>, tensor<4x128xsi64>, tensor<4x128xi1> to tensor<4x128xf32>
    ```
  }];
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$source,
                       TensorIR_IntTensor:$offsets,
                       Optional<TensorIR_BoolTensor>:$mask,
                       OptionalAttr<TilePaddingAttr>:$padding);
  let results = (outs TensorIR_TensorType:$tile);
  let assemblyFormat = [{
    $source `[` $offsets `]` (`mask` $mask^)? (`padding` $padding^)? attr-dict
    `:` type($source) `,` type($offsets) (`,` type($mask)^)? `to` type($tile)
  }];
  let hasVerifier = 1;
}

def TensorIR_ScatterStoreOp : TensorIR_Op<"scatter_store"> {
  let summary = "Store a tile of elements at computed offsets of a memref";
  let description = [{
    Stores element `i` of `tile` at `offsets[i]` elements past the origin of
    `dest`: its aligned base plus its offset. The strides and sizes of `dest`
    are not used; the offsets must address elements of the allocation. Where
    `mask` is false, nothing is stored. Two elements must not have the same
    offset.

    The store is ordered after the `nv_tensor_ir.store` and
    `nv_tensor_ir.scatter_store` operations that precede it in its block,
    which may write the same elements.

    ```mlir
    nv_tensor_ir.scatter_store %rows, %table[%offsets] mask %valid
        : tensor<4x128xf32>, memref<?x128xf32>, tensor<4x128xsi64>, tensor<4x128xi1>
    ```
  }];
  let arguments = (ins TensorIR_TensorType:$tile,
                       Arg<AnyMemRef, "", [MemWrite]>:$dest,
                       TensorIR_IntTensor:$offsets,
                       Optional<TensorIR_BoolTensor>:$mask);
  let assemblyFormat = [{
    $tile `,` $dest `[` $offsets `]` (`mask` $mask^)? attr-dict
    `:` type($tile) `,` type($dest) `,` type($offsets) (`,` type($mask)^)?
  }];
  let hasVerifier = 1;
}

def TensorIR_StoreOp : TensorIR_TiledMemoryOp<"store"> {
  let summary = "Store a tensor tile to a strided memref view";
  let description = [{
    Stores a tile using the same coordinate, address, alignment, bounds, and
    degenerate-dimension rules as `nv_tensor_ir.load`. The view and tile have
    the same rank and element type. Out-of-bounds elements do not write memory.
    No ordering is specified between writes to overlapping addresses.
    `allow_tma false` forbids TMA without changing access semantics.
  }];
  let arguments = (ins TensorIR_TensorType:$tile,
                       Arg<AnyMemRef, "", [MemWrite]>:$view,
                       Variadic<Index>:$indices,
                       DenseI64ArrayAttr:$static_indices,
                       IntValidAlignment<I64Attr>:$alignment,
                       DefaultValuedAttr<BoolAttr, "true">:$allow_tma);
  let assemblyFormat = [{
    $tile `,` $view `tile_indices` custom<DynamicIndexList>($indices, $static_indices)
    `,` `alignment` $alignment (`allow_tma` $allow_tma^)? attr-dict
    `:` type($tile) `,` type($view)
  }];
  let builders = [OpBuilder<(ins "Value":$tile, "Value":$view,
      "ArrayRef<OpFoldResult>":$indices, "IntegerAttr":$alignment,
      "bool":$allowTma)>];
}

#endif // TENSORIR_DIALECT_CODEGENOPS_TD
