// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// This file defines the operation interfaces for the Tensor IR dialect.

#ifndef TENSOR_IR_DIALECT_TENSOR_INTERFACES_TD
#define TENSOR_IR_DIALECT_TENSOR_INTERFACES_TD

include "mlir/IR/OpBase.td"

def IterationDomainOpInterface : OpInterface<"IterationDomainOpInterface"> {
  let cppNamespace = "::mlir::nv_tensor_ir";
  let description = [{
    Describe the implicit loops of a value-semantic operation, independently of
    memory layout. Each loop is parallel or reduction. Each data operand and
    each result has an indexing map from the loops to its dimensions. The data
    operands are the operands whose elements the results read, by default the
    operands outside the `dynamic_sizes` segment of a `DynamicDimsOpInterface`
    operation; a scalar data operand has a map without results. A map result is
    a loop dimension, used at most once per map, or the constant `0` at a static
    unit dimension. Every result indexes each parallel loop and no reduction
    loop; a retained reduced dimension maps to `0`. Every reduction loop indexes
    some data operand.

    A result may also read the index of a loop, as `iota` does, and accumulate
    onto a data operand, as `matmul` does: each result element combines the
    element of its accumulator at the same coordinates with the reduction.

    The data-operand dimensions followed by the result dimensions form the shape
    list, and every dimension that indexes a loop has that loop's extent. The
    extent is static if any such dimension is static. Otherwise it is the first
    data-operand dimension that indexes the loop, or else the `dynamic_sizes`
    operand of a result dimension that indexes it.

    For example, `matmul` over `(m, n, k)` has iterator types
    `["parallel", "parallel", "reduction"]`, operand indexing maps
    `(m, n, k) -> (m, k)` and `(m, n, k) -> (k, n)`, and result indexing map
    `(m, n, k) -> (m, n)`. `broadcast` from `tensor<?x1xf32>` to
    `tensor<?x?xf32>` has parallel loops `(d0, d1)`, input map
    `(d0, d1) -> (d0, 0)`, and result map `(d0, d1) -> (d0, d1)`; `d0` takes its
    extent from the input and `d1` from the second `dynamic_sizes` operand.
  }];

  // Keep interface methods vertically aligned with the established style in
  // this file. clang-format otherwise collapses the method list.
  // clang-format off
  let methods = [
    InterfaceMethod<
      /*desc=*/"Return the iterator type of each loop.",
      /*retTy=*/"::llvm::SmallVector<::mlir::utils::IteratorType>",
      /*methodName=*/"getLoopIteratorTypes"
    >,
    InterfaceMethod<
      /*desc=*/"Return the indexing map of each data operand, in operand order.",
      /*retTy=*/"::llvm::SmallVector<::mlir::AffineMap>",
      /*methodName=*/"getOperandIndexingMaps"
    >,
    InterfaceMethod<
      /*desc=*/"Return the indexing map of each result, in result order.",
      /*retTy=*/"::llvm::SmallVector<::mlir::AffineMap>",
      /*methodName=*/"getResultIndexingMaps"
    >,
    InterfaceMethod<
      /*desc=*/"Return the data operands, in operand order.",
      /*retTy=*/"::llvm::SmallVector<::mlir::OpOperand *>",
      /*methodName=*/"getDataOperands",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return ::mlir::nv_tensor_ir::detail::getDataOperands(
            $_op.getOperation());
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Return the loops whose indices the results read, ascending.
      }],
      /*retTy=*/"::llvm::SmallVector<unsigned>",
      /*methodName=*/"getIndexedLoops",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/"return {};"
    >,
    InterfaceMethod<
      /*desc=*/[{
        Return the data operand that each result accumulates onto, in result
        order, or none. An accumulator has the indexing map of its result.
      }],
      /*retTy=*/"::llvm::SmallVector<::mlir::OpOperand *>",
      /*methodName=*/"getAccumulators",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/"return {};"
    >,
    InterfaceMethod<
      /*desc=*/[{
        Build the operation over `segments`, iteration domains that share the
        parallel loops of the results and divide its reduction loops into
        consecutive ranges: the results reduce over every segment, in order.
        An operation without reduction loops takes one segment. Each segment
        gives the new data operands that are no accumulators, their indexing
        maps, the result indexing map, the iterator types and extents of its
        loops, and the index of each indexed loop. The results have the shape
        that the result map and the loop extents give, with a unit dimension
        at each constant of the map. `getAccumulator` returns the
        accumulators of the results. Fails with a diagnostic when the
        operation cannot be built over the segments.

        By default, the operation is cloned over the operands of its single
        segment, whose maps are the identity.
      }],
      /*retTy=*/"::mlir::FailureOr<::llvm::SmallVector<::mlir::Value>>",
      /*methodName=*/"buildSegments",
      /*args=*/(ins "::mlir::OpBuilder &":$builder,
                   "::llvm::ArrayRef<::mlir::nv_tensor_ir::DomainSegment>":$segments,
                   "::mlir::nv_tensor_ir::AccumulatorFn":$getAccumulator),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return ::mlir::nv_tensor_ir::detail::clonePointwise(
            $_op.getOperation(), builder, segments);
      }]
    >,
  ];
  // clang-format on
  let extraSharedClassDeclaration = [{
    /// Return the number of loops.
    unsigned getNumLoops() { return $_op.getLoopIteratorTypes().size(); }

    /// Return the data operands followed by the results, the values that the
    /// indexing maps describe.
    ::llvm::SmallVector<::mlir::Value> getIndexedValues() {
      ::llvm::SmallVector<::mlir::Value> values;
      for (::mlir::OpOperand *operand : $_op.getDataOperands())
        values.push_back(operand->get());
      ::llvm::append_range(values, $_op->getResults());
      return values;
    }

    /// Return the data-operand indexing maps followed by the result indexing
    /// maps.
    ::llvm::SmallVector<::mlir::AffineMap> getIterationDomainMaps() {
      auto maps = $_op.getOperandIndexingMaps();
      ::llvm::append_range(maps, $_op.getResultIndexingMaps());
      return maps;
    }

    /// Return the domain dimensions with reduction iterators, in loop order.
    ::llvm::SmallVector<int64_t> getReductionDims() {
      ::llvm::SmallVector<int64_t> dimensions;
      for (auto [dimension, iterator] :
           ::llvm::enumerate($_op.getLoopIteratorTypes())) {
        if (iterator == ::mlir::utils::IteratorType::reduction)
          dimensions.push_back(dimension);
      }
      return dimensions;
    }

    /// Return whether any loop has a reduction iterator.
    bool hasReductionLoops() {
      return ::llvm::is_contained($_op.getLoopIteratorTypes(),
                                 ::mlir::utils::IteratorType::reduction);
    }

    /// Return the static extent of each loop, or `ShapedType::kDynamic`.
    ::llvm::SmallVector<int64_t> getStaticLoopRanges() {
      return ::mlir::nv_tensor_ir::detail::getStaticLoopRanges($_op.getOperation());
    }

    /// Return the extent of each dimension of result `resultNumber`, creating
    /// `tensor.dim` operations on `operands` as needed. `operands` replaces the
    /// operation's operands, one for one; conversion patterns pass their
    /// adaptor operands.
    ::llvm::SmallVector<::mlir::OpFoldResult>
    getMixedResultSizes(::mlir::OpBuilder &b, ::mlir::ValueRange operands,
                        unsigned resultNumber) {
      return ::mlir::nv_tensor_ir::detail::getMixedResultSizes(
          b, $_op.getOperation(), operands, resultNumber);
    }
  }];
  let verify = [{
    return ::mlir::nv_tensor_ir::detail::verifyIterationDomainOpInterface($_op);
  }];
  let verifyWithRegions = 1;
}

def TileableOpInterface : OpInterface<"TileableOpInterface"> {
  let cppNamespace = "::mlir::nv_tensor_ir";
  let description = [{
    Describe how a tile of an operation inside a normalized computation is
    computed from tiles of its tensor operands. A tile is a statically shaped
    box of a tensor addressed by tile coordinates: the tile of shape `S` at
    coordinates `C` covers the elements from `C * S` to `(C + 1) * S - 1`
    along each dimension, clipped to the tensor.

    The tile domain of the operation is the dimensions of its results followed
    by its reduction loops. `getTileOperandMaps` maps the tile domain to the
    dimensions of each tensor operand. Each map result is a domain dimension or
    the constant `0` for a unit operand dimension; the operand tile takes the
    coordinate and extent of the domain dimension it maps, and coordinate 0
    and extent 1 elsewhere.

    `generateTile` builds the operation over operand tiles. Grid formation
    iterates the reduction loops of reductions and contractions itself; their
    `generateTile` fails.

    By default, the maps are the indexing maps of the tensor operands of an
    `IterationDomainOpInterface` operation with the loops of its first result
    renumbered first, and the tile is a clone of the operation over the operand
    tiles.
  }];

  // clang-format off
  let methods = [
    InterfaceMethod<
      /*desc=*/[{
        Return the map from the tile domain to the dimensions of each tensor
        operand, in operand order. Fails if the operation's tiles do not read
        tiles of its operands.
      }],
      /*retTy=*/"::mlir::FailureOr<::llvm::SmallVector<::mlir::AffineMap>>",
      /*methodName=*/"getTileOperandMaps",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return ::mlir::nv_tensor_ir::detail::getDefaultTileOperandMaps(
            $_op.getOperation());
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Build the tile of shape `shape` at tile coordinates `coordinates` of
        every result. `operands` holds, per operand, its tile if it is a tensor,
        its value if it is a scalar, and null if it is a dynamic extent of a
        result.
      }],
      /*retTy=*/"::mlir::FailureOr<::llvm::SmallVector<::mlir::Value>>",
      /*methodName=*/"generateTile",
      /*args=*/(ins "::mlir::OpBuilder &":$builder,
                   "::llvm::ArrayRef<::mlir::Value>":$operands,
                   "::llvm::ArrayRef<int64_t>":$shape,
                   "::mlir::ValueRange":$coordinates),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return ::mlir::nv_tensor_ir::detail::cloneOverTiles(
            $_op.getOperation(), builder, operands, shape);
      }]
    >,
  ];
  // clang-format on
}

def SegmentedOpInterface : OpInterface<"SegmentedOpInterface"> {
  let cppNamespace = "::mlir::nv_tensor_ir";
  let description = [{
    Describe an operation whose single result places its segment operands on
    consecutive ranges of one dimension, in operand order: segment `i` starts
    at the sum of the extents of the segment operands before it, and it is as
    long as operand `i` along the dimension. Every other extent of the result
    is the extent of each segment operand.
  }];

  // clang-format off
  let methods = [
    InterfaceMethod<
      /*desc=*/"Return the segmented dimension of the result.",
      /*retTy=*/"int64_t",
      /*methodName=*/"getSegmentedDimension",
      /*args=*/(ins)
    >,
    InterfaceMethod<
      /*desc=*/"Return the segment operands, in segment order.",
      /*retTy=*/"::mlir::ValueRange",
      /*methodName=*/"getSegmentOperands",
      /*args=*/(ins)
    >,
  ];
  // clang-format on
}

def TensorViewOpInterface : OpInterface<"TensorViewOpInterface"> {
  let cppNamespace = "::mlir::nv_tensor_ir";
  let description = [{
    Describe an operation whose single result views the elements of one source
    tensor without computing: it takes the window of the source that
    `getViewWindow` returns, the whole source by default, and lays the elements
    of the window out in the shape of the result in row-major order. A reshape
    views the whole source, and a slice a strided window of it.
  }];

  // clang-format off
  let methods = [
    InterfaceMethod<
      /*desc=*/"Return the source tensor.",
      /*retTy=*/"::mlir::Value",
      /*methodName=*/"getViewSource",
      /*args=*/(ins)
    >,
    InterfaceMethod<
      /*desc=*/[{
        Return the offset, size and stride of the window along each dimension
        of the source, or std::nullopt for the whole source.
      }],
      /*retTy=*/"::std::optional<::llvm::SmallVector<::mlir::Range>>",
      /*methodName=*/"getViewWindow",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/"return std::nullopt;"
    >,
  ];
  // clang-format on
}

def DynamicDimsOpInterface : OpInterface<"DynamicDimsOpInterface"> {
  let cppNamespace = "::mlir::nv_tensor_ir";
  let description = [{
    Interface for operations that carry the runtime extents of their dynamic
    result dimensions in a variadic operand segment named `dynamic_sizes`.

    The segment follows the other operands and contains one `index` value for
    each dynamic result dimension, in result order and then dimension order.
    Static result dimensions have no corresponding operand.
  }];
  let verify = [{
    return ::mlir::nv_tensor_ir::detail::verifyDynamicDimsOpInterface(
        $_op, /*allowOmitted=*/true);
  }];

  // Keep interface methods vertically aligned with the established style in
  // this file. clang-format otherwise collapses the newly added method list.
  // clang-format off
  let methods = [
    InterfaceMethod<
      /*desc=*/[{
        Return true if `operand` belongs to the dynamic-dimension operand
        segment. Operand identity is determined by position, so the same SSA
        value may also appear in another operand segment.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"isDynamicDimOperand",
      /*args=*/(ins "::mlir::OpOperand &":$operand),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        if (operand.getOwner() != $_op.getOperation())
          return false;
        auto dynamicDims = getDynamicDims();
        if (dynamicDims.empty())
          return false;
        unsigned operandNumber = operand.getOperandNumber();
        unsigned begin = dynamicDims.getBeginOperandIndex();
        return operandNumber >= begin &&
               operandNumber < begin + dynamicDims.size();
      }]
    >,
    InterfaceMethod<
      /*desc=*/"Return the dynamic-dimension operand segment.",
      /*retTy=*/"::mlir::Operation::operand_range",
      /*methodName=*/"getDynamicDims",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return $_op.getDynamicSizes();
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Return the position in the dynamic-dimension segment of dynamic
        dimension `dimension` of result `resultNumber`.
      }],
      /*retTy=*/"unsigned",
      /*methodName=*/"getDynamicDimIndex",
      /*args=*/(ins "unsigned":$resultNumber, "unsigned":$dimension),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        assert(resultNumber < $_op->getNumResults() &&
               "result number out of range");
        auto resultType = ::mlir::cast<::mlir::ShapedType>(
            $_op->getResult(resultNumber).getType());
        assert(dimension < static_cast<unsigned>(resultType.getRank()) &&
               resultType.isDynamicDim(dimension) &&
               "expected a dynamic result dimension");
        unsigned dynamicDimIndex = 0;
        for (unsigned i = 0; i < resultNumber; ++i)
          dynamicDimIndex += ::mlir::cast<::mlir::ShapedType>(
              $_op->getResult(i).getType()).getNumDynamicDims();
        for (unsigned i = 0; i < dimension; ++i)
          dynamicDimIndex += resultType.isDynamicDim(i);
        return dynamicDimIndex;
      }]
    >,
    InterfaceMethod<
      /*desc=*/[{
        Return dimension `dimension` of result `resultNumber` as a static
        integer attribute or as its dynamic-dimension operand. Dynamic dimensions
        require a populated segment.
      }],
      /*retTy=*/"::mlir::OpFoldResult",
      /*methodName=*/"getDimensionSize",
      /*args=*/(ins "unsigned":$resultNumber, "unsigned":$dimension),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        assert(resultNumber < $_op->getNumResults() &&
               "result number out of range");
        auto resultType = ::mlir::cast<::mlir::ShapedType>(
            $_op->getResult(resultNumber).getType());
        assert(dimension < static_cast<unsigned>(resultType.getRank()) &&
               "dimension out of range");
        if (!resultType.isDynamicDim(dimension))
          return ::mlir::IntegerAttr::get(
              ::mlir::IndexType::get($_op->getContext()),
              resultType.getDimSize(dimension));
        assert(!getDynamicDims().empty() &&
               "dynamic dimensions require a populated dynamic_dims segment");
        return getDynamicDims()[getDynamicDimIndex(resultNumber, dimension)];
      }]
    >,
  ];
  // clang-format on
}

def AnchorOpInterface : OpInterface<"AnchorOpInterface"> {
  let cppNamespace = "::mlir::nv_tensor_ir";
  let description = [{
    Interface for anchor operations (e.g., MatmulOp, ScaledMatmulOp, ConvFpropOp,
    ConvDgradOp, ConvWgradOp) that defines standard accessors for the primary
    operands A and B. This interface is used to identify the anchor operations
    in the graph.

    Semantic mapping:
      - Matmul ops: A → A, B → B (direct mapping)
      - Conv fprop ops: X → A, W → B, Y → C
      - Conv dgrad ops: Dy → A, W → B, Dx → C
      - Conv wgrad ops: Dy → A, X → B, Dw → C
  }];
  let methods = [
    InterfaceMethod<
      /*desc=*/[{
        Get A operand of the operation.
      }],
      /*retTy=*/"::mlir::TypedValue<::mlir::RankedTensorType>",
      /*methodName=*/"getA",
      /*args=*/(ins)
    >,

    InterfaceMethod<
      /*desc=*/[{
        Get B operand of the operation.
      }],
      /*retTy=*/"::mlir::TypedValue<::mlir::RankedTensorType>",
      /*methodName=*/"getB",
      /*args=*/(ins)
    >,

    InterfaceMethod<
      /*desc=*/[{
        Get C output of the operation.
      }],
      /*retTy=*/"::mlir::TypedValue<::mlir::RankedTensorType>",
      /*methodName=*/"getC",
      /*args=*/(ins)
    >,
  ];
}

#endif // TENSOR_IR_DIALECT_TENSOR_INTERFACES_TD
