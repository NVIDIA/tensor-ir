// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSORIR_DIALECT_TENSOROPS_TD
#define TENSORIR_DIALECT_TENSOROPS_TD

include "tensor_ir/Dialect/TensorOpsBase.td"
include "mlir/Interfaces/ShapedOpInterfaces.td"
include "mlir/Interfaces/ValueBoundsOpInterface.td"

//===----------------------------------------------------------------------===//
// Graph Operations
//===----------------------------------------------------------------------===//

def TensorIR_GraphOp : TensorIR_Op<"graph",
    [SingleBlock, SingleBlockImplicitTerminator<"ResultsOp">,
     FunctionOpInterface, IsolatedFromAbove, OpAsmOpInterface]
     # TensorIR_SymbolTraits> {
  let summary = "Define a flat graph of TensorIR operations";
  let description = [{
    This operation models an unordered list of operations forming a
    graph. The body is a single block in a "graph region", that is the
    ordering of the nodes does not matter.

    An argument type is either a ranked tensor or a bare scalar (integer or
    float) type. A bare scalar argument is a by-value runtime kernel
    argument: its value may differ on every invocation without recompiling
    the graph.

    Note: TensorIR is a flat graph model by design. Except for structured
    operations such as `scan_slice` which may contain isolated regions, there is
    no loop/for construct at this level; iteration is expressed at lower dialect
    levels (CudaTile) during lowering.
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    TypeAttrOf<FunctionType>:$function_type,
    OptionalAttr<ArrayAttr>:$arg_attrs,
    OptionalAttr<ArrayAttr>:$res_attrs,
    OptionalAttr<StrAttr>:$sym_visibility
  );
  let regions = (region SizedRegion<1>:$graphBody);
  let extraClassDeclaration = [{
    /// This will filter the `nv_tensor_ir.` prefix in front of operations inside the
    /// graph body.
    static StringRef getDefaultDialect() {
      return TensorIRDialect::getDialectNamespace();
    }

    /// Get a special name to use when printing block arguments.
    void getAsmBlockArgumentNames(Region &region, OpAsmSetValueNameFn set_name_fn);

    /// Returns the region on the current operation that is callable. This may
    /// return null in the case of an external callable object, e.g. an external
    /// function.
    Region *getCallableRegion() {
      return isExternal() ? nullptr : &this->getRegion();
    }

    /// Returns the argument types of this function.
    ArrayRef<Type> getArgumentTypes() { return getFunctionType().getInputs(); }

    /// Returns the result types of this function.
    ArrayRef<Type> getResultTypes() { return getFunctionType().getResults(); }

    /// Returns the result values (the operands of ResultsOp) of this function.
    OperandRange getResults() { return getBody()->getTerminator()->getOperands(); }
  }];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}

def TensorIR_ResultsOp : TensorIR_Op<"results",
  [Pure, ParentOneOf<["GraphOp"]>, ReturnLike, Terminator]> {
  let summary = "Define the result values for a TensorIR Graph.";
  let description = [{
    The `results` operation captures the tensor results of the graph.
    The operation takes a variable number of operands and produces no results.
  }];
  let arguments = (ins Variadic<TensorIR_GraphResultType>:$results);
  let builders = [OpBuilder<(ins), [{ /* nothing to do */ }]>];
  let assemblyFormat =
      "$results attr-dict-with-keyword ( `:` type($results)^)? ";
}

//===----------------------------------------------------------------------===//
// Restricted recurrent scan_slice
//===----------------------------------------------------------------------===//

def TensorIR_ScanSliceTensor : RankedTensorOf<[AnyFloat, AnyInteger], [
    CPred<"::mlir::nv_tensor_ir::isTensorType($_self)">,
    HasStaticShapePred,
    CPred<"::llvm::all_of(::llvm::cast<::mlir::RankedTensorType>($_self).getShape(), "
          "[](int64_t size) { return size > 0; })">
  ], "TensorIR numeric tensor with static, non-empty dimensions">;

def TensorIR_ScanSliceOp : TensorIR_Op<"scan_slice",
    [RecursiveMemoryEffects, RecursivelySpeculatable, IsolatedFromAbove,
     SingleBlockImplicitTerminator<"YieldOp">, OpAsmOpInterface,
     InferTypeOpAdaptor,
     PredOpTrait<"one carry and at least one scanned input",
                 CPred<"$_op.getNumOperands() >= 2">>,
     PredOpTrait<"at least one result", CPred<"$_op.getNumResults() >= 1">>,
     PredOpTrait<"one scan dimension per scanned input",
       CPred<"::llvm::cast<ScanSliceOp>($_op).getScanDimensions().size() + 1 == $_op.getNumOperands()">>,
     PredOpTrait<"one output dimension per scan_slice output",
       CPred<"::llvm::cast<ScanSliceOp>($_op).getOutputDimensions().size() + 1 == $_op.getNumResults()">>,
     DeclareOpInterfaceMethods<RegionBranchOpInterface,
       ["getEntrySuccessorOperands", "getSuccessorInputs", "getRegionInvocationBounds"]>]> {
  let summary = "Apply a user-defined recurrence over static tensor axes";
  let description = [{
    `scan_slice` carries `inputs[0]` through a sequential loop. The remaining operands
    are sliced along `scan_dimensions` and passed to the body after the carry.
    All scan axes have the same positive extent. With `reverse = true`, slices
    are visited from the last index to the first; otherwise the order is forward.
    The body cannot capture external values and yields the next carry followed
    by zero or more per-step values. Result zero is the final carry, with exactly
    the initial carry's type. Subsequent results stack the corresponding yielded
    values along `output_dimensions`, at their original scan indices even when
    visiting in reverse order. Result types are inferred from the operands and
    body terminator.

    Input and iteration constraints:

    - Exactly one carry tensor is supported. The initial, next, and final carry
      must have identical shapes and element types. The initial carry may be
      computed inside the graph.
    - At least one scanned input is required. Lowering requires scanned inputs
      to be boundary tensors rather than intermediate results.
    - Each input has one scan axis, and all inputs must have the same positive
      scan length. Negative indices are unsupported for both `scan_dimensions`
      and `output_dimensions`.
    - Tensor shapes must be static, with positive dimension sizes. Input strides
      must be static. After removing the scan axis and ignoring unit dimensions,
      each input slice's non-unit dimensions must match a prefix of the carry's
      non-unit dimensions, in order. Slice shapes and physical strides are
      preserved; equal element counts do not imply an implicit reshape.
    - The current lowering supports at most one top-level scan_slice per graph.
      Nested scans are unsupported.

    Body constraints:

    - Grid formation tiles the body backward from its results through the
      `TileableOpInterface` of each operation, so the body supports the
      operations that grid formation tiles elsewhere, with their own
      element-type requirements. The body cannot capture values from outside
      its region.
    - Reduction reduces trailing dimensions of its input, which one tile
      covers; cross-tile reduction is unsupported.
    - Reshape may only insert or remove dimensions of size 1. Non-unit
      dimensions must retain their sizes and order; splitting or merging them
      is unsupported.
    - The carry is loop-carried, so the body may only read the carry at the
      tile of the carry that each grid tile carries. Scanned inputs may be
      read at any tile, such as a row that broadcasts across the carry.

    Result and use constraints:

    - Each per-step side output must have the same rank as the carry. Each
      dimension must be 1 or match the corresponding carry dimension. Non-unit
      dimensions must map to carry axes at the same positions.
    - Lowering requires stacked side outputs (history outputs) to be stored
      directly to contiguous boundary outputs, each with a single use; they
      cannot be further processed or discarded. If no history is needed, the
      body may yield only the next carry.
    - A graph cannot return only stacked side outputs. It must also return a
      non-streaming result whose layout contains the scan_slice, typically the final
      carry or a compatible result derived from it.
    - The final carry may feed compatible elementwise operations. Downstream
      shape-changing reshapes, non-identity transposes, expanding broadcasts,
      and partial slices are unsupported. Perform any required output reshape
      outside the kernel.

    Only the carry is forwarded across region control-flow edges. Sliced body
    arguments and stacked results are produced by scan_slice, not forwarded unchanged.

    Example (forward prefix sum; `reverse` defaults to `false`):
    ```mlir
    %final, %prefixes = nv_tensor_ir.scan_slice (%initial, %values)
        <scan_dimensions = [0], output_dimensions = [0]>
        : (tensor<8xf32>, tensor<5x8xf32>) {
      ^bb0(%carry: tensor<8xf32>, %value: tensor<8xf32>):
        %next = nv_tensor_ir.add %carry, %value : tensor<8xf32>
        nv_tensor_ir.yield %next, %next : tensor<8xf32>, tensor<8xf32>
    }
    // %final: tensor<8xf32>, %prefixes: tensor<5x8xf32>
    ```
  }];
  let arguments = (ins
    Variadic<TensorIR_ScanSliceTensor>:$inputs,
    ConfinedAttr<DenseI64ArrayAttr, [DenseArrayNonNegative<DenseI64ArrayAttr>]>:$scan_dimensions,
    ConfinedAttr<DenseI64ArrayAttr, [DenseArrayNonNegative<DenseI64ArrayAttr>]>:$output_dimensions,
    DefaultValuedAttr<BoolAttr, "false">:$reverse
  );
  let regions = (region SizedRegion<1>:$body);
  let results = (outs Variadic<TensorIR_ScanSliceTensor>:$results);
  let assemblyFormat = [{
    `(` $inputs `)` prop-dict attr-dict
    `:` `(` type($inputs) `)` $body
  }];
  let builders = [OpBuilder<(ins "ValueRange":$inputs,
    "ArrayRef<int64_t>":$scanDimensions, "ArrayRef<int64_t>":$outputDimensions,
    "function_ref<void(OpBuilder &, Location, Block::BlockArgListType)>":$bodyBuilder,
    CArg<"bool", "false">:$reverse)>];
  let extraClassDeclaration = [{
    static StringRef getDefaultDialect() {
      return TensorIRDialect::getDialectNamespace();
    }
    /// The corresponding body argument: operand zero is the carry; other
    /// operands correspond to slices, not identity-forwarded values.
    BlockArgument getBlockArgumentForOperand(OpOperand &operand);
    /// Only the final carry has a tied body argument / initial operand.
    BlockArgument getBlockArgumentForResult(OpResult result);
    OpResult getResultForOperand(OpOperand &operand);
    YieldOp getBodyTerminator();
    int64_t getScanExtent();
  }];
  let hasVerifier = 1;
}

// Binary Operations
def TensorIR_AddOp : TensorIR_PointWiseOpBinary<"add", [Commutative]>;
def TensorIR_SubOp : TensorIR_PointWiseOpBinary<"sub">;
def TensorIR_MulOp : TensorIR_PointWiseOpBinary<"mul", [Commutative]>;
def TensorIR_DivOp : TensorIR_PointWiseOpBinary<"div">;
def TensorIR_ModOp : TensorIR_PointWiseOpBinary<"mod"> {
  let summary = "Perform floored modulo operation pointwise on two tensors";
  let description = [{
    Floored modulo: a nonzero result has the sign of the divisor `rhs`. Defined
    as

    ```
    mod(lhs, rhs) = lhs - n * rhs,   n = floor(lhs / rhs)
    ```

    with `lhs / rhs` taken over the real numbers. `nv_tensor_ir.rem` uses
    `n = trunc(lhs / rhs)` instead, and `floor` and `trunc` differ only when
    `lhs / rhs` is negative and not an integer, that is when `lhs` and `rhs`
    have different signs and `rem(lhs, rhs) != 0`. There `floor` is one smaller,
    so the result is `rem` plus `rhs`:

    ```
    mod(lhs, rhs) = rem(lhs, rhs) + rhs   if rem(lhs, rhs) != 0 and
                                             (lhs < 0) != (rhs < 0)
                  = rem(lhs, rhs)         otherwise
    ```

    - Floating point: `rem` is `fmod`. The final add is the only rounding step,
      so the result can equal `rhs`. A zero result keeps the sign of `lhs`.
      Special cases:
      - Either operand is NaN: NaN.
      - `lhs` is infinite or `rhs` is zero: NaN.
      - `lhs` is `+0` or `-0` and `rhs` is nonzero: returns `lhs`.
      - `lhs` is finite and `rhs` is infinite: returns `lhs` if `lhs` is zero
        or has the sign of `rhs`, and `rhs` otherwise.
    - Signed integer: `rem` is the remainder of the truncating integer
      division. `rhs == 0`, or `lhs` equal to the minimum value of the type
      with `rhs == -1`, is undefined behavior.
    - Unsigned integer and i1: equal to `rem`. `rhs == 0` is undefined
      behavior. The reference interpreter does not support i1.
  }];
}
def TensorIR_RemOp : TensorIR_PointWiseOpBinary<"rem"> {
  let summary =
      "Perform truncated remainder operation pointwise on two tensors";
  let description = [{
    Truncated remainder: a nonzero result has the sign of the dividend `lhs` and
    a magnitude below `|rhs|`. Defined as

    ```
    rem(lhs, rhs) = lhs - n * rhs,   n = trunc(lhs / rhs)
    ```

    with `lhs / rhs` taken over the real numbers.

    - Floating point: `rem(lhs, rhs) = fmod(lhs, rhs)`. `fmod` works on the
      significands of `|lhs|` and `|rhs|` and never forms a floating point
      quotient: it aligns the exponents and reduces `|lhs|` by shift-and-subtract
      long division, shifting the running remainder left by one bit per unit of
      exponent difference and subtracting the divisor significand whenever the
      remainder is not smaller than it. The result takes the sign of `lhs`, and
      a zero result keeps it.
      Special cases:
      - Either operand is NaN: NaN.
      - `lhs` is infinite or `rhs` is zero: NaN.
      - `lhs` is `+0` or `-0` and `rhs` is nonzero: returns `lhs`.
      - `lhs` is finite and `rhs` is infinite: returns `lhs`.
    - Integer (signed, unsigned and i1): `n` is the integer quotient truncated
      toward zero. `rhs == 0`, or a signed `lhs` equal to the minimum value of
      the type with `rhs == -1`, is undefined behavior. The reference interpreter does not support i1.
  }];
}

def TensorIR_MaxOp : TensorIR_PointWiseOpBinary<"max", [Commutative]> {
  let summary = "Compute the pointwise maximum of two tensors";
  let description = [{
    Computes the maximum of corresponding elements in `$lhs` and `$rhs`.
    For floating-point element types, NaNs propagate: if either operand is
    NaN, the result is NaN. Integer element types use their signed or unsigned
    ordering and are not affected by NaN semantics.
  }];
}

def TensorIR_MinOp : TensorIR_PointWiseOpBinary<"min", [Commutative]> {
  let summary = "Compute the pointwise minimum of two tensors";
  let description = [{
    Computes the minimum of corresponding elements in `$lhs` and `$rhs`.
    For floating-point element types, NaNs propagate: if either operand is
    NaN, the result is NaN. Integer element types use their signed or unsigned
    ordering and are not affected by NaN semantics.
  }];
}
def TensorIR_XorOp :
    TensorIR_PointWiseIntegerOpBinary<"xor", [Commutative]> {
  let description = [{
    Computes the bitwise XOR of corresponding integer elements.
  }];
}
def TensorIR_ShiftLeftOp :
    TensorIR_PointWiseIntegerOpBinary<"shift_left"> {
  let description = [{
    Shifts each `$lhs` element left by the corresponding `$rhs` element.
    Shift amounts are interpreted as unsigned integers. With the default
    `none` overflow policy, bits shifted out are discarded and shift amounts
    greater than or equal to the element width produce zero.

    `no_signed_wrap`, `no_unsigned_wrap`, and `no_wrap` assume that the
    mathematical left shift fits in the signed, unsigned, or both ranges,
    respectively. Violating an assumption is undefined behavior.
  }];
  let arguments = (ins
    Arg<TensorIR_IntOrBoolTensor, "Left-hand side integer tensor">:$lhs,
    Arg<TensorIR_IntOrBoolTensor, "Right-hand side integer tensor">:$rhs,
    DefaultValuedAttr<IntegerOverflowAttr, "IntegerOverflow::NONE">:$overflow
  );
  let assemblyFormat =
      "$lhs `,` $rhs (`overflow` $overflow^)? attr-dict `:` type($output)";
}
def TensorIR_ShiftRightOp :
    TensorIR_PointWiseIntegerOpBinary<"shift_right"> {
  let description = [{
    Shifts each `$lhs` element right by the corresponding `$rhs` element.
    Shift amounts are interpreted as unsigned integers. Signed input tensors
    use an arithmetic shift, while unsigned and i1 input tensors use a logical
    shift. Shift amounts greater than or equal to the element width produce
    sign bits for signed tensors and zero for unsigned and i1 tensors.
  }];
}
def TensorIR_MulHighOp : TensorIR_PointWiseOpBase<"mul_high",
    [SameOperandsAndResultType, ElementwiseMappable, Commutative]> {
  let summary = "Compute the high half of an unsigned integer product";
  let description = [{
    Multiplies corresponding unsigned N-bit integer elements and returns the
    upper N bits of each full 2N-bit product. I1 elements are interpreted as
    unsigned integers. Signed integers and floating-point types are not
    supported.
  }];
  let arguments = (ins
    Arg<TensorIR_UnsignedIntTensor, "Left-hand side unsigned integer tensor">:$lhs,
    Arg<TensorIR_UnsignedIntTensor, "Right-hand side unsigned integer tensor">:$rhs
  );
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($output)";
}
def TensorIR_FmaOp : TensorIR_PointWiseOpBase<"fma",
    [SameOperandsAndResultType, ElementwiseMappable]> {
  let summary = "Compute a fused pointwise multiply-add";
  let description = [{
    Computes `lhs * rhs + acc` for corresponding floating-point elements as a
    fused operation. The rounding mode and flush-to-zero behavior
    are explicit attributes matching the corresponding CudaTile operation.
  }];
  let arguments = (ins
    Arg<TensorIR_BaseFloatTensor, "Left-hand side multiplicand tensor">:$lhs,
    Arg<TensorIR_BaseFloatTensor, "Right-hand side multiplicand tensor">:$rhs,
    Arg<TensorIR_BaseFloatTensor, "Accumulator tensor">:$acc,
    DefaultValuedAttr<RoundingModeAttr,
                      "RoundingMode::NEAREST_EVEN">:$rounding_mode,
    UnitAttr:$ftz
  );
  let assemblyFormat = "$lhs `,` $rhs `,` $acc prop-dict attr-dict `:` type($output)";
  let hasVerifier = 1;
}

def TensorIR_AddSquareOp : TensorIR_PointWiseOpBinary<
    "add_square", [TensorIR_EvaluatesInComputeType]>;
def TensorIR_Atan2Op
    : TensorIR_PointWiseOpBinary<"atan2", [ResultsAreFloatLike]>;

def TensorIR_PowOp : TensorIR_PointWiseOpBase<"pow",
  [AllTypesMatch<["lhs", "output"]>, AllShapesMatch<["lhs", "rhs"]>]> {
  let summary =
      "Compute the power of a tensor by raising each element to an exponent";
  let description = [{
    This operation raises each element of the tensor $lhs to the power
    specified by the corresponding element in the tensor $rhs.

    This operation supports two cases:
    1. Both $lhs and $rhs have the same element type (both float or both integer)
    2. $lhs is a floating-point tensor and $rhs is an integer tensor

    Any other combination of element types is not supported.
  }];
  let arguments = (ins
    Arg<TensorIR_ArithmeticTensor, "The base of the power operation">:$lhs,
    Arg<TensorIR_ArithmeticTensor, "The exponent of the power operation">:$rhs
  );
  let hasVerifier = 1;
  let assemblyFormat =
      "$lhs `,` $rhs attr-dict `:` `(` type($lhs) `,` type($rhs) `)` `->` "
      "type($output)";
}

// Unary Operations
def TensorIR_AbsOp : TensorIR_ArithmeticOpUnary<"abs">;
def TensorIR_CeilOp : TensorIR_ArithmeticOpUnary<"ceil", [ResultsAreFloatLike]>;
def TensorIR_CosOp : TensorIR_ArithmeticOpUnary<"cos", [ResultsAreFloatLike]>;
def TensorIR_CoshOp : TensorIR_ArithmeticOpUnary<
    "cosh", [ResultsAreFloatLike], TensorIR_BaseFloatTensor>;
def TensorIR_ExpOp : TensorIR_ArithmeticOpUnary<"exp", [ResultsAreFloatLike]> {
  // clang-format off
  let description = [{
    Computes element-wise exp with a per-operation accuracy policy, defaulting
    to `full`. `full` selects CUDA Math exponential evaluation; it does not
    promise correctly rounded results. `approx` selects a fast hardware
    approximation using exp2 with log2(e) scaling and requires Tile IR 13.3
    or newer. CUDA Tile emulates f16 and bf16 `full` evaluation in f32.
    Its `approx` mode requires f32, so narrow inputs are widened before
    evaluation and the result is rounded back. `approx` is not supported
    for f64.

    Example:
    ```mlir
    %y = nv_tensor_ir.exp %x
      <{rounding_mode = #nv_tensor_ir.exp_rounding_mode<approx>}>
      : tensor<128xf32>
    ```
  }];
  // clang-format on
  let arguments = (ins
    Arg<TensorIR_ArithmeticTensor, "Input tensor">:$input,
    DefaultValuedAttr<ExpRoundingModeAttr, "ExpRoundingMode::Full">:$rounding_mode
  );
  let assemblyFormat = "$input prop-dict attr-dict `:` type($input)";
  let hasVerifier = 1;
}
def TensorIR_Exp2Op : TensorIR_PointWiseOpBase<"exp2",
    [SameOperandsAndResultType, ElementwiseMappable, ResultsAreFloatLike]> {
  let arguments = (ins
    Arg<TensorIR_BaseFloatTensor, "Input tensor">:$input,
    UnitAttr:$ftz
  );
  let assemblyFormat = "$input prop-dict attr-dict `:` type($output)";
  let hasVerifier = 1;
}
def TensorIR_ExpM1Op : TensorIR_ArithmeticOpUnary<
    "expm1", [ResultsAreFloatLike, TensorIR_EvaluatesInComputeType]> {
  let summary =
      "Compute exp(x) - 1 for each element in the tensor";
  let description = [{
    Computes `exp(x) - 1` for each element of the input tensor.

    The result is accurate when `x` is close to zero. A direct computation of
    `exp(x) - 1` loses precision in this case, because `exp(x)` is close to 1.
    The lowering to CudaTile uses Kahan's method to prevent this loss.

    The result has the same shape and element type as the input. The element
    type must be a floating-point type.
  }];
}

def TensorIR_FloorOp
    : TensorIR_ArithmeticOpUnary<"floor", [ResultsAreFloatLike]>;
def TensorIR_LogOp : TensorIR_ArithmeticOpUnary<"log", [ResultsAreFloatLike]>;
def TensorIR_Log2Op : TensorIR_ArithmeticOpUnary<
    "log2", [ResultsAreFloatLike], TensorIR_BaseFloatTensor>;
def TensorIR_Log1POp : TensorIR_ArithmeticOpUnary<
    "log1p", [ResultsAreFloatLike, TensorIR_EvaluatesInComputeType]> {
  let summary =
      "Compute log(1 + x) for each element in the tensor";
  let description = [{
    Computes `log(1 + x)` for each element of the input tensor.

    The result is accurate when `x` is close to zero. A direct computation of
    `log(1 + x)` loses precision in this case, because `1 + x` rounds to a
    value close to 1. The lowering to CudaTile uses Kahan's method to prevent
    this loss.

    The result has the same shape and element type as the input. The element
    type must be a floating-point type.
  }];
}
def TensorIR_NegOp : TensorIR_ArithmeticOpUnary<"neg", [ResultsAreFloatLike]>;
def TensorIR_NegIOp : TensorIR_PointWiseOpBase<"negi",
    [SameOperandsAndResultType, ElementwiseMappable]> {
  let summary = "Negate an integer tensor pointwise";
  let description = [{
    Negates each integer element, interpreting its bits as a signed integer
    regardless of the tensor element type's signedness. The default overflow
    policy permits wrap-around. `no_signed_wrap` assumes signed overflow does
    not occur, while `no_wrap` excludes signed and unsigned overflow.
    Violating an assumption is undefined behavior. `no_unsigned_wrap` is not
    supported.
  }];
  let arguments = (ins
    Arg<TensorIR_IntOrBoolTensor, "Input integer tensor">:$input,
    DefaultValuedAttr<IntegerOverflowAttr, "IntegerOverflow::NONE">:$overflow
  );
  let assemblyFormat = "$input (`overflow` $overflow^)? attr-dict `:` type($output)";
  let hasVerifier = 1;
}
def TensorIR_RsqrtOp
    : TensorIR_ArithmeticOpUnary<"rsqrt", [ResultsAreFloatLike]>;
def TensorIR_SinOp : TensorIR_ArithmeticOpUnary<"sin", [ResultsAreFloatLike]>;
def TensorIR_SinhOp : TensorIR_ArithmeticOpUnary<
    "sinh", [ResultsAreFloatLike], TensorIR_BaseFloatTensor>;
def TensorIR_SqrtOp : TensorIR_ArithmeticOpUnary<"sqrt", [ResultsAreFloatLike]>;
def TensorIR_TanOp : TensorIR_ArithmeticOpUnary<"tan", [ResultsAreFloatLike]>;
def TensorIR_ErfOp : TensorIR_ArithmeticOpUnary<"erf", [ResultsAreFloatLike]>;
def TensorIR_ReciprocalOp
    : TensorIR_ArithmeticOpUnary<"reciprocal", [ResultsAreFloatLike]>;

// Activation Operations
def TensorIR_ReluFwdOp : TensorIR_ArithmeticOpUnary<"relu_fwd", [ResultsAreFloatLike]> {
  let summary = "Apply the rectified linear unit pointwise";
  let description = [{
    Computes `max(0, input)` for each floating-point element. NaNs propagate:
    a NaN input produces a NaN result.
  }];
}

def TensorIR_TanhFwdOp
    : TensorIR_ArithmeticOpUnary<"tanh_fwd", [ResultsAreFloatLike]>;
def TensorIR_SigmoidFwdOp
    : TensorIR_ArithmeticOpUnary<
          "sigmoid_fwd", [ResultsAreFloatLike, TensorIR_EvaluatesInComputeType]>;
def TensorIR_GeluFwdOp
    : TensorIR_ArithmeticOpUnary<
          "gelu_fwd", [ResultsAreFloatLike, TensorIR_EvaluatesInComputeType]>;
def TensorIR_GeluApproxTanhFwdOp
    : TensorIR_ArithmeticOpUnary<
          "gelu_approx_tanh_fwd", [ResultsAreFloatLike, TensorIR_EvaluatesInComputeType]>;

def TensorIR_GeluBwdOp
    : TensorIR_PointWiseOpBinary<
          "gelu_bwd", [ResultsAreFloatLike, TensorIR_EvaluatesInComputeType]>;
def TensorIR_SigmoidBwdOp
    : TensorIR_PointWiseOpBinary<
          "sigmoid_bwd", [ResultsAreFloatLike, TensorIR_EvaluatesInComputeType]>;
def TensorIR_TanhBwdOp
    : TensorIR_PointWiseOpBinary<
          "tanh_bwd", [ResultsAreFloatLike, TensorIR_EvaluatesInComputeType]>;
def TensorIR_GeluApproxTanhBwdOp
    : TensorIR_PointWiseOpBinary<
          "gelu_approx_tanh_bwd", [ResultsAreFloatLike, TensorIR_EvaluatesInComputeType]>;
def TensorIR_ReluBwdOp
    : TensorIR_PointWiseOpBinary<"relu_bwd", [ResultsAreFloatLike]>;

def TensorIR_SoftplusFwdOp : TensorIR_ActivationFwdWithBetaOp<
    "softplus_fwd", [ResultsAreFloatLike, TensorIR_EvaluatesInComputeType]> {
  let description = [{
    Computes `log(1 + exp(beta * x)) / beta` for each element of `x`. The
    activation evaluates in the compute type of `x`, where `beta` must be
    nonzero.
  }];
  let hasVerifier = 1;
}

def TensorIR_SwishFwdOp : TensorIR_ActivationFwdWithBetaOp<
    "swish_fwd", [ResultsAreFloatLike, TensorIR_EvaluatesInComputeType]>;

def TensorIR_EluFwdOp : TensorIR_ActivationFwdWithBetaOp<
    "elu_fwd", [ResultsAreFloatLike, TensorIR_EvaluatesInComputeType]>;

def TensorIR_SoftplusBwdOp : TensorIR_ActivationBwdWithBetaOp<
    "softplus_bwd", [ResultsAreFloatLike, TensorIR_EvaluatesInComputeType]>;

def TensorIR_SwishBwdOp : TensorIR_ActivationBwdWithBetaOp<
    "swish_bwd", [ResultsAreFloatLike, TensorIR_EvaluatesInComputeType]>;

def TensorIR_EluBwdOp : TensorIR_ActivationBwdWithBetaOp<
    "elu_bwd", [ResultsAreFloatLike, TensorIR_EvaluatesInComputeType]>;

def TensorIR_BinarySelectOp : TensorIR_PointWiseOpBase<"binary_select",
  [AllTypesMatch<["lhs", "rhs", "output"]>,
  TypesMatchWith<
    "selector type has i1 element type and same shape as other operands",
    "lhs", "selector", "::llvm::cast<RankedTensorType>($_self).clone("
    "::mlir::IntegerType::get($_self.getContext(), 1))">]> {
  let summary = "Use a selector tensor to select between two inputs.";
  let description = [{
    The boolean selector tensor selects pointwise elements of the
    $lhs and $rhs tensors. All shapes must match and the element
    types of the two inputs must match.
  }];
  let arguments = (ins
    Arg<TensorIR_TensorType, "Boolean tensor used for selection">:$selector,
    Arg<TensorIR_TensorType, "Left-hand side tensor of the select">:$lhs,
    Arg<TensorIR_TensorType, "Right-hand side tensor of the select">:$rhs
  );
  let assemblyFormat =
      "$selector `` `,` $lhs `` `,` $rhs attr-dict `:` type($lhs)";
}

def TensorIR_CmpOp : TensorIR_PointWiseOpBase<"cmp",
  [SameTypeOperands, TypesMatchWith<
    "result type has i1 element type and same shape as operands",
    "lhs", "output", "::llvm::cast<RankedTensorType>($_self).clone("
    "::mlir::IntegerType::get($_self.getContext(), 1))">]> {
  let summary = "Compare two tensors and produce the result in a new tensor.";
  let description = [{
    This operation takes two tensors of the same shape and returns a new
    tensor of the same shape as the inputs with boolean element type.

    This operation can perform both integer and floating point comparisons
    based on the operand tensor element types. It takes either an IntegerComparator or
    FloatComparator attribute:

    - For integer tensor inputs, the comparator must be an IntegerComparator:
      "eq", "neq", "gt", "ge", "lt", "le"

    - For floating point tensor inputs, the comparator must be a FloatComparator:
      "ueq", "une", "ugt", "uge", "ult", "ule", "oeq", "one", "ogt", "oge", "olt", "ole"

    Examples:
    ```mlir
    // Integer comparison
    %result = nv_tensor_ir.cmp %lhs eq %rhs : tensor<10x10xsi32>

    // Float comparison
    %result = nv_tensor_ir.cmp %lhs oeq %rhs : tensor<10x10xf32>
    ```
  }];
  let arguments = (ins
    Comparator:$comparator,
    Arg<TensorIR_ArithmeticTensor, "Left-hand side tensor of the operation">:$lhs,
    Arg<TensorIR_ArithmeticTensor, "Right-hand side tensor of the operation">:$rhs
  );
  let results = (outs
    TensorIR_BoolTensor:$output
  );
  let assemblyFormat = "$lhs $comparator $rhs attr-dict `:` type($lhs)";
  let hasVerifier = 1;
}

// Bitwise Operations

def TensorIR_AndOp : TensorIR_PointWiseIntegerOpBinary<"and", [Commutative]>;
def TensorIR_OrOp : TensorIR_PointWiseIntegerOpBinary<"or", [Commutative]>;
def TensorIR_NotOp : TensorIR_PointWiseOpUnary<"not", [], TensorIR_IntOrBoolTensor>;

def TensorIR_ShapeCastOp : TensorIR_PointWiseOpUnary<"shape_cast", [],
    TensorIR_TensorType,
    [SameOperandsAndResultShape, SameOperandsAndResultElementType]> {
  let summary = "Change static shape information without changing a tensor";
  let description = [{
    Preserves every element, element type, rank, dimension order, and runtime
    extent. Only static shape information changes: a static dimension may become
    dynamic, or a dynamic dimension may become static. Corresponding static
    dimensions must agree. This operation does not reshape, broadcast, copy,
    or convert elements.

    Refining a dynamic dimension to a static extent asserts that the runtime
    extent equals that value. No runtime check is emitted; violating this
    precondition is undefined behavior. Relaxing static dimensions is always
    valid. Identical input and output types are allowed.

    ```mlir
    %dynamic = nv_tensor_ir.shape_cast %input : tensor<2x32xf32> -> tensor<?x?xf32>
    %refined = nv_tensor_ir.shape_cast %dynamic : tensor<?x?xf32> -> tensor<2x?xf32>
    ```
  }];
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($output)";
  let hasFolder = 1;
}

def TensorIR_ConvertOp : TensorIR_PointWiseOpUnary<"convert", [],
        TensorIR_TensorType, [AllShapesMatch<["input", "output"]>]> {
  let summary = "Convert operation";
  let description = [{
    Performs an element-wise conversion from one element type to another on
    `input` tensor, producing a `result` tensor of the same shape. This
    operation does not perform (de)quantization. If the input and result
    element types are identical, the value is unchanged.

    The following conversion semantics apply. `i1` is a boolean type, and its
    rules take precedence over the integer rules:

    * **To boolean (`i1`)**: `+0.0`, `-0.0`, and integer zero become false.
      Every other value becomes true, including `NaN`, positive and negative
      infinity, and every nonzero integer or finite floating-point value.
    * **From boolean (`i1`)**: false becomes zero and true becomes one in the
      result element type.
    * **Floating-point to floating-point**: the result is the nearest value
      representable by the result type, with ties rounded to even. Overflow
      and special values follow the result type's floating-point semantics.
    * **Floating-point to non-boolean integer**: the input is rounded toward
      zero. The behavior is undefined if the input is `NaN` or infinity, or
      if the rounded value is outside the result type's representable range.
    * **Integer to floating-point**: the input is interpreted according to its
      signedness and rounded to the nearest value representable by the result
      type, with ties rounded to even.
    * **Integer to integer**: widening sign-extends signed inputs and
      zero-extends unsigned inputs. Narrowing discards the most significant
      bits. Conversion between types of equal width preserves the bit pattern;
      the result is interpreted according to the result type's signedness.

    Example:
    ```mlir
    %result = nv_tensor_ir.convert %input : tensor<3xf32> -> tensor<3xf64>
    ```
  }];
  let arguments = (ins
    Arg<TensorIR_TensorType, "Input tensor of the operation">:$input
  );
  let builders = [
    OpBuilder<(ins "Value":$input, "Type":$resultElementTy)>];
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($output)";
  let hasCanonicalizer = 1;
  let hasFolder = 1;
}

def TensorIR_ReduceOp
    : TensorIR_Op<
          "reduce", [Pure, OpAsmOpInterface,
                     DeclareOpInterfaceMethods<IterationDomainOpInterface,
                         ["buildSegments"]>,
                     TileableOpInterface]> {
  let summary = "Reduce operator";
  let description = [{
    Reduce operation represents reducing values of a tensor in one or more dimensions.
    - `$input` could either be virtual or non-virtual.
    - `$dimensions` indicates the axis to be reduced.
    - `$reduction_mode` indicates the operation to be used by the reduce, e.g. max, min, sum, etc.

    For floating-point inputs, the built-in `min`, `max`, and `amax` modes
    propagate NaNs. If any element in a reduction slice is NaN, the result for
    that slice is NaN. `amax` first takes the absolute value of each element
    and then applies the same NaN-propagating maximum reduction.

    The optional `compute_type` specifies the floating-point type used for
    input conversion, intermediate arithmetic, partial reductions, and
    finalization. For example, `norm2` squares inputs, sums, and takes the
    square root in this type; `avg` also divides in this type. The final value
    is converted to the result element type. Explicit types may be f16, bf16,
    f32, or f64 and require floating-point inputs and results.

    Without `compute_type`, floating-point `add`, `mul`, `mul_no_zeros`,
    `avg`, `norm1`, and `norm2` use the compute type of the input element type.
    The exact `min`, `max`, and `amax` modes use the input element type.
    Integer reductions retain their input element type. Backends may widen
    unsupported arithmetic only while preserving the specified precision.
    The reference interpreter does not support explicit `compute_type`.

    ```mlir
    %reduce = nv_tensor_ir.reduce(%input)<
        dimensions = [1],
        reduction_mode = <add> >
        : tensor<16x32x64xf32> -> tensor<16x1x64xf32>
    ```

    The result either retains every reduced dimension with static extent 1 or
    drops every reduced dimension. Every non-reduced result dimension is
    inherited from the corresponding input dimension, including its
    static/dynamic type information. At runtime, inherited dynamic extents
    equal their input extents.
  }];
  let arguments = (ins
    TensorIR_ArithmeticTensor:$input,
    ConfinedAttr<DenseI32ArrayAttr, [DenseArrayMinCt<1>]>:$dimensions,
    ReductionModeAttr:$reduction_mode,
    OptionalAttr<TypeAttrOf<AnyTypeOf<[F16, BF16, F32, F64]>>>:$compute_type
  );
  let results = (outs TensorIR_ArithmeticTensor:$output);
  let assemblyFormat = [{`(`$input`)` `<`
                         `dimensions` `=` $dimensions `,`
                         `reduction_mode` `=` $reduction_mode
                         (`,` `compute_type` `=` $compute_type^)? `>`
                         attr-dict `:` type($input) `->` type($output)}];
  let extraClassDeclaration = [{
    /// Returns true when the result omits every reduced dimension.
    bool dropsReducedDimensions();

    /// Returns the explicit compute type or the mode-dependent default.
    Type getEffectiveComputeType();

    /// Returns true for the add, mul, max, and min modes, which combine the
    /// input elements directly. tir-expand-ops rewrites the other built-in
    /// modes into these.
    bool isPrimitiveReduction();
  }];
  let hasFolder = 1;
  let hasVerifier = 1;
}

def TensorIR_TypedAttrArray
    : TypedArrayAttrBase<TypedAttrInterface, "array of typed attributes">;

def TensorIR_ReduceUDOp : TensorIR_Op<"reduce_ud",
  [Pure, SingleBlockImplicitTerminator<"YieldOp">, OpAsmOpInterface,
    DeclareOpInterfaceMethods<IterationDomainOpInterface, ["buildSegments"]>,
    TileableOpInterface
  ]> {
  let summary = "Reduce operator for user defined implementation";
  let description = [{
    Reduce operation represents reducing values of a tensor in one or more dimensions.
    - `$input` could either be virtual or non-virtual.
    - `$dimensions` indicates the axis to be reduced.
    - `$identity` is required. It is a property of the _reduction functor_ and
      is used in parallel algorithms to ensure correct parallel reduction. For
      example, the identities of `min` and `max` are `+inf` and `-inf`,
      respectively.

    The body must implement an associative and commutative reduction functor.
    Taken together, the entries in `$identity` must form a two-sided identity
    for the tuple-valued functor. For `N` inputs, the body arguments are ordered
    `[lhs_0, ..., lhs_N-1, rhs_0, ..., rhs_N-1]` and represent two
    `N`-component tuples. Neither tuple has a privileged role: either may be an
    input element tuple, the identity tuple, or a partial result produced by an
    earlier application of the body. This includes an application with the
    identity on both sides, which can arise when padding creates empty partial
    reductions. These semantic requirements permit a parallel implementation
    to reassociate the reduction and cannot in general be verified statically.

    Pointwise transformations must be expressed before `reduce_ud`, leaving the
    body to combine transformed values. For example, a sum of reciprocals is a
    pointwise reciprocal followed by an addition reduction, not a body that
    computes `accumulator + 1 / value`.

    A region defines the reduction functionality:
    ```mlir
    %reduce = nv_tensor_ir.reduce_ud(%inputs)<
        dimensions = [1],
        identity = [0.000000e+00 : f32]>
        (%lhs: f32, %rhs: f32) {
          %0 = arith.addf %lhs, %rhs: f32
          nv_tensor_ir.yield %0 : f32
        } : (tensor<16x32x64xf32>) -> (tensor<16x1x64xf32>)
    ```
    The following example demonstrates using the `nv_tensor_ir.reduce_ud` operation to
    implement Welford's online algorithm for computing mean and variance statistics
    along a reduction dimension.
    The operation takes three input tensors (input values, m2 values, and weights)
    and produces three output tensors (mean, m2, and weight) after reduction.
    `%mean_lhs`, `%m2_lhs`, `%weight_lhs` are one partial summary and
    `%mean_rhs`, `%m2_rhs`, `%weight_rhs` are another partial summary.
    Each element in `$identity` is the identity value of `%mean`, `%m2`, and
    `%weight`, respectively. A zero-weight summary is empty. When either side is
    empty, the body substitutes the nonempty mean before computing the delta to
    keep the eagerly evaluated candidate arithmetic finite, then selects the
    nonempty summary unchanged. A nonzero denominator handles two empty
    summaries, which combine to the identity tuple.
    All input shapes equal-merge. The results either retain every reduced
    dimension with static extent 1 or drop every reduced dimension, and all
    results use the same convention.
    ```mlir
    %reduce0, %reduce1, %reduce2 = nv_tensor_ir.reduce_ud(%input, %m2, %weight)<
    dimensions = [1],
    identity = [0.000000e+00 : f32, 0.000000e+00 : f32, 0.000000e+00 : f32]>
    (%mean_lhs: f32, %m2_lhs: f32, %weight_lhs: f32,
     %mean_rhs: f32, %m2_rhs: f32, %weight_rhs: f32) {
      %zero = arith.constant 0.0 : f32
      %one = arith.constant 1.0 : f32
      %lhs_is_empty = arith.cmpf oeq, %weight_lhs, %zero : f32
      %rhs_is_empty = arith.cmpf oeq, %weight_rhs, %zero : f32
      %safe_mean_lhs = arith.select %lhs_is_empty, %mean_rhs, %mean_lhs : f32
      %safe_mean_rhs = arith.select %rhs_is_empty, %mean_lhs, %mean_rhs : f32
      %delta = arith.subf %safe_mean_rhs, %safe_mean_lhs : f32
      %weight_sum = arith.addf %weight_lhs, %weight_rhs : f32
      %weight_sum_is_zero = arith.cmpf oeq, %weight_sum, %zero : f32
      %safe_weight_sum = arith.select %weight_sum_is_zero, %one, %weight_sum : f32
      %rhs_fraction = arith.divf %weight_rhs, %safe_weight_sum : f32
      %mean_update = arith.mulf %delta, %rhs_fraction : f32
      %mean_candidate = arith.addf %safe_mean_lhs, %mean_update : f32
      %m2_sum = arith.addf %m2_lhs, %m2_rhs : f32
      %delta_squared = arith.mulf %delta, %delta : f32
      %weighted_delta = arith.mulf %delta_squared, %weight_lhs : f32
      %m2_update = arith.mulf %weighted_delta, %rhs_fraction : f32
      %m2_candidate = arith.addf %m2_sum, %m2_update : f32
      %mean_or_lhs = arith.select %rhs_is_empty, %mean_lhs, %mean_candidate : f32
      %combined_mean = arith.select %lhs_is_empty, %mean_rhs, %mean_or_lhs : f32
      %m2_or_lhs = arith.select %rhs_is_empty, %m2_lhs, %m2_candidate : f32
      %combined_m2 = arith.select %lhs_is_empty, %m2_rhs, %m2_or_lhs : f32
      nv_tensor_ir.yield %combined_mean, %combined_m2, %weight_sum : f32, f32, f32
    } : tensor<8x32x64xf32>, tensor<8x32x64xf32>,
    tensor<8x32x64xf32> -> tensor<8x1x64xf32>,
    tensor<8x1x64xf32>, tensor<8x1x64xf32>
  }];
  let arguments = (ins Variadic<TensorIR_TensorType>:$inputs,
      ConfinedAttr<DenseI32ArrayAttr, [DenseArrayMinCt<1>]>:$dimensions,
      TensorIR_TypedAttrArray:$identity);
  let regions = (region SizedRegion<1>:$body);
  let results = (outs Variadic<TensorIR_TensorType>:$output);
  let assemblyFormat = [{
    `(` $inputs `)` `<`
    `dimensions` `=` $dimensions `,`
    `identity` `=` $identity `>`
    custom<ReductionBody>($body)
    attr-dict `:` type($inputs) `->` type($output)
  }];
  let extraClassDeclaration = [{
    /// Returns true when every result omits every reduced dimension.
    bool dropsReducedDimensions();
  }];
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}

def TensorIR_YieldOp
    : TensorIR_Op<"yield", [
        ParentOneOf<["ComputeOp", "ReduceUDOp", "ScanSliceOp", "ScatterOp"
                    ]>,
        Pure, Terminator,
        DeclareOpInterfaceMethods<
            RegionBranchTerminatorOpInterface,
            ["getMutableSuccessorOperands", "getSuccessorRegions"]>]> {
  let summary = "Yield operation";

  let description = [{
    `nv_tensor_ir.yield` is a special terminator operation for blocks inside regions
    in `nv_tensor_ir` ops. It returns values to the immediately enclosing `nv_tensor_ir` op.

    The operation takes a variable number of operands and produces no results.

    Example:

    ```mlir
    nv_tensor_ir.yield %f0, %f1 : f32, f32
    ```
  }];

  let arguments = (ins Variadic<AnyType>:$result);
  let builders = [OpBuilder<(ins), [{ /* nothing to do */ }]>];
  let assemblyFormat = "$result attr-dict (`:` type($result)^)?";
}

def TensorIR_ContractionOp : TensorIR_Op<"contraction", [Pure,
    DeclareOpInterfaceMethods<IterationDomainOpInterface,
                              ["getAccumulators", "buildSegments"]>,
    TileableOpInterface]> {
  let summary =
      "Tensor contraction with multiple product and reduction dimensions";
  let description = [{
    Computes `C = A * B`, or `C = Acc + A * B` with an accumulator,
    summing over each contraction dimension. Operand interpretation, product
    precision, and accumulation follow the `matmul` semantics below. Narrow
    integer products are widened rather than truncated; floating-point product
    precision is not fixed by the input format. The accumulator must have
    exactly C's type.

    `domain_maps` contains three affine maps, for A, B, and C respectively,
    from a shared logical iteration domain to tensor dimension indices, as
    in Linalg. Each map must be a symbol-free projected permutation with one
    result per tensor dimension. Input dimensions can appear in any order.
    The optional accumulator uses C's map.

    Every domain dimension must be one of:
    * batch: appears in A, B, and C;
    * lhs product: appears in A and C only;
    * rhs product: appears in B and C only;
    * contraction: appears in A and B only, and is summed over.

    C's map must list dimensions in [batch..., lhs-product..., rhs-product...]
    order. Within each group the order is unrestricted. Domain dimensions
    need not follow any particular order. Empty product groups allow dot
    products; an empty contraction group gives an outer product.

    For example, a transposed lhs matrix product uses:
    ```mlir
    maps (m, n, k) -> (k, m), (k, n), (m, n)
    ```
    The custom syntax shares the domain across the three maps. Generic syntax
    stores them as the `domain_maps` array of affine map attributes.

    Corresponding batch extents of A and B must be equal. A static extent
    may refine a dynamic extent, and C's batch extent must equal that common
    extent. Unit extents do not implicitly broadcast; use an explicit
    `broadcast` operation to expand an operand. Product extents are inherited
    exactly from their input, including dynamic extents. Corresponding
    contraction extents must agree at runtime; unequal static extents are
    rejected.

    `left_triangle` and `right_triangle` carry the triangular promises of
    `matmul` operands. `left_triangle` declares that A is triangular over its
    lhs product and contraction dimensions, and `right_triangle` declares that
    B is triangular over its contraction and rhs product dimensions. Each
    requires exactly one contraction dimension and at most one product
    dimension of its operand; an absent product dimension is the single row
    or column 0.

    `input_precision` carries the `matmul` input precision: `tf32` rounds the
    f32 inputs A and B to tf32 before the multiply, and requires f32 A, B,
    and C.

  }];
  let arguments = (ins
    TensorIR_TensorType:$a,
    TensorIR_TensorType:$b,
    Optional<TensorIR_TensorType>:$acc,
    ConfinedAttr<AffineMapArrayAttr, [ArrayCount<3>]>:$domain_maps,
    OptionalAttr<TriangleAttr>:$left_triangle,
    OptionalAttr<TriangleAttr>:$right_triangle,
    DefaultValuedAttr<InputPrecisionAttr, "InputPrecision::IEEE">:$input_precision
  );
  let results = (outs TensorIR_TensorType:$c);
  let assemblyFormat = [{
    `(` $a `,` $b `)`
    (`accum` `(` $acc^ `:` type($acc) `)`)?
    `maps` custom<ContractionDomainMaps>($domain_maps)
    prop-dict attr-dict `:` `(` type($a) `,` type($b) `)` `->` type($c)
  }];
  let extraClassDeclaration = [{
    /// Dimension indices of operand `operand` (0 for A, 1 for B) in result
    /// order, or in domain order for contraction dimensions. These accessors
    /// require verified maps.
    SmallVector<int64_t> getBatchDims(unsigned operand);
    SmallVector<int64_t> getFreeDims(unsigned operand);
    SmallVector<int64_t> getContractingDims(unsigned operand);

    /// These accessors require verified indexing maps.
    AffineMap getLhsIndexingMap() {
      return cast<AffineMapAttr>(getDomainMaps()[0]).getValue();
    }
    AffineMap getRhsIndexingMap() {
      return cast<AffineMapAttr>(getDomainMaps()[1]).getValue();
    }
    AffineMap getResultIndexingMap() {
      return cast<AffineMapAttr>(getDomainMaps()[2]).getValue();
    }

    /// Domain dimensions absent from the result are contraction dimensions.
    unsigned getNumContractingDims() {
      AffineMap map = getResultIndexingMap();
      return map.getNumDims() - map.getNumResults();
    }

    /// Domain dimensions absent from one input are the other input's products.
    unsigned getNumLhsProductDims() {
      AffineMap map = getRhsIndexingMap();
      return map.getNumDims() - map.getNumResults();
    }
    unsigned getNumRhsProductDims() {
      AffineMap map = getLhsIndexingMap();
      return map.getNumDims() - map.getNumResults();
    }

    /// Result dimensions that are not products are batch dimensions.
    unsigned getNumBatchDims() {
      return getResultIndexingMap().getNumResults() -
             getNumLhsProductDims() - getNumRhsProductDims();
    }

  }];
  let hasVerifier = 1;
}

def TensorIR_MatmulOp : TensorIR_Op<"matmul", [
    Pure, OpAsmOpInterface, AnchorOpInterface,
    AllRanksMatch<["a", "b", "c"]>,
    DeclareOpInterfaceMethods<IterationDomainOpInterface,
                              ["getAccumulators", "buildSegments"]>,
    TileableOpInterface
  ]> {
  let summary = "Matrix multiplication";
  let description = [{
    Matrix multiplication computes `C = A * B` when no accumulator is
    provided, or `C = Acc + A * B` when the optional accumulator is present.
    The matmul operation supports the following arguments:
    * a: First matrix of type `TensorIR_TensorType`
    * b: Second matrix of type `TensorIR_TensorType`
    * acc: Optional initial accumulator with the same type as `C`
    * left_triangle: Optional `#nv_tensor_ir.triangle<upper>` or
      `#nv_tensor_ir.triangle<lower>`; omission means no
      triangular constraint. Declares
      that A is triangular in its logical innermost [M, K] dimensions.
      Elements outside the declared triangle must already be zero. Backends
      may skip entirely zero K tiles; diagonal tiles are computed normally.
      This is a structural promise, not an elementwise masking operation.
    * right_triangle: Same choices and zero-input promise as left_triangle,
      applied to B's logical innermost [K, N] dimensions. Both parameters
      may be set; the K loop uses the intersection of their allowed ranges.
    * input_precision: Optional `#nv_tensor_ir.input_precision<ieee>` (the
      default) or `#nv_tensor_ir.input_precision<tf32>`. Controls how f32
      inputs use tensor cores. Only f32 matmuls (f32 `A`, `B`, and `C`) may
      use `tf32`; other element types must use `ieee`, which has no effect
      on them.
      - `ieee`: f32 operands are multiplied at full f32 precision. Tensor
        cores do not support this, so the current backend computes the
        product with FMA instructions, which is much slower.
      - `tf32`: both `A` and `B` are rounded to tf32 (round-to-nearest-even)
        before the multiply, so the product can run on tensor cores. The
        accumulator and result stay f32. This trades input precision for
        throughput.

    The numerical semantics follow CUDA Tile matrix-multiply-accumulate
    operations (`mmaf` and `mmai`) for their supported type combinations.
    Input element types determine how operand values are interpreted; they
    do not impose an intermediate rounding or truncation of each product.

    For integer inputs and outputs, products retain their full precision.
    Inputs are interpreted according to their signedness. Accumulator and
    result bit patterns are interpreted as signed integers, as in `mmai`,
    even when the TensorIR result element type is unsigned. Accumulator
    overflow saturates to the signed range of the result element width,
    matching `mmai`'s default overflow mode. Saturating accumulation can
    depend on accumulation order; no particular order is guaranteed. In
    particular, an unsigned 8-bit product of 255 and 2 contributes 510 to
    a 32-bit accumulator, rather than an 8-bit truncated product of 254.

    For floating-point inputs and outputs, products are accumulated without
    a required rounding to the input format first. Intermediate precision,
    fusion, and accumulation order are implementation-dependent, as in
    `mmaf`; results need not be bit-identical across targets, tile sizes,
    or compiler versions. The portable Linalg lowering converts operands
    to the result element type before multiplication and accumulation.

    The two innermost dimensions of tensors `A` and `B` of `TensorIR_TensorType`
    need to satisfy the condition that number of columns of `A` is equal to the
    number of rows of `B`

    The other outer dimensions specify a batch matrix multiplication.

    Unit batch extents do not implicitly broadcast; use an explicit
    `broadcast` operation to expand an operand.
    Corresponding batch dimensions of `A` and `B` must be equal. A static
    extent may refine a dynamic extent, and the result batch dimension must
    equal the merged extent. The result `M` dimension is inherited exactly
    from `A`, the result `N` dimension is inherited exactly from `B`, and the
    two runtime `K` extents must be equal.

    Examples of valid dimensions for A, B are -
    A - [m, k] and B - [k, n] producing C - [m, n]
    A - [b, m, k] and B - [b, k, n] producing C - [b, m, n]
    A - [b0, b1, m, k] and B - [b0, b1, k, n] producing C - [b0, b1, m, n]

  }];
  let arguments = (ins
    // Operands
    Arg<TensorIR_TensorType, "First Tensor of Matmul">:$a,
    Arg<TensorIR_TensorType, "Second Tensor of Matmul">:$b,
    Arg<Optional<TensorIR_TensorType>,
        "Optional initial accumulator for Matmul">:$acc,
    OptionalAttr<TriangleAttr>:$left_triangle,
    OptionalAttr<TriangleAttr>:$right_triangle,
    DefaultValuedAttr<InputPrecisionAttr, "InputPrecision::IEEE">:$input_precision
  );
  let results = (outs
    Arg<TensorIR_TensorType, "Output of Matmul">:$c
  );
  let builders = [
    OpBuilder<(ins "Type":$c, "Value":$a, "Value":$b)>,
    OpBuilder<(ins "Type":$c, "Value":$a, "Value":$b, "Value":$acc)>
  ];

  let extraClassDeclaration = [{
    /// Uses operation name as the base for SSA result value names in the
    /// printed textual IR.
    void getAsmResultNames(function_ref<void(Value, StringRef)> setNameFn) {
      setNameFn(getResult(), getOperation()->getName().stripDialect());
    }

    /// Returns the element types that a staged matmul can use for its result, for
    /// the given `lhsType` and `rhsType`. Tensor IR must follow the CudaTile rules.
    /// Returns `std::nullopt` if CudaTile has no such ops for the input types.
    static std::optional<SmallVector<Type>> deduceCudaTileStagedMatmulTypes(
      Type lhsType, Type rhsType);

  }];

  let assemblyFormat = [{
    `(` $a `,` $b `)`
     (`accum` `(` $acc^ `:` type($acc) `)`)?
    (`input_precision` `=` $input_precision^)?
     prop-dict attr-dict `:`
     `(` type($a) `,` type($b) `)` `->` type($c)
  }];
  let hasVerifier = 1;
}

def TensorIR_DimOp : TensorIR_Op<"dim", [Pure, OpAsmOpInterface,
    ShapedDimOpInterface,
    DeclareOpInterfaceMethods<ValueBoundsOpInterface,
                              ["populateBoundsForIndexValue"]>]> {
  let summary = "Return a tensor dimension extent";
  let description = [{
    Returns the runtime extent of `input` dimension `dimension` as an index
    scalar. This provides scalar SSA values for dynamic shape operands without
    packaging dimensions in a shape tensor.

    ```mlir
    %rows = nv_tensor_ir.dim %input dimension = 0 : tensor<?x32xf32>
    ```
  }];
  let arguments = (ins TensorIR_TensorType:$input, I64Attr:$index);
  let results = (outs Index:$size);
  let assemblyFormat =
      "$input `dimension` `=` $index attr-dict `:` type($input)";
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    /// Interface method of ShapedDimOpInterface: Return the source tensor.
    Value getShapedValue() { return getInput(); }

    /// Interface method of ShapedDimOpInterface: Return the dimension.
    OpFoldResult getDimension() { return getIndexAttr(); }
  }];
}

def TensorIR_AssumeShapeOp : TensorIR_Op<"assume_shape"> {
  let summary = "Assume tensor dimensions equal the supplied extents";
  let description = [{
    Promises that every dimension of `input` equals the corresponding entry
    in `sizes`. Entries are nonnegative integer constants or index SSA
    values. Dimension queries and index arithmetic can express equalities
    between tensor shapes, including scaled dimensions and polynomial
    extents.

    The promise applies throughout the containing TensorIR graph or
    bufferized function. Violating a promised equality or supplying a
    negative runtime extent has undefined behavior. This operation performs
    no runtime check. Shape analysis consumes the promise when deriving
    symbolic extents.

    ```mlir
    %rows = nv_tensor_ir.dim %b dimension = 0 : tensor<?x4xf32>
    %four = arith.constant 4 : index
    %elements = arith.muli %rows, %four : index
    nv_tensor_ir.assume_shape %a, [%elements] : tensor<?xf32>
    ```
  }];
  let arguments = (ins TensorIR_TensorType:$input,
                       Variadic<Index>:$dynamic_sizes,
                       DenseI64ArrayAttr:$static_sizes);
  let assemblyFormat = [{
    $input `,` custom<DynamicIndexList>($dynamic_sizes, $static_sizes)
    attr-dict `:` type($input)
  }];
  let extraClassDeclaration = [{
    SmallVector<OpFoldResult> getMixedSizes();
  }];
  let hasVerifier = 1;
}

def TensorIR_SplatOp : TensorIR_PureTensorOpBase<"splat", [
    DynamicDimsOpInterface, TileableOpInterface,
    DeclareOpInterfaceMethods<IterationDomainOpInterface, ["buildSegments"]>,
    TypesMatchWith<"input type matches data type of output",
                   "output", "input",
                   "::llvm::isa<RankedTensorType>($_self) ? "
                   "::llvm::cast<RankedTensorType>($_self).getElementType() : $_self">
  ]> {
  let summary = "Create tensor filled with a scalar value";
  let description = [{
    Creates a tensor where every element is the given scalar operand. The operand
    is required to be of integer/float type.

    `dynamic_dims` supplies one index scalar for every dynamic result
    dimension, in dimension order. Static result dimensions do not have
    corresponding operands.

    ```mlir
    %alpha_tensor = nv_tensor_ir.splat %alpha
        dynamic_dims(%batch, %rows)
        : tensor<?x?x1xf16>
    ```
  }];

  let arguments = (ins AnyTypeOf<[AnyInteger, AnyFloat]>:$input,
                       Variadic<Index>:$dynamic_sizes);

  let assemblyFormat = [{
    $input
    (`dynamic_dims` `(` $dynamic_sizes^ `)`)?
    attr-dict `:` type($output)
  }];
  let hasCanonicalizer = 1;
}

def TensorIR_BroadcastOp : TensorIR_PureTensorOpBase<"broadcast", [
    DynamicDimsOpInterface,
    DeclareOpInterfaceMethods<IterationDomainOpInterface, ["buildSegments"]>,
    DeclareOpInterfaceMethods<TileableOpInterface, ["generateTile"]>
  ]> {
  let summary = "Tensor broadcast operation";
  let description = [{
    This operation broadcasts a tensor from a shape with dimensions of size 1 to
    a (maybe) larger shape. E.g. broadcasting from shape (?, 1, 1) to (?, ?, ?).

    Every broadcast dim must change from a literal `1` in the input to either a
    dynamic `?` or a literal `>1` in the output (the "shape=1 + dynamic stride"
    convention). The legacy "shape=? + stride=0" convention is no longer
    accepted. Non-broadcast dims must be either identical or both dynamic; a
    no-op broadcast (no dim changes) is also rejected — remove the op instead.

    `dynamic_dims` supplies one index scalar for every dynamic result
    dimension, in dimension order.

    Example:
    ```mlir
    %result = nv_tensor_ir.broadcast %input
        dynamic_dims(%batch, %rows, %cols)
        : tensor<?x1x?xf16> -> tensor<?x?x?xf16>
    ```
  }];

  let arguments = (ins
    Arg<TensorIR_TensorType, "Input tensor to broadcast">:$input,
    Variadic<Index>:$dynamic_sizes
  );
  let assemblyFormat = [{
    $input
    (`dynamic_dims` `(` $dynamic_sizes^ `)`)?
    attr-dict `:` type($input) `->` type($output)
  }];
  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def TensorIR_ConstantOp : TensorIR_Op<"constant", [
    Pure, ConstantLike, OpAsmOpInterface,
    DeclareOpInterfaceMethods<IterationDomainOpInterface, ["buildSegments"]>,
    InferTypeOpAdaptor,
    DeclareOpInterfaceMethods<TileableOpInterface, ["generateTile"]>,
  ]> {
  let summary = "tensor constant operation";
  let description = [{
    Define a tensor ir level constant

    Example:
    ```mlir
    %const = nv_tensor_ir.constant dense<100> : tensor<16x32xui32>
    ```
  }];

  let arguments = (ins TypedAttrInterface:$value);
  let results = (outs TensorIR_TensorLike:$result);

  let assemblyFormat = "$value attr-dict";
  let hasFolder = 1;
}

def TensorIR_ReshapeOp : TensorIR_Op<"reshape", [
    Pure,
    OpAsmOpInterface,
    DynamicDimsOpInterface,
    DeclareOpInterfaceMethods<TileableOpInterface, ["getTileOperandMaps"]>,
    DeclareOpInterfaceMethods<TensorViewOpInterface>,
    AllElementTypesMatch<["input", "output"]>
  ]> {
  let summary = "Reshape a tensor to a new shape";
  let description = [{
    The reshape operation takes an immutable tensor value and produces a tensor
    with the same element type and number of elements but a different shape.

    For a shape `S` of rank `n` and a coordinate `i`, define its canonical
    linear position as:

    ```text
    linear(S, i):
      position = 0
      for d = 0, ..., n - 1:
        position = position * S[d] + i[d]
      return position
    ```

    For input shape `S`, result shape `T`, input coordinate `i`, and result
    coordinate `j`, `result[j] == input[i]` when
    `linear(T, j) == linear(S, i)`. Therefore, reshape preserves the canonical
    flattened sequence, in which the last dimension varies fastest.

    For example, consider a `(2,3)` input whose rows contain `[a,b,c]` and
    `[d,e,f]`. Reshaping it to `(3,2)` produces these values under canonical
    row-major indexing:

    ```text
    [[a,b], [c,d], [e,f]]
    ```

    Example:
    ```mlir
    %result = nv_tensor_ir.reshape %input
              : tensor<2x3xf32> -> tensor<3x2xf32>
    ```

    `dynamic_dims` supplies one index scalar for every dynamic result
    dimension, in dimension order.
  }];

  let arguments = (ins
    Arg<TensorIR_TensorType, "Input tensor to reshape">:$input,
    Variadic<Index>:$dynamic_sizes
  );
  let results = (outs
    Arg<TensorIR_TensorType, "Reshaped output tensor">:$output
  );

  let assemblyFormat = [{
    $input
    (`dynamic_dims` `(` $dynamic_sizes^ `)`)?
    attr-dict `:` type($input) `->` type($output)
  }];
  let hasFolder = 1;
  let hasVerifier = 1;
}

def TensorIR_TransposeOp
    : TensorIR_Op<"transpose",
                  [Pure, OpAsmOpInterface, SameOperandsAndResultElementType,
                   AllRanksMatch<["input", "output"]>,
                   DeclareOpInterfaceMethods<IterationDomainOpInterface,
                                             ["buildSegments"]>,
                   TileableOpInterface]> {
  let summary = "Transpose a tensor by permuting its dimensions";
  let description = [{
    The transpose operation takes a tensor and produces a new tensor with the same
    element type and permuted dimensions according to the specified permutation.
    The permutation is specified as an array of dimension indices that define how
    the input dimensions map to output dimensions.

    For a tensor with rank N, the permutation must be a valid permutation of
    indices [0, 1, ..., N-1]. The output shape is determined by applying the
    permutation to the input shape.
    More formally, for all indices i of the input,  output[permutation(i)] = input[i]

    Examples:
    ```mlir
    // Transpose a 2x3 matrix (swap rows and columns)
    %transposed = nv_tensor_ir.transpose %input permutation = [1, 0] : tensor<2x3xf32> -> tensor<3x2xf32>

    // Transpose a 3D tensor
    %transposed = nv_tensor_ir.transpose %input permutation = [2, 0, 1] : tensor<2x3x4xf32> -> tensor<4x2x3xf32>
    ```
  }];

  let arguments = (ins
    Arg<TensorIR_TensorType, "Input tensor to transpose">:$input,
    DenseI64ArrayAttr:$permutation
  );
  let results = (outs
    Arg<TensorIR_TensorType, "Transposed output tensor">:$output
  );

  let assemblyFormat =
      "$input `permutation` `=` $permutation attr-dict `:` type($input) "
      "`->` type($output)";
  let hasCanonicalizer = 1;
  let hasFolder = 1;
  let hasVerifier = 1;
}

def TensorIR_SliceOp
    : TensorIR_Op<
          "slice", [Pure, OpAsmOpInterface,
                    AllElementTypesMatch<["input", "output"]>,
                    AllRanksMatch<["input", "output"]>,
                    DeclareOpInterfaceMethods<TileableOpInterface,
                        ["getTileOperandMaps", "generateTile"]>,
                    DeclareOpInterfaceMethods<TensorViewOpInterface,
                        ["getViewWindow"]>]> {
  let summary = "Extract a slice from a tensor";
  let description = [{
    The slice operation extracts a subtensor from the input tensor using
    per-dimension start indices, limit indices (exclusive), and strides. The
    result shape is always statically known. When an input dimension is
    dynamic, satisfying the static slice bounds is a runtime precondition.

    Each start is either a non-negative constant or an `index` SSA value. A
    dynamic start is stored as `ShapedType::kDynamic` in `starts` and its
    value is the next `dynamic_starts` operand. For such a dimension the
    corresponding `limits` entry is the slice extent counted from a start of
    zero (the actual start is only known at runtime), so the output extent is
    `1 + floor((limit[i] - 1) / stride[i])`. Keeping `0 <= start` and
    `start + (extent - 1) * stride < input extent` at runtime is a precondition
    of the operation. The start is not clamped or checked, and an out-of-range
    start is undefined behavior (it may read outside the tensor).

    For a tensor with rank N, `starts`, `limits`, and `strides` must each be
    arrays of length N. All offsets and sizes must be non-negative, and all
    strides must be positive. For each dimension i the output extent is
    computed as
    1 + floor((limit[i] - 1 - start[i]) / stride[i]) if limit[i] > start[i],
    else 0, and must match the output shape.

    Examples:
    ```mlir
    // Slice rows [1, 3) and cols [2, 5) with unit strides -> shape (2, 3)
    %s = nv_tensor_ir.slice %input starts = [1, 2] limits = [3, 5] strides = [1, 1]
         : tensor<4x6xf32> -> tensor<2x3xf32>

    // Dynamic row start; the slice spans 2 rows and cols [2, 5)
    %t = nv_tensor_ir.slice %input starts = [%i, 2] limits = [2, 5] strides = [1, 1]
         : tensor<4x6xf32> -> tensor<2x3xf32>
    ```
  }];

  let arguments = (ins
    Arg<TensorIR_TensorType, "Input tensor to slice">:$input,
    Variadic<Index>:$dynamic_starts,
    DenseI64ArrayAttr:$starts,
    ConfinedAttr<DenseI64ArrayAttr,
                 [DenseArrayNonNegative<DenseI64ArrayAttr>]>:$limits,
    ConfinedAttr<DenseI64ArrayAttr,
                 [DenseArrayStrictlyPositive<DenseI64ArrayAttr>]>:$strides
  );

  let results = (outs
    Arg<TensorIR_TensorType, "Sliced output tensor">:$output
  );

  let assemblyFormat = [{
    $input `starts` `=` custom<DynamicIndexList>($dynamic_starts, $starts)
    `limits` `=` $limits `strides` `=` $strides attr-dict
    `:` type($input) `->` type($output)
  }];
  let builders = [
    // Builds a slice whose starts are all static.
    OpBuilder<(ins "::mlir::Type":$output, "::mlir::Value":$input,
                   "::llvm::ArrayRef<int64_t>":$starts,
                   "::llvm::ArrayRef<int64_t>":$limits,
                   "::llvm::ArrayRef<int64_t>":$strides)>
  ];
  let extraClassDeclaration = [{
    /// Returns whether any start is an SSA value rather than a constant.
    bool hasDynamicStarts() { return !getDynamicStarts().empty(); }
  }];
  let hasCanonicalizer = 1;
  let hasFolder = 1;
  let hasVerifier = 1;
}

def TensorIR_ConcatenateOp : TensorIR_Op<"concatenate", [
    Pure,
    OpAsmOpInterface,
    SameOperandsAndResultElementType,
    DeclareOpInterfaceMethods<SegmentedOpInterface>
  ]> {
  let summary = "Concatenate tensors along a specified dimension";
  let description = [{
    The concatenate operation combines multiple tensors along a specified dimension.
    All input tensors must have the same element type and the same shape except
    along the concatenation dimension. The result tensor has the same element type
    and shape as the inputs, except the concatenation dimension size is the sum
    of all input tensor sizes along that dimension.

    If every concatenation extent is static, the result concatenation extent
    is their static sum. Otherwise it is dynamic and its runtime extent is the
    sum of the runtime input extents. Every non-concatenation result extent is
    inherited unchanged from the inputs.

    The dimension attribute specifies which dimension to concatenate along, using
    zero-based indexing. For tensors with rank N, the dimension must be in the
    range [0, N-1].

    Examples:
    ```mlir
    // Concatenate along dimension 0 (rows)
    %result = nv_tensor_ir.concatenate %input1, %input2 dimension = 0
              : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<3x3xf32>

    // Concatenate along dimension 1 (columns)
    %result = nv_tensor_ir.concatenate %input1, %input2, %input3 dimension = 1
              : (tensor<2x2xf32>, tensor<2x3xf32>, tensor<2x1xf32>) -> tensor<2x6xf32>
    ```
  }];

  let arguments = (ins
    Variadic<TensorIR_TensorType>:$inputs,
    I64Attr:$dimension
  );

  let results = (outs
    TensorIR_TensorType:$output
  );

  let assemblyFormat =
      "$inputs `dimension` `=` $dimension attr-dict `:` "
      "functional-type(operands, results)";
  let hasCanonicalizer = 1;
  let hasFolder = 1;
  let hasVerifier = 1;
}

def TensorIR_IotaOp : TensorIR_Op<"iota", [
    Pure,
    DynamicDimsOpInterface,
    DeclareOpInterfaceMethods<IterationDomainOpInterface,
                              ["getIndexedLoops", "buildSegments"]>,
    OpAsmOpInterface,
    DeclareOpInterfaceMethods<TileableOpInterface, ["generateTile"]>]> {
  let summary = [{
    Builds a constant literal on device, incrementing by 1 along dimension.
  }];
  let description = [{
    Builds a constant literal on device rather than a potentially large host
    transfer. Creates an array that has specified shape and holds values
    starting at zero and incrementing by one along the specified dimension. For
    floating-point types, the produced array is equivalent to
    ConvertElementType(Iota(...)) where the Iota is of integral type and the
    conversion is to the floating-point type.

    For example, Iota(s32[4, 8], 0) returns
    ```
    [[0, 0, 0, 0, 0, 0, 0, 0 ],
     [1, 1, 1, 1, 1, 1, 1, 1 ],
     [2, 2, 2, 2, 2, 2, 2, 2 ],
     [3, 3, 3, 3, 3, 3, 3, 3 ]]
    ```
    Iota(s32[4, 8], 1) returns
    ```
    [[0, 1, 2, 3, 4, 5, 6, 7 ],
     [0, 1, 2, 3, 4, 5, 6, 7 ],
     [0, 1, 2, 3, 4, 5, 6, 7 ],
     [0, 1, 2, 3, 4, 5, 6, 7 ]]
    ```

    `dynamic_dims` supplies one index scalar for every dynamic result
    dimension, in dimension order.
  }];

  let arguments = (ins I64Attr:$dimension, Variadic<Index>:$dynamic_sizes);
  let results = (outs TensorIR_TensorType:$output);

  let assemblyFormat = [{
    `dimension` `=` $dimension
    (`dynamic_dims` `(` $dynamic_sizes^ `)`)?
    attr-dict `:` type($output)
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    /// Uses operation name as the base for SSA result value names in the
    /// printed textual IR.
    void getAsmResultNames(function_ref<void(Value, StringRef)> setNameFn) {
      setNameFn(
        getResult(),
        "iota_" + std::to_string(static_cast<int64_t>(getDimension())));
    }
  }];
}

//===----------------------------------------------------------------------===//
// BitcastOp
//===----------------------------------------------------------------------===//

def TensorIR_BitcastOp : TensorIR_Op<"bitcast", [
    Pure,
    OpAsmOpInterface,
    AllShapesMatch<["src", "result"]>
  ]> {
  let summary = "Reinterpret the bits of each element as another type";
  let description = [{
    Reinterprets the bits of every element of `src` as an element of the
    element type of `result`, which has the same shape. The element types have
    the same bit width, and every bit is preserved: there is no rounding or
    value conversion, and the payloads of NaNs are kept. Use `convert` to
    change the value instead.

    Floating-point and integer types, including integers of the other
    signedness, can be mixed, as long as their bit widths are equal.

    Examples:
    ```mlir
    // The bits of a float, as an unsigned integer.
    %bits = nv_tensor_ir.bitcast %x : tensor<1024x16xf32> -> tensor<1024x16xui32>

    // And back.
    %y = nv_tensor_ir.bitcast %bits : tensor<1024x16xui32> -> tensor<1024x16xf32>
    ```
  }];

  let arguments = (ins
    Arg<TensorIR_TensorType, "Tensor whose bits are reinterpreted">:$src
  );
  let results = (outs
    Arg<TensorIR_TensorType, "Tensor with the same bits and shape">:$result
  );

  let assemblyFormat = [{
    $src attr-dict `:` type($src) `->` type($result)
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    /// Uses operation name as the base for SSA result value names in the
    /// printed textual IR.
    void getAsmResultNames(function_ref<void(Value, StringRef)> setNameFn) {
      setNameFn(getResult(), getOperation()->getName().stripDialect());
    }
  }];
}

//===----------------------------------------------------------------------===//
// ToIndexOp
//===----------------------------------------------------------------------===//

def TensorIR_ToIndexOp : TensorIR_Op<"to_index", [
    Pure,
    OpAsmOpInterface
  ]> {
  let summary = "Convert the single element of an integer tensor to an index";
  let description = [{
    Returns the only element of `src` as an `index` scalar. `src` has any rank,
    including 0, and every extent is the static extent 1. Its element type is
    a signed or unsigned integer type.

    The element is converted by value, as `arith.index_cast` does for a signed
    type and `arith.index_castui` does for an unsigned type: a signed element
    is sign-extended or truncated, and an unsigned element is zero-extended or
    truncated. The result is the value of the element if `index` can represent
    it.

    Use it to pass a value that was computed as a tensor to an operation that
    takes `index` operands, such as the starts of `slice`.

    Examples:
    ```mlir
    %row = nv_tensor_ir.to_index %position : tensor<si32>
    %rows = nv_tensor_ir.slice %table starts = [%row, 0] limits = [2, 128]
            strides = [1, 1] : tensor<8x128xf32> -> tensor<2x128xf32>

    // Any rank is allowed, as long as there is a single element.
    %n = nv_tensor_ir.to_index %count : tensor<1x1xui64>
    ```
  }];

  let arguments = (ins
    Arg<TensorIR_SingleElementIntTensor, "Tensor with a single element">:$src
  );
  let results = (outs Index:$result);

  let assemblyFormat = [{
    $src attr-dict `:` type($src)
  }];
  let hasCanonicalizer = 1;
  let extraClassDeclaration = [{
    /// Suggests "index" as the SSA result name in printed textual IR.
    void getAsmResultNames(function_ref<void(Value, StringRef)> setNameFn) {
      setNameFn(getResult(), "index");
    }
  }];
}

//===----------------------------------------------------------------------===//
// FromIndexOp
//===----------------------------------------------------------------------===//

def TensorIR_FromIndexOp : TensorIR_Op<"from_index", [
    Pure,
    OpAsmOpInterface,
    DeclareOpInterfaceMethods<IterationDomainOpInterface, ["buildSegments"]>,
    DeclareOpInterfaceMethods<TileableOpInterface, ["generateTile"]>
  ]> {
  let summary = "Convert an index scalar to a single-element integer tensor";
  let description = [{
    Creates a single-element integer tensor whose only element is `input`,
    converted by value as `arith.index_cast` does for a signed result element
    type and `arith.index_castui` does for an unsigned result element type.
    The result has any static rank, including 0, with every extent equal to 1,
    and a signed or unsigned integer element type.

    Use it as the inverse of `to_index`, for example to materialize a dynamic
    dimension queried via `dim` into a rank-0 or unit-shaped integer tensor.

    Examples:
    ```mlir
    %t = nv_tensor_ir.from_index %row : tensor<si32>
    %n = nv_tensor_ir.from_index %count : tensor<1x1xui64>
    ```
  }];

  let arguments = (ins
    Arg<Index, "Index scalar to convert">:$input
  );
  let results = (outs
    Res<TensorIR_SingleElementIntTensor,
        "Single-element integer tensor">:$result
  );

  let assemblyFormat = [{
    $input attr-dict `:` type($result)
  }];
  let hasCanonicalizer = 1;
  let extraClassDeclaration = [{
    /// Suggests "from_index" as the SSA result name in printed textual IR.
    void getAsmResultNames(function_ref<void(Value, StringRef)> setNameFn) {
      setNameFn(getResult(), "from_index");
    }
  }];
}

//===----------------------------------------------------------------------===//
// UpdateSliceOp
//===----------------------------------------------------------------------===//

def TensorIR_UpdateSliceOp : TensorIR_Op<"update_slice", [
    Pure,
    OpAsmOpInterface,
    AllTypesMatch<["dest", "result"]>,
    AllElementTypesMatch<["dest", "update"]>,
    AllRanksMatch<["dest", "update"]>
  ]> {
  let summary = "Write a tensor into a window of another tensor";
  let description = [{
    Returns a copy of `dest` in which the window that starts at `starts` and
    has the shape of `update` is replaced by `update`:

    ```text
    result[starts + w] = update[w]    for every position w of update
    result[i] = dest[i]               for every position i outside the window
    ```

    This operation inverts `slice` with unit strides.

    `starts` is given as for `slice`. Each start is either a non-negative
    constant or an `index` SSA value. A dynamic start is stored as
    `ShapedType::kDynamic` in `starts`, and its value is the next
    `dynamic_starts` operand. `starts` has one entry per dimension. In every
    dimension, the extent of `update` must not exceed the extent of `dest`;
    this is checked statically when both extents are static and is a runtime
    precondition when either extent is dynamic.

    A window that does not lie fully inside `dest` is clamped, as for
    `dynamic_update_slice` of StableHLO: each start is interpreted as a signed
    `index` value and moved the least amount that makes the window fit, so a
    negative start becomes 0 and a start that is too large becomes the extent
    of `dest` minus the extent of `update`. The window is always written.

    Examples:
    ```mlir
    // Write a 2x3 window at row 1, column 2.
    %0 = nv_tensor_ir.update_slice %dest, %update starts = [1, 2]
         : tensor<4x6xf32>, tensor<2x3xf32> -> tensor<4x6xf32>

    // Write at a dynamic row. A row above 2 is clamped to 2.
    %1 = nv_tensor_ir.update_slice %dest, %update starts = [%row, 0]
         : tensor<4x6xf32>, tensor<2x6xf32> -> tensor<4x6xf32>
    ```
  }];

  let arguments = (ins
    Arg<TensorIR_TensorType, "Tensor to write into">:$dest,
    Arg<TensorIR_TensorType, "Values of the window">:$update,
    Variadic<Index>:$dynamic_starts,
    DenseI64ArrayAttr:$starts
  );
  let results = (outs
    Arg<TensorIR_TensorType, "Tensor with the window written">:$result
  );

  let assemblyFormat = [{
    $dest `,` $update `starts` `=`
    custom<DynamicIndexList>($dynamic_starts, $starts) attr-dict
    `:` type($dest) `,` type($update) `->` type($result)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Value":$dest, "::mlir::Value":$update,
                   "::llvm::ArrayRef<::mlir::OpFoldResult>":$starts)>,
    OpBuilder<(ins "::mlir::Value":$dest, "::mlir::Value":$update,
                   "::llvm::ArrayRef<int64_t>":$starts)>
  ];
  let hasCanonicalizer = 1;
  let hasFolder = 1;
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    /// Returns whether any start is an SSA value rather than a constant.
    bool hasDynamicStarts() { return !getDynamicStarts().empty(); }

    /// Returns the per-dimension starts as attributes (static) or values
    /// (dynamic).
    SmallVector<OpFoldResult> getMixedStarts();

    /// Uses operation name as the base for SSA result value names in the
    /// printed textual IR.
    void getAsmResultNames(function_ref<void(Value, StringRef)> setNameFn) {
      setNameFn(getResult(), getOperation()->getName().stripDialect());
    }
  }];
}

//===----------------------------------------------------------------------===//
// GatherOp
//===----------------------------------------------------------------------===//

def TensorIR_GatherOp : TensorIR_Op<"gather", [
    Pure,
    OpAsmOpInterface,
    AllElementTypesMatch<["src", "result"]>
  ]> {
  let summary = "Gather windows of a tensor at computed starts";
  let description = [{
    Reads windows of `src` whose starts are given by `indices`, and returns
    them one after another.

    The leading `batch_dims` dimensions (B, 0 by default) are batch
    dimensions, shared by `src`, `indices` and `result`: the windows of batch
    `b` are read from batch `b` of `src`. For a rank-r `src`, `indices` is a
    tensor of integers of rank B + 2 whose last two dimensions are the number
    N of windows and the number K of start components. `dims` lists K distinct
    non-batch dimensions of `src`. `result` has rank r + 1: the batch
    dimensions, the windows, then the window extents `w_B, ..., w_r-1`, one
    per non-batch dimension of `src`. Then

    ```text
    start[d] = indices[b, n, k]    if d == dims[k]
             = 0                   for a non-batch d not in dims
    result[b, n, w_B, ..., w_r-1] = src[b, start[B] + w_B, ..., start[r-1] + w_r-1]
    ```

    The same start may occur several times, and windows may overlap. A single
    element along an indexed dimension is a window of extent 1; use `reshape`
    to drop it, and to gather with indices of another rank.

    A window is out of bounds when a start along a dimension `d` in `dims` is
    outside `[0, S_d - w_d]`, for the extent `S_d` of `src`: the window does
    not lie fully inside `src`. Negative starts are out of bounds and are not
    wrapped around. `mode` selects what happens then:
    * `clamp` (the default): each start is moved the least amount that makes
      the window fit, as for `gather` of StableHLO;
    * `zero_fill`: the whole window is zero (not valid for `f8E8M0FNU`, which
      cannot represent zero);
    * `unchecked`: the behavior is undefined.

    K is static. A batch extent of `result` is the extent of `src` and of
    `indices` in that dimension, and the number of windows is that of
    `indices`: static and equal, or all dynamic. A window extent is static
    and at most the extent of `src`, or dynamic when the window covers a
    dynamic dimension of `src` that is not in `dims`. No operand carries the
    dynamic extents. A static window extent above a dynamic extent of `src`
    is undefined behavior.

    Examples:
    ```mlir
    // Pick 64 rows of a table.
    %rows = nv_tensor_ir.gather %table[%idx] dims = [0]
            : tensor<8192x128xf32>, tensor<64x1xsi32> -> tensor<64x1x128xf32>

    // Pick columns, producing zeros for starts that are out of bounds.
    %cols = nv_tensor_ir.gather %table[%idx] dims = [1] mode = zero_fill
            : tensor<8x128xf32>, tensor<?x1xsi64> -> tensor<?x8x1xf32>

    // Read 4x16 windows at two-component starts.
    %tiles = nv_tensor_ir.gather %image[%corners] dims = [0, 1]
             : tensor<64x64xf16>, tensor<10x2xsi32> -> tensor<10x4x16xf16>

    // Pick 8 rows of each batch of a table.
    %picked = nv_tensor_ir.gather %table[%idx] dims = [1] batch_dims = 1
              : tensor<4x100x32xf32>, tensor<4x8x1xsi32> -> tensor<4x8x1x32xf32>
    ```
  }];

  let arguments = (ins
    Arg<TensorIR_TensorType, "Tensor to gather from">:$src,
    Arg<TensorIR_IntTensor, "Start of each window">:$indices,
    DenseI64ArrayAttr:$dims,
    DefaultValuedAttr<ConfinedAttr<I64Attr, [IntNonNegative]>, "0">:$batch_dims,
    DefaultValuedAttr<GatherMode, "GatherMode::Clamp">:$mode
  );
  let results = (outs
    Arg<TensorIR_TensorType, "Gathered windows">:$result
  );

  let assemblyFormat = [{
    $src `[` $indices `]` `dims` `=` $dims
    (`batch_dims` `=` $batch_dims^)? (`mode` `=` $mode^)? attr-dict
    `:` type($src) `,` type($indices) `->` type($result)
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    /// Uses operation name as the base for SSA result value names in the
    /// printed textual IR.
    void getAsmResultNames(function_ref<void(Value, StringRef)> setNameFn) {
      setNameFn(getResult(), getOperation()->getName().stripDialect());
    }
  }];
}

//===----------------------------------------------------------------------===//
// ScatterOp
//===----------------------------------------------------------------------===//

def TensorIR_ScatterOp : TensorIR_Op<"scatter", [
    Pure,
    OpAsmOpInterface,
    AttrSizedOperandSegments
  ]> {
  let summary = "Write windows of updates into tensors";
  let description = [{
    Returns copies of the tensors `dests` in which windows are written or
    combined with the values of `updates`. There are N >= 1 destinations and
    as many updates; `updates[i]` is written into `dests[i]`, and `result[i]`
    has the type of `dests[i]`. All destinations have one shape, all updates
    have one shape, and `updates[i]` has the element type of `dests[i]`.

    The leading `batch_dims` dimensions (B, 0 by default) of a rank-r
    destination are batch dimensions, shared by the destinations, `indices`
    and `updates`: the windows of batch `b` are written into batch `b` of the
    destinations. `indices` is a tensor of integers of rank B + 2 whose last
    two dimensions are the number W of windows and the number K of start
    components. `dims` lists K distinct non-batch dimensions of the
    destination. Each update has rank r + 1: the batch dimensions, the
    windows, then the window extents `w_B, ..., w_r-1`, one per non-batch
    dimension of the destination. Then

    ```text
    start[d] = indices[b, n, k]    if d == dims[k]
             = 0                   for a non-batch d not in dims
    (result[0][b, start + w], ..., result[N-1][b, start + w]) =
        combine((result[0][b, start + w], ..., result[N-1][b, start + w]),
                (updates[0][b, n, w], ..., updates[N-1][b, n, w]))
    ```

    for every batch `b`, window `n` and position `w` in the window, where
    `result` starts as `dests`. Each element is combined with the windows that
    cover it one after another, in an unspecified order.

    `combiner` selects `combine`:
    * `replace` (the default): the updates replace the values;
    * `add`: each update is added to its value;
    * `mul`: each value is multiplied by its update;
    * `min`, `max`: each value becomes the smaller or larger of itself and its
      update, as `min` and `max` compute them, so a NaN propagates;
    * `custom`: the `body` region computes the new values. It takes the N
      current values, then the N updates, and yields the N new values, each
      of the element type of its destination, with signed and unsigned integer
      types as signless integers. The region is present exactly for `custom`,
      and its operations have no memory effects.
      When windows overlap and the result depends on the order in which they
      are combined, it is the result of one of the orders.

    `mode` selects what happens when a window whose extents fit within the
    destination has an out-of-bounds start (so the window does not lie fully
    inside the destination). A negative start is out of bounds, and starts are
    not wrapped around. The decision is made once per window, for all N
    destinations.
    * `skip` (the default): the window is not written at all;
    * `clamp`: each start is moved the least amount that makes the window fit;
    * `unchecked`: the behavior is undefined.

    The `unique` unit attribute promises that no two windows of a batch
    overlap, in bounds. Without it, two windows with `replace` leave one of the
    written values in the elements they share, and which one is unspecified.
    With `add`, `mul`, `min` and `max` all the updates are combined, in an
    unspecified order.

    K is at least 1: a scatter without indexed dimensions writes every window
    at the origin, which is `update_slice` for `replace`. A batch extent of the
    updates is the extent of the destinations and of `indices` in that
    dimension, and the number of windows is that of `indices`. Every window
    extent is at most the extent of the destinations in that dimension if
    both are static; a window extent exceeding the runtime extent of the
    destinations is undefined behavior regardless of `mode` (including `skip`).
    Index types are TensorIR integer types; element types are not promoted.

    Examples:
    ```mlir
    // Write four windows of 2x32768x128 at dynamic positions of a cache.
    %cache2 = nv_tensor_ir.scatter %cache[%starts], %new dims = [0, 1, 2, 3]
              unique
              : tensor<4x2x32784x128xbf16>, tensor<4x4xsi32>,
                tensor<4x1x2x32768x128xbf16> -> tensor<4x2x32784x128xbf16>

    // Accumulate rows into a table.
    %acc = nv_tensor_ir.scatter %table[%rows], %grads dims = [0]
           combiner = add
           : tensor<32000x2560xf32>, tensor<32768x1xsi32>,
             tensor<32768x1x2560xf32> -> tensor<32000x2560xf32>

    // Write 8 rows into each batch of a table.
    %rows = nv_tensor_ir.scatter %table[%idx], %new dims = [1] batch_dims = 1
            : tensor<4x100x32xf32>, tensor<4x8x1xsi32>, tensor<4x8x1x32xf32>
              -> tensor<4x100x32xf32>

    // Keep the largest value written to each element, and its source.
    %max:2 = nv_tensor_ir.scatter (%vals, %ids)[%idx], (%new_vals, %new_ids)
             dims = [0] combiner = custom
             (%val: f32, %id: i32, %new_val: f32, %new_id: i32) {
               %greater = arith.cmpf ogt, %new_val, %val : f32
               %max_val = arith.select %greater, %new_val, %val : f32
               %max_id = arith.select %greater, %new_id, %id : i32
               nv_tensor_ir.yield %max_val, %max_id : f32, i32
             }
             : (tensor<100xf32>, tensor<100xsi32>), tensor<16x1xsi32>,
               (tensor<16x1xf32>, tensor<16x1xsi32>)
               -> (tensor<100xf32>, tensor<100xsi32>)
    ```
  }];

  let arguments = (ins
    Arg<Variadic<TensorIR_TensorType>, "Tensors to write into">:$dests,
    Arg<TensorIR_IntTensor, "Start of each window">:$indices,
    Arg<Variadic<TensorIR_TensorType>, "Values of the windows">:$updates,
    DenseI64ArrayAttr:$dims,
    DefaultValuedAttr<ConfinedAttr<I64Attr, [IntNonNegative]>, "0">:$batch_dims,
    DefaultValuedAttr<ScatterCombiner, "ScatterCombiner::Replace">:$combiner,
    DefaultValuedAttr<ScatterMode, "ScatterMode::Skip">:$mode,
    UnitAttr:$unique
  );
  let regions = (region MaxSizedRegion<1>:$body);
  let results = (outs
    Res<Variadic<TensorIR_TensorType>, "Tensors with the windows written">:$results
  );

  let assemblyFormat = [{
    custom<ScatterOperands>($dests) `[` $indices `]` `,`
    custom<ScatterOperands>($updates) `dims` `=` $dims
    (`batch_dims` `=` $batch_dims^)? (`combiner` `=` $combiner^)?
    (`mode` `=` $mode^)? (`unique` $unique^)? (custom<ScatterBody>($body)^)?
    attr-dict `:` custom<ScatterTypes>(type($dests)) `,` type($indices) `,`
    custom<ScatterTypes>(type($updates)) `->` custom<ScatterTypes>(type($results))
  }];
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
  let extraClassDeclaration = [{
    /// Returns the number N of destinations, updates and results.
    unsigned getNumDests() { return getDests().size(); }

    /// Uses operation name as the base for SSA result value names in the
    /// printed textual IR.
    void getAsmResultNames(function_ref<void(Value, StringRef)> setNameFn) {
      if (!getResults().empty()) {
        setNameFn(getResults().front(), getOperation()->getName().stripDialect());
      }
    }
  }];
}

include "tensor_ir/Dialect/CodegenOps.td"

#endif // TENSORIR_DIALECT_TENSOROPS_TD
