// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSORIR_DIALECT_TENSOROPSBASE_TD
#define TENSORIR_DIALECT_TENSOROPSBASE_TD

include "tensor_ir/Dialect/TensorDialect.td"
include "tensor_ir/Dialect/TensorTypes.td"
include "tensor_ir/Dialect/TensorAttrs.td"
include "tensor_ir/Dialect/TensorInterfaces.td"

include "mlir/Dialect/GPU/IR/GPUBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/RegionKindInterface.td"

/// Common TensorIR operation bases.
class TensorIR_Op<string mnemonic, list<Trait> traits = []>
    : Op<TensorIR_Dialect, mnemonic, traits> {}

/// Floating-point instances of the operation evaluate in the compute type of
/// their element type and round once to the result type. See "Numerics" in
/// the dialect description.
def TensorIR_EvaluatesInComputeType
    : NativeOpTrait<"EvaluatesInComputeType"> {
  let cppNamespace = "::mlir::OpTrait::nv_tensor_ir";
}

/// SymbolTraits for operations implementing SymbolOpInterface.
/// Older LLVM still provides these accessors through SymbolOpInterface defaults.
/// NOTE: This can be simplified when all supported LLVM versions have incorporated
/// change https://github.com/llvm/llvm-project/commit/979b72237338.
defvar TensorIR_SymbolTraits = !if(!exists<Trait>("SymbolName"),
    [!cast<Trait>("SymbolName"), !cast<Trait>("SymbolVisibility")], []<Trait>);

class TensorIR_PureTensorOpBase<string mnemonic, list<Trait> traits = []>
    : TensorIR_Op<
          mnemonic,
          !listconcat([IterationSpaceInfoInterface, Pure, OpAsmOpInterface,
                       LayoutPropInterface], traits)> {
  let results = (outs TensorIR_TensorType:$output);
  let extraClassDeclaration = [{
    /// Uses operation name as the base for SSA result value names in the
    /// printed textual IR.
    void getAsmResultNames(function_ref<void(Value, StringRef)> setNameFn) {
      setNameFn(getResult(), getOperation()->getName().stripDialect());
    }
  }];
}

/// All-parallel iteration domain with identity indexing maps over the operands
/// and results, as of a pointwise operation.
def TensorIR_PointwiseIterationDomain : NativeOpTrait<"PointwiseIterationDomain"> {
  let cppNamespace = "::mlir::nv_tensor_ir";
}

/// Elementwise operations on ranked tensor operands and results.
class TensorIR_PointWiseOpBase<string mnemonic, list<Trait> traits = []>
    : TensorIR_PureTensorOpBase<
          mnemonic,
          !listconcat([Elementwise, IterationDomainOpInterface], traits,
                      [TensorIR_PointwiseIterationDomain])>;

class TensorIR_PointWiseOpUnary<string mnemonic, list<Trait> traits = [],
                                  Type inputType = TensorIR_TensorType,
                                  list<Trait> typeTraits = [SameOperandsAndResultType]>
    : TensorIR_PointWiseOpBase<
          mnemonic,
          !listconcat(typeTraits, [ElementwiseMappable], traits)> {
  let summary = "Perform " # mnemonic # " operation pointwise on a tensor";
  let description = [{
    This operation takes one tensor and returns a new tensor of the same
    shape.

    TODO: Document each operation.
    - the signedness aspect of division
    - Invalid value behavior for pow or mod
    - Overflow behavior.
    - NaN propagation, infinity handling?
  }];
  let arguments = (ins
    Arg<inputType, "Input tensor of the operation">:$input
  );
  let assemblyFormat = "$input attr-dict `:` type($output)";
}

/// Unary elementwise arithmetic.
class TensorIR_ArithmeticOpUnary<string mnemonic, list<Trait> traits = [],
                                 Type inputType = TensorIR_ArithmeticTensor>
    : TensorIR_PointWiseOpUnary<mnemonic, traits, inputType>;

/// Binary elementwise arithmetic.
class TensorIR_PointWiseOpBinary<string mnemonic, list<Trait> traits = []>
    : TensorIR_PointWiseOpBase<
          mnemonic,
          !listconcat([SameOperandsAndResultType, ElementwiseMappable], traits)> {
  let summary = "Perform " # mnemonic # " operation pointwise on two tensors";
  let description = [{
    This operation takes two tensors of the same shape and returns a new
    tensor of the same shape as the inputs.

    TODO: Document each operation.
    - the signedness aspect of division
    - Invalid value behavior for pow or mod
    - Overflow behavior.
    - NaN propagation, infinity handling?
  }];
  let arguments = (ins
    Arg<TensorIR_ArithmeticTensor, "Left-hand side tensor of the operation">:$lhs,
    Arg<TensorIR_ArithmeticTensor, "Right-hand side tensor of the operation">:$rhs
  );
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($output)";
}

// Base class for integer-only binary pointwise operations.
class TensorIR_PointWiseIntegerOpBinary<string mnemonic,
                                        list<Trait> traits = []> :
    TensorIR_PointWiseOpBase<mnemonic,
        !listconcat([SameOperandsAndResultType, ElementwiseMappable], traits)> {
  let summary = "Perform " # mnemonic # " pointwise on integer tensors";
  let arguments = (ins
    Arg<TensorIR_IntOrBoolTensor, "Left-hand side integer tensor">:$lhs,
    Arg<TensorIR_IntOrBoolTensor, "Right-hand side integer tensor">:$rhs
  );
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($output)";
}

class TensorIR_ActivationFwdWithBetaOp<
    string mnemonic, list<Trait> traits = [ResultsAreFloatLike]>
    : TensorIR_PointWiseOpBase<
          mnemonic, !listconcat([SameOperandsAndResultType], traits)> {
  let summary = "Perform " # mnemonic # " op.";
  let description = [{
    This operation takes a tensor and returns a new tensor of the same
    shape. The beta parameter controls the shape of the activation function.
    The activation evaluates in the compute type of `x`, including `beta`.
  }];
  let arguments = (ins
    TensorIR_ArithmeticTensor:$x,
    TensorIR_FloatAttr:$beta
  );
  let assemblyFormat =
      " `<` `beta` `=` $beta `>` $x attr-dict `:` type($output)";
}

class TensorIR_ActivationBwdWithBetaOp<
    string mnemonic, list<Trait> traits = [ResultsAreFloatLike]>
    : TensorIR_PointWiseOpBase<
          mnemonic, !listconcat([SameOperandsAndResultType], traits)> {
  let summary = "Perform " # mnemonic # " op.";
  let description = [{
    This operation takes two tensors and returns a new tensor of the same
    shape as the inputs. The 'x' and 'dL_by_dy' tensors must have the same type.
    The 'beta' parameter controls the shape of the activation function. The
    gradient evaluates in the compute type of `x`, including `beta`.

    Computes the gradient of the corresponding forward activation function
    with respect to the input, scaled by the upstream gradient dL_by_dy.
  }];
  let arguments = (ins
    TensorIR_ArithmeticTensor:$x,
    TensorIR_ArithmeticTensor:$dL_by_dy,
    TensorIR_FloatAttr:$beta
  );
  let assemblyFormat =
      " `<` `beta` `=` $beta `>` $x `,` $dL_by_dy attr-dict `:` "
      "type($output) ";
}

#endif // TENSORIR_DIALECT_TENSOROPSBASE_TD
