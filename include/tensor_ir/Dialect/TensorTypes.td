// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSORIR_DIALECT_TENSORTYPES_TD
#define TENSORIR_DIALECT_TENSORTYPES_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinTypeInterfaces.td"
include "mlir/IR/CommonAttrConstraints.td"

include "tensor_ir/Dialect/TensorDialect.td"
include "tensor_ir/Dialect/TensorEnums.td"
include "tensor_ir/Dialect/TensorAttrs.td"

//===----------------------------------------------------------------------===//
// TensorIR container types
//===----------------------------------------------------------------------===//

class TensorIR_TypeDef<string name, string _mnemonic, list<Trait> traits = []>
    : TypeDef<TensorIR_Dialect, name, traits> {
  let mnemonic = _mnemonic;
}

// Floating-point Type
def TensorIR_Float
    : Type<CPred<"::llvm::isa<::mlir::FloatType>($_self)">, "floating-point">;

class TensorIR_TensorTypeOf<list<Type> dtypes>
    : RankedTensorOf<
          dtypes, [CPred<"::mlir::nv_tensor_ir::isTensorType($_self)">],
          "TensorIR-compatible ranked tensor"> {
  string cppClassName = "::mlir::RankedTensorType";
}

def TensorIR_FloatTensor : TensorIR_TensorTypeOf<[TensorIR_Float]>;
def TensorIR_BaseFloatTensor : TensorIR_TensorTypeOf<[F16, BF16, F32, F64]>;
def TensorIR_FloatTensorLike : AnyTypeOf<[TensorIR_Float, TensorIR_FloatTensor]>;

// Floating-point types with a compute type; see "Numerics" in the dialect
// description. Other floating-point types are storage formats that only data
// movement, conversion, and matmul accept.
def TensorIR_ArithmeticFloat
    : Type<CPred<"::mlir::nv_tensor_ir::isArithmeticFloatType($_self)">,
           "f16, bf16, f32, f64, f8E4M3FN, or f8E5M2">;


// Boolean Type (I1)
def TensorIR_BoolTensor : TensorIR_TensorTypeOf<[I1]>;
def TensorIR_BoolTensorLike : AnyTypeOf<[I1, TensorIR_BoolTensor]>;

// Integer Type
def TensorIR_Int : AnyTypeOf<[SI8, SI16, SI32, SI64, UI8, UI16, UI32, UI64], "integer">;
def TensorIR_IntTensor : TensorIR_TensorTypeOf<[TensorIR_Int]>;
def TensorIR_SingleElementIntTensor
    : ConfinedType<
          TensorIR_IntTensor,
          [CPred<"::llvm::all_of("
                 "::llvm::cast<::mlir::RankedTensorType>($_self).getShape(), "
                 "[](int64_t extent) { return extent == 1; })">],
          "TensorIR integer tensor with a single element">;
def TensorIR_IntTensorLike : AnyTypeOf<[TensorIR_Int, TensorIR_IntTensor]>;

def TensorIR_IntOrBoolTensor : TensorIR_TensorTypeOf<[I1, TensorIR_Int]>;

def TensorIR_UnsignedInt : AnyTypeOf<[UI8, UI16, UI32, UI64], "unsigned integer">;
def TensorIR_UnsignedIntTensor : TensorIR_TensorTypeOf<[I1, TensorIR_UnsignedInt]>;

def TensorIR_TensorElementType : AnyTypeOf<[TensorIR_Float, I1, TensorIR_Int]>;
def TensorIR_TensorType : TensorIR_TensorTypeOf<[TensorIR_TensorElementType]>;
def TensorIR_ArithmeticTensor
    : TensorIR_TensorTypeOf<[TensorIR_ArithmeticFloat, I1, TensorIR_Int]>;
def TensorIR_TensorLike : AnyTypeOf<[TensorIR_FloatTensorLike, TensorIR_BoolTensorLike, TensorIR_IntTensorLike]>;

// Only graph transport accepts collections. Do not extend TensorIR_TensorType:
// dense arithmetic must keep rejecting grouped operands in internal builds.
def TensorIR_GraphResultType : AnyTypeOf<[TensorIR_TensorType
    ]>;

// 32b Integer Type
def TensorIR_SignedInt32Tensor  : TensorIR_TensorTypeOf<[SI32]>;
def TensorIR_UnsignedInt32Tensor  : TensorIR_TensorTypeOf<[UI32]>;

// 64b Integer Type
def TensorIR_SignedInt64Tensor  : TensorIR_TensorTypeOf<[SI64]>;
def TensorIR_UnsignedInt64Tensor  : TensorIR_TensorTypeOf<[UI64]>;
#endif  // TENSORIR_DIALECT_TENSORTYPES_TD
