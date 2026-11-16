// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Transform/TranslateToArtifact.h"

#include "mlir/IR/BuiltinTypes.h"

using namespace mlir;

std::optional<::tensor_ir::rt::ElementType>
nv_tensor_ir::toRuntimeElementType(Type type) {
  if (isa<IndexType>(type)) {
    return ::tensor_ir::rt::ElementType::SI64;
  }
  if (auto integer = dyn_cast<IntegerType>(type);
      integer && integer.isSignless() && integer.getWidth() != 1) {
    type = IntegerType::get(type.getContext(), integer.getWidth(),
                            IntegerType::Signed);
  }
  if (type.isSignlessInteger(1)) {
    return ::tensor_ir::rt::ElementType::Bool;
  }
  if (type.isSignedInteger(8)) {
    return ::tensor_ir::rt::ElementType::SI8;
  }
  if (type.isSignedInteger(16)) {
    return ::tensor_ir::rt::ElementType::SI16;
  }
  if (type.isSignedInteger(32)) {
    return ::tensor_ir::rt::ElementType::SI32;
  }
  if (type.isSignedInteger(64)) {
    return ::tensor_ir::rt::ElementType::SI64;
  }
  if (type.isUnsignedInteger(8)) {
    return ::tensor_ir::rt::ElementType::UI8;
  }
  if (type.isUnsignedInteger(16)) {
    return ::tensor_ir::rt::ElementType::UI16;
  }
  if (type.isUnsignedInteger(32)) {
    return ::tensor_ir::rt::ElementType::UI32;
  }
  if (type.isUnsignedInteger(64)) {
    return ::tensor_ir::rt::ElementType::UI64;
  }
  if (type.isF16()) {
    return ::tensor_ir::rt::ElementType::F16;
  }
  if (type.isBF16()) {
    return ::tensor_ir::rt::ElementType::BF16;
  }
  if (type.isF32()) {
    return ::tensor_ir::rt::ElementType::F32;
  }
  if (type.isF64()) {
    return ::tensor_ir::rt::ElementType::F64;
  }
  if (type.isF8E4M3FN()) {
    return ::tensor_ir::rt::ElementType::F8E4M3FN;
  }
  if (type.isF8E5M2()) {
    return ::tensor_ir::rt::ElementType::F8E5M2;
  }
  if (isa<Float8E8M0FNUType>(type)) {
    return ::tensor_ir::rt::ElementType::F8E8M0FNU;
  }
  if (isa<Float4E2M1FNType>(type)) {
    return ::tensor_ir::rt::ElementType::F4E2M1FN;
  }
  return std::nullopt;
}
