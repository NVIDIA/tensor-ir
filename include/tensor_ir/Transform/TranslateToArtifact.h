// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Translations from MLIR to the data a TensorIRArtifact carries.

#ifndef TENSOR_IR_TRANSFORM_TRANSLATE_TO_ARTIFACT_H
#define TENSOR_IR_TRANSFORM_TRANSLATE_TO_ARTIFACT_H

#include "tensor_ir/Artifact/KernelMetadata.h"

#include "mlir/IR/Types.h"

#include <optional>

namespace mlir::nv_tensor_ir {

/// Maps an MLIR type to the runtime ElementType enum, or nullopt if it
/// doesn't match one of the recognized dtypes. `index` maps to SI64, and
/// signless integers wider than one bit map to their signed type.
std::optional<::tensor_ir::rt::ElementType> toRuntimeElementType(Type type);

} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_TRANSFORM_TRANSLATE_TO_ARTIFACT_H
