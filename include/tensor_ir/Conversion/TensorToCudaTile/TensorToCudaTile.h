// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_CONVERSION_TENSORTOCUDATILE_TENSORTOCUDATILE_H
#define TENSOR_IR_CONVERSION_TENSORTOCUDATILE_TENSORTOCUDATILE_H

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Options/Options.h"

#include "mlir/Pass/Pass.h" // IWYU pragma: keep

namespace mlir::nv_tensor_ir {

#define GEN_PASS_DECL
#define GEN_PASS_REGISTRATION
#include "tensor_ir/Conversion/TensorToCudaTile/Passes.h.inc"

/// Temporary module-level attribute used to surface tile sizes resolved by the
/// `affine_map` strategy of TensorToCudaTileConversionPass after it erases the
/// GraphOp.
inline constexpr const char *kResolvedTileSizeAttrName =
    "tensor_ir.resolved_tile_size";

} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_CONVERSION_TENSORTOCUDATILE_TENSORTOCUDATILE_H
