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

/// Returns the element type that CUDA Tile conversion requires for the
/// elementwise or built-in reduction `op`: `getEvaluationElementType`, widened
/// to f32 for f16 and bf16 erf and approximate exp, which CUDA Tile supports
/// only in f32. `tir-expand-ops` materializes this type.
Type getCudaTileEvaluationType(Operation *op);

namespace tensor_to_cuda_tile {

/// Validate source-visible CUDA Tile dtype, target, bytecode, and strategy
/// constraints before graph analysis constructs backend types.
LogicalResult validateCudaTileTypes(GraphOp graph,
                                    const CompilerInvocation &options);

/// Validate the concrete tile and partition shapes selected by analyzed
/// AffineMap graphs. The graph must already carry iteration-space metadata.
LogicalResult validateAffineMapTileShapes(GraphOp graph,
                                          const CompilerInvocation &options);

} // namespace tensor_to_cuda_tile

} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_CONVERSION_TENSORTOCUDATILE_TENSORTOCUDATILE_H
