// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// TensorToCudaTile conversion pass definitions

#ifndef TENSOR_IR_CONVERSION_TENSORTOCUDATILE_PASSES
#define TENSOR_IR_CONVERSION_TENSORTOCUDATILE_PASSES

include "mlir/Pass/PassBase.td"
include "tensor_ir/Options/Enums.td"

def CudaTileTypePreflightPass
    : Pass<"cuda-tile-type-preflight", "nv_tensor_ir::GraphOp"> {
  let summary = "Validate source types before CUDA Tile graph analysis";
  let options = [
    Option<"kernelTarget", "kernel-target", "std::string",
           /*default=*/"\"sm_100f\"",
           "Target SM and portability contract used to validate CUDA Tile "
           "dtypes.">,
    Option<"targetBytecodeVersion", "target-bytecode-version", "std::string",
           /*default=*/"\"default\"", "CUDA Tile bytecode target.">,
  ];
}

def TensorToCudaTileConversionPass : Pass<"convert-tensor-to-cuda-tile", "mlir::ModuleOp"> {
  let summary = "Convert Tensor IR to Cuda Tile IR";
  let description = [{
    Lower destination-passing `func.func` kernels inside `gpu.module` to the `cuda_tile` dialect. Run bufferization, normalization, tile selection, grid formation, and outlining first. Tiling, reduction strip-mining, and persistence are handled by the preceding formation passes. Retained host wrappers and their staging `gpu.launch_func` operations become `nv_tensor_ir.launch` operations referencing CUDA Tile entries; the GPU modules and `gpu.container_module` attribute are removed.
  }];
  let dependentDialects = [
    "mlir::cuda_tile::CudaTileDialect",
    "mlir::nv_tensor_ir::TensorIRDialect",
    "mlir::arith::ArithDialect",
    "mlir::func::FuncDialect",
    "mlir::memref::MemRefDialect",
  ];
  let options = [
    Option<"targetBytecodeVersion", "target-bytecode-version", "std::string",
           /*default=*/"\"default\"",
           "CUDA Tile bytecode target: default, current, compatibility, or a dotted version.">,
    Option<"num_ctas", "num-ctas", "int32_t", /*default=*/"1",
           "Number of CTAs per cluster (CGA). Used to set num_cta_in_cga in "
           "cuda_tile.entry optimization_hints.">,
    Option<"occupancy", "occupancy", "int32_t", /*default=*/"1",
           "Target occupancy (CTAs per SM). Used to set occupancy in "
           "cuda_tile.entry optimization_hints.">,
    Option<"num_warps", "num-warps", "int32_t", /*default=*/"4",
           "Number of worker warps per CTA (must be a power of 2). "
           "Sets the num_worker_warps_per_cta hint on the cuda_tile.entry op. "
           "In warp-specialized kernels this controls the worker agent's warp "
           "count; additional warps may be allocated for MMA, TMA, and "
           "control agents.">,
  ];
}

#endif // TENSOR_IR_CONVERSION_TENSORTOCUDATILE_PASSES
