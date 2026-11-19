// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// TensorToCudaTile conversion pass definitions

#ifndef TENSOR_IR_CONVERSION_TENSORTOCUDATILE_PASSES
#define TENSOR_IR_CONVERSION_TENSORTOCUDATILE_PASSES

include "mlir/Pass/PassBase.td"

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
    Lower TensorIR programs to the `cuda_tile` dialect.

    The input selects the codegen strategy:
      - A module without `nv_tensor_ir.graph` operations holds a tiled program
        that layout propagation formed: destination-passing `func.func`
        operations marked `gpu.kernel` inside `gpu.module` operations. Run grid
        formation, strip-mining, and outlining before this pass. Retained host
        wrappers and their staging `gpu.launch_func` operations become
        `nv_tensor_ir.launch` operations referencing CUDA Tile entries; the GPU
        modules and `gpu.container_module` attribute are removed. Analysis
        attributes are rejected at this boundary.
      - `nv_tensor_ir.graph` operations lower with affine maps per op;
        `tile-size` is interpreted directly from the pass option. Native host
        dispatch is emitted from the same resolved iteration-space dimensions
        as the device code.

    Option groups by strategy:
      - Always read: `num-ctas`, `occupancy`, `num-warps`, `target-bytecode-version`.
      - Graphs only: `tile-size`, `persistence`, and `sm-count`.
      - Tiling, reduction strip-mining, and layout-path persistence are owned by
        the preceding formation passes.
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
           "cuda_tile.entry optimization_hints. For static persistent kernels, "
           "the grid size is calculated as sm_count * occupancy.">,
    Option<"num_warps", "num-warps", "int32_t", /*default=*/"4",
           "Number of worker warps per CTA (must be a power of 2). "
           "Sets the num_worker_warps_per_cta hint on the cuda_tile.entry op. "
           "In warp-specialized kernels this controls the worker agent's warp "
           "count; additional warps may be allocated for MMA, TMA, and "
           "control agents.">,
    Option<"persistence", "persistence",
           "mlir::nv_tensor_ir::PersistenceMode",
           /*default=*/"mlir::nv_tensor_ir::PersistenceMode::None",
           "Kernel persistence mode for affine-map conversion.",
           [{llvm::cl::values(
               clEnumValN(mlir::nv_tensor_ir::PersistenceMode::None,
                          "none",
                          "Normal kernel launch, one CTA per tile, CTAs "
                          "terminate after processing."),
               clEnumValN(mlir::nv_tensor_ir::PersistenceMode::Static,
                          "static",
                          "Static persistent kernel (Ampere+): launches fixed "
                          "grid (sm_count * occupancy CTAs) that loops over "
                          "all tiles; falls back to normal mode when grid "
                          "size >= total tiles.")
           )}]>,
    Option<"sm_count", "sm-count", "int32_t", /*default=*/"0",
           "Runtime SM count for affine-map persistent kernels. Required for static persistence mode.">,
    ListOption<"tile_size", "tile-size", "int32_t",
               "A list of integers for affine-map tile selection.">,
  ];
}

#endif // TENSOR_IR_CONVERSION_TENSORTOCUDATILE_PASSES
