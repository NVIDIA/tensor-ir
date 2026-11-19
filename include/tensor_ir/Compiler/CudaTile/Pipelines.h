// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_COMPILER_CUDATILE_PIPELINES_H_
#define TENSOR_IR_COMPILER_CUDATILE_PIPELINES_H_

#include "tensor_ir/Support/Status.h"
#include "tensor_ir/Support/TileIRAssembly.h"

#include "mlir/Pass/PassManager.h"

namespace mlir::nv_tensor_ir {

struct CompilerInvocation;

/// Add layout and tile analysis passes for the selected CUDA Tile codegen
/// strategy. `opts` must be valid.
void buildGraphAnalysisPipeline(mlir::OpPassManager &pm,
                                const CompilerInvocation &opts);

/// Resolve a tile from the analyzed candidates or explicit conversion option.
void buildTileSelectionPipeline(mlir::OpPassManager &pm,
                                const CompilerInvocation &opts);

/// Form the flattened grid, materialize contraction and persistence loops, and
/// outline kernels for layout-propagation lowering.
void buildTensorIRTiledProgramFormationPipeline(mlir::OpPassManager &pm,
                                                const CompilerInvocation &opts);

/// Lower top-level outlined dispatch completely to LLVM dialect. Device kernel
/// bodies remain untouched in GPU modules for subsequent device conversion.
void buildHostToLLVMPipeline(OpPassManager &pm);

/// Add TensorIR-to-CudaTile conversion and cleanup passes without analysis.
/// With `auto-gdc-insertion=conservative` on SM90+, also add the PDL wait
/// insertion pass. `opts` must be valid.
void buildTensorToCudaTileConversionOnlyPipeline(
    mlir::OpPassManager &pm, const CompilerInvocation &opts);

/// Add the complete TensorIR-to-CudaTile analysis and conversion pipeline. The
/// result holds the CUDA Tile device module and the host program in LLVM
/// dialect. `opts` must be valid.
void buildTensorToCudaTileConversionPipeline(mlir::OpPassManager &pm,
                                             const CompilerInvocation &opts);

/// Lower TensorIR, translate the host program to a native object, and serialize
/// device code and launch metadata into module attributes.
void buildCudaTileCompilationPipeline(
    mlir::OpPassManager &pm, const CompilerInvocation &opts,
    TileIRAssemblerProvider assembler = TileIRAssemblerProvider::Automatic);

} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_COMPILER_CUDATILE_PIPELINES_H_
