// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Compiler/CudaTile/Pipelines.h"

#include "tensor_ir/Conversion/TensorToCudaTile/TensorToCudaTile.h"
#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Options/Options.h"
#include "tensor_ir/Transform/Passes.h"

#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Transforms/Passes.h"

#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"
#include "cuda_tile/Dialect/CudaTile/Transforms/Passes.h"

namespace mlir::nv_tensor_ir {

void buildGraphAnalysisPipeline(mlir::OpPassManager &pm,
                                const CompilerInvocation &opts) {
  SmTarget target = *opts.getKernelSmTarget();

  CudaTileTypePreflightPassOptions typeOptions;
  typeOptions.kernelTarget = target.toString();
  typeOptions.targetBytecodeVersion = opts.cudaTile.bytecodeVersion;
  pm.addNestedPass<nv_tensor_ir::GraphOp>(
      nv_tensor_ir::createCudaTileTypePreflightPass(typeOptions));

  pm.addNestedPass<nv_tensor_ir::GraphOp>(
      nv_tensor_ir::createMaterializeDefaultStridesPass());
  // Must follow MaterializeDefaultStrides: reads the explicit result strides.
  pm.addNestedPass<nv_tensor_ir::GraphOp>(
      nv_tensor_ir::createDisableUnalignedTmaStoresPass());

  pm.addPass(nv_tensor_ir::createExpandOpsPass());
  const bool layoutPropagation = opts.cudaTile.codegenStrategy ==
                                 CudaTileCodegenStrategy::LayoutPropagation;
  if (layoutPropagation) {
    // Layout propagation and grid formation see reshapes as
    // tensor.collapse_shape and tensor.expand_shape; a reshape that cannot be
    // decomposed is rejected. Runs before ResolveDimQueries, which then relates
    // dimensions through the per-group shape relations of the collapse and
    // expand ops instead of the whole-tensor element count of the reshape.
    pm.addNestedPass<nv_tensor_ir::GraphOp>(
        nv_tensor_ir::createDecomposeReshapePass());
  }
  pm.addNestedPass<nv_tensor_ir::GraphOp>(
      nv_tensor_ir::createResolveDimQueriesPass());
  if (layoutPropagation) {
    if (opts.codegen.tileSize.empty() && opts.cudaTile.maxTileCandidates > 0) {
      TileAnalyzerPassOptions tileOpts;
      tileOpts.max_candidates = opts.cudaTile.maxTileCandidates;
      tileOpts.computeCapability = target.getComputeCapabilityVersion();
      tileOpts.sm_count = opts.cudaTile.smCount;
      pm.addNestedPass<nv_tensor_ir::GraphOp>(
          nv_tensor_ir::createTileAnalyzerPass(tileOpts));
    }
  } else {
    pm.addNestedPass<nv_tensor_ir::GraphOp>(
        nv_tensor_ir::createDiscoverIterationSpaceInfoPass());
  }
}

void buildTileSelectionPipeline(mlir::OpPassManager &pm,
                                const CompilerInvocation &opts) {
  if (opts.cudaTile.codegenStrategy !=
      CudaTileCodegenStrategy::LayoutPropagation) {
    return;
  }
  TileSelectionPassOptions selOpts;
  selOpts.tile_size.assign(opts.codegen.tileSize.begin(),
                           opts.codegen.tileSize.end());
  pm.addNestedPass<nv_tensor_ir::GraphOp>(
      nv_tensor_ir::createTileSelectionPass(selOpts));
}

void buildTensorIRTiledProgramFormationPipeline(
    mlir::OpPassManager &pm, const CompilerInvocation &opts) {
  if (opts.cudaTile.codegenStrategy !=
      CudaTileCodegenStrategy::LayoutPropagation) {
    return;
  }

  pm.addPass(nv_tensor_ir::createBufferizePass());
  FormGridPassOptions formGridOptions;
  formGridOptions.reduction_tile_size = opts.cudaTile.reductionTileSize;
  pm.addNestedPass<func::FuncOp>(
      nv_tensor_ir::createFormGridPass(formGridOptions));
  if (opts.cudaTile.persistenceMode == PersistenceMode::Static) {
    StaticPersistencePassOptions persistenceOptions;
    persistenceOptions.sm_count = opts.cudaTile.smCount;
    persistenceOptions.occupancy = opts.cudaTile.occupancy;
    pm.addNestedPass<func::FuncOp>(
        nv_tensor_ir::createStaticPersistencePass(persistenceOptions));
  }
  OutlineKernelPassOptions outliningOptions;
  outliningOptions.captureAllFunctionArguments =
      opts.cudaTile.captureAllFunctionArguments;
  pm.addPass(nv_tensor_ir::createOutlineKernelPass(outliningOptions));
}

void buildHostToLLVMPipeline(OpPassManager &pm) {
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(createSCFToControlFlowPass());
  pm.addPass(createHostAbiBridgePass());
  pm.addPass(createHostToLLVMPass());
  pm.addNestedPass<LLVM::LLVMFuncOp>(createCanonicalizerPass());
  pm.addNestedPass<LLVM::LLVMFuncOp>(createCSEPass());
}

void buildTensorToCudaTileConversionOnlyPipeline(
    mlir::OpPassManager &pm, const CompilerInvocation &opts) {

  TensorToCudaTileConversionPassOptions options;
  // AffineMap reads tile_size directly from the pass option. The staged
  // layout-propagation path consumes its selected tile during formation.
  options.targetBytecodeVersion = opts.cudaTile.bytecodeVersion;
  options.num_ctas = opts.codegen.ctaCount;
  options.occupancy = opts.cudaTile.occupancy;
  options.num_warps = opts.cudaTile.warpCount;
  if (opts.cudaTile.codegenStrategy == CudaTileCodegenStrategy::AffineMap) {
    options.tile_size.assign(opts.codegen.tileSize.begin(),
                             opts.codegen.tileSize.end());
    options.sm_count = opts.cudaTile.smCount;
    options.persistence = opts.cudaTile.persistenceMode;
  }

  pm.addPass(nv_tensor_ir::createTensorToCudaTileConversionPass(options));
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
  pm.addNestedPass<mlir::cuda_tile::ModuleOp>(
      mlir::cuda_tile::createSynthesizeDebugInfoScopesPass());

  // GDC (PDL) instructions require Hopper or newer.
  if (opts.cudaTile.autoGdcInsertion == AutoGdcInsertion::Conservative &&
      opts.getKernelSmTarget()->getComputeCapabilityVersion() >= 90) {
    mlir::OpPassManager &entryPm =
        pm.nest<mlir::cuda_tile::ModuleOp>().nest<mlir::cuda_tile::EntryOp>();
    entryPm.addPass(nv_tensor_ir::createCudaTileInsertGdcWaitPass(
        {/*bytecodeVersion=*/opts.cudaTile.bytecodeVersion}));
  }
}

void buildTensorToCudaTileConversionPipeline(mlir::OpPassManager &pm,
                                             const CompilerInvocation &opts) {
  buildGraphAnalysisPipeline(pm, opts);
  buildTileSelectionPipeline(pm, opts);
  buildTensorIRTiledProgramFormationPipeline(pm, opts);
  buildTensorToCudaTileConversionOnlyPipeline(pm, opts);
  buildHostToLLVMPipeline(pm);
}

void buildCudaTileCompilationPipeline(mlir::OpPassManager &pm,
                                      const CompilerInvocation &opts,
                                      TileIRAssemblerProvider assembler) {
  buildTensorToCudaTileConversionPipeline(pm, opts);
  HostToObjectPassOptions objectOptions;
  objectOptions.dropHostIR = true;
  objectOptions.hostArch = opts.codegen.hostArch;
  objectOptions.hostOS = opts.codegen.hostOS;
  pm.addPass(createHostToObjectPass(objectOptions));
  CudaTileToBinaryPassOptions binaryOptions;
  binaryOptions.kernelTarget = opts.deviceTarget.kernelTarget;
  binaryOptions.bytecodeVersion = opts.cudaTile.bytecodeVersion;
  binaryOptions.artifactKind = opts.cudaTile.artifactKind;
  binaryOptions.cudaToolkitPath = opts.getCudaToolkitPath();
  binaryOptions.tileirasPath = opts.codegen.tileirasPath;
  binaryOptions.remarksFilter = opts.optimizationRemarks.remarksFilter;
  binaryOptions.remarksPassedFilter =
      opts.optimizationRemarks.remarksPassedFilter;
  binaryOptions.remarksMissedFilter =
      opts.optimizationRemarks.remarksMissedFilter;
  binaryOptions.remarksFailedFilter =
      opts.optimizationRemarks.remarksFailedFilter;
  binaryOptions.remarksAnalysisFilter =
      opts.optimizationRemarks.remarksAnalysisFilter;
  binaryOptions.remarksOutputFile = opts.optimizationRemarks.remarksOutputFile;
  binaryOptions.dumpTileIRBCPath = opts.debug.dumpTileIRBCPath;
  binaryOptions.printCudaTileIR = opts.debug.printCudaTileIR;
  binaryOptions.dumpCudaTileIRPath = opts.debug.dumpCudaTileIRPath;
  pm.addPass(createCudaTileToBinaryPass(binaryOptions, assembler));
}

} // namespace mlir::nv_tensor_ir
