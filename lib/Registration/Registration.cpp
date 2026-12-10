// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Registration/Registration.h"

#include "tensor_ir/Compiler/CudaTile/Pipelines.h"
#include "tensor_ir/Compiler/Linalg/Pipelines.h"
#include "tensor_ir/Conversion/TensorToCudaTile/TensorToCudaTile.h"
#include "tensor_ir/Conversion/TensorToLinalg/TensorToLinalg.h"
#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Transform/Passes.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ComplexToLLVM/ComplexToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/GPUCommon/GPUToLLVM.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Conversion/PtrToLLVM/PtrToLLVM.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/GPU/Transforms/IndexedAccessOpInterfaceImpl.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Linalg/Transforms/SubsetInsertionOpInterfaceImpl.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/Transforms/AllocationOpInterfaceImpl.h"
#include "mlir/Dialect/Ptr/IR/PtrDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/SubsetInsertionOpInterfaceImpl.h"
#include "mlir/Dialect/Transform/IR/TransformDialect.h"
#include "mlir/Dialect/Transform/Transforms/Passes.h"
#include "mlir/Dialect/Transform/TuneExtension/TuneExtension.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/IndexedAccessOpInterfaceImpl.h"
#include "mlir/Dialect/Vector/Transforms/SubsetOpInterfaceImpl.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Interfaces/CastInterfaces.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMIRToLLVMTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Transforms/Passes.h"

#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"
#include "cuda_tile/Dialect/CudaTile/Transforms/Passes.h"

/// NOTE: Remove once all supported LLVM versions have incorporated change
/// https://github.com/llvm/llvm-project/commit/5835482e92cc
#if __has_include(                                                             \
    "mlir/Dialect/Bufferization/Transforms/BufferizableOpInterfaceImpl.h")
#include "mlir/Dialect/Bufferization/Transforms/BufferizableOpInterfaceImpl.h"
#define TENSOR_IR_HAS_BUFFERIZATION_EXTERNAL_MODELS
#endif

#ifdef TENSOR_IR_ENABLE_STABLEHLO
#include "tensor_ir/Conversion/StablehloToTensorIR/StablehloToTensorIR.h"

#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#endif

using namespace mlir;

namespace {
/// Loads the dialects that TensorIR passes create together with the Transform
/// dialect. `transform.apply_registered_pass` runs its pass inside the
/// interpreter pass, where the nested pipeline can no longer load its
/// dependent dialects, so this list covers the `dependentDialects` of every
/// TensorIR pass.
class TensorIRTransformDialectExtension
    : public transform::TransformDialectExtension<
          TensorIRTransformDialectExtension> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      TensorIRTransformDialectExtension)

  using Base::Base;

  void init() {
    declareGeneratedDialect<arith::ArithDialect>();
    declareGeneratedDialect<bufferization::BufferizationDialect>();
    declareGeneratedDialect<cf::ControlFlowDialect>();
    declareGeneratedDialect<cuda_tile::CudaTileDialect>();
    declareGeneratedDialect<func::FuncDialect>();
    declareGeneratedDialect<gpu::GPUDialect>();
    declareGeneratedDialect<LLVM::LLVMDialect>();
    declareGeneratedDialect<linalg::LinalgDialect>();
    declareGeneratedDialect<math::MathDialect>();
    declareGeneratedDialect<memref::MemRefDialect>();
    declareGeneratedDialect<ptr::PtrDialect>();
    declareGeneratedDialect<scf::SCFDialect>();
    declareGeneratedDialect<tensor::TensorDialect>();
    declareGeneratedDialect<ub::UBDialect>();
    declareGeneratedDialect<nv_tensor_ir::TensorIRDialect>();
  }
};
} // namespace

void nv_tensor_ir::registerDialects(DialectRegistry &registry) {
  // clang-format off
  registry.insert<
    affine::AffineDialect,
    arith::ArithDialect,
    bufferization::BufferizationDialect,
    func::FuncDialect,
    cf::ControlFlowDialect,
    gpu::GPUDialect,
    LLVM::LLVMDialect,
    NVVM::NVVMDialect,
    linalg::LinalgDialect,
    math::MathDialect,
    memref::MemRefDialect,
    ptr::PtrDialect,
    scf::SCFDialect,
    tensor::TensorDialect,
    transform::TransformDialect,
    vector::VectorDialect,
    cuda_tile::CudaTileDialect,
    nv_tensor_ir::TensorIRDialect
  >();
  // clang-format on

  // Register inliner extensions for every upstream dialect that provides one.
  func::registerInlinerExtension(registry);
  LLVM::registerInlinerInterface(registry);

#ifdef TENSOR_IR_ENABLE_STABLEHLO
  // StableHLO input dialects. VHLO (serialized portable artifacts) is
  // intentionally not registered.
  registry.insert<stablehlo::StablehloDialect, chlo::ChloDialect>();
#endif

  // Register the Transform dialect extensions available to schedules.
  registry.addExtensions<TensorIRTransformDialectExtension>();
  transform::registerTuneExtension(registry);

  // Register the remaining interfaces that extend the LLVM dialect itself.
  registerLLVMDialectImport(registry);
  registerLLVMDialectTranslation(registry);
  registerBuiltinDialectTranslation(registry);

  // Register ConvertToLLVM interfaces used by TensorIR pipelines.
  arith::registerConvertArithToLLVMInterface(registry);
  registerConvertComplexToLLVMInterface(registry);
  registerConvertFuncToLLVMInterface(registry);
  cf::registerConvertControlFlowToLLVMInterface(registry);
  gpu::registerConvertGpuToLLVMInterface(registry);
  index::registerConvertIndexToLLVMInterface(registry);
  registerConvertMathToLLVMInterface(registry);
  registerConvertMemRefToLLVMInterface(registry);
  ptr::registerConvertPtrToLLVMInterface(registry);
  ub::registerConvertUBToLLVMInterface(registry);
  vector::registerConvertVectorToLLVMInterface(registry);

  // Register bufferization models used by the Linalg pipeline.
  arith::registerBufferizableOpInterfaceExternalModels(registry);
#ifdef TENSOR_IR_HAS_BUFFERIZATION_EXTERNAL_MODELS
  bufferization::registerBufferizableOpInterfaceExternalModels(registry);
#endif
  bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(
      registry);
  linalg::registerBufferizableOpInterfaceExternalModels(registry);
  memref::registerAllocationOpInterfaceExternalModels(registry);
  scf::registerBufferizableOpInterfaceExternalModels(registry);
  tensor::registerBufferizableOpInterfaceExternalModels(registry);

  // Register external operation interface models for the upstream dialects.
  affine::registerValueBoundsOpInterfaceExternalModels(registry);
  arith::registerValueBoundsOpInterfaceExternalModels(registry);
  gpu::registerIndexedAccessOpInterfaceExternalModels(registry);
  gpu::registerValueBoundsOpInterfaceExternalModels(registry);
  linalg::registerSubsetOpInterfaceExternalModels(registry);
  linalg::registerValueBoundsOpInterfaceExternalModels(registry);
  memref::registerValueBoundsOpInterfaceExternalModels(registry);
  scf::registerValueBoundsOpInterfaceExternalModels(registry);
  tensor::registerSubsetOpInterfaceExternalModels(registry);
  tensor::registerValueBoundsOpInterfaceExternalModels(registry);
  vector::registerIndexedAccessOpInterfaceExternalModels(registry);
  vector::registerSubsetOpInterfaceExternalModels(registry);
  vector::registerValueBoundsOpInterfaceExternalModels(registry);
  builtin::registerCastOpInterfaceExternalModels(registry);
  nv_tensor_ir::registerTensorIRExternalModels(registry);
}

void nv_tensor_ir::registerPasses() {
  registerTensorToCudaTileConversionPasses();
  registerNVTensorIRTransformPasses();
  mlir::registerTransformsPasses();
  mlir::registerSCFToControlFlowPass();
  transform::registerInterpreterPass();
  transform::registerPreloadLibraryPass();
  cuda_tile::registerCudaTilePasses();

  registerTensorToLinalgPasses();
  registerLinalgPipeline();
#ifdef TENSOR_IR_ENABLE_STABLEHLO
  registerStablehloToTensorIRPasses();
#endif
}
