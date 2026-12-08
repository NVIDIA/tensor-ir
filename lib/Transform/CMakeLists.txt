# Initialize and link the supported host backends present in this LLVM build.
set(host_codegen_components)
foreach(host_arch X86 AArch64)
  if(host_arch IN_LIST LLVM_TARGETS_TO_BUILD)
    set_property(SOURCE HostToObject.cpp APPEND PROPERTY
      COMPILE_DEFINITIONS TENSOR_IR_HOST_TARGET_${host_arch}=1)
    list(APPEND host_codegen_components ${host_arch}CodeGen)
  endif()
endforeach()

add_tensor_ir_library(NVTensorIRTransform
  HostAbiBridge.cpp
  HostLoweringUtils.cpp
  TranslateToArtifact.cpp
  HostToObject.cpp
  HostToLLVM.cpp
  BoundaryChains.cpp
  Bufferize.cpp
  CudaTileInsertGdcWait.cpp
  CudaTileToBinary.cpp
  DisableUnalignedTmaStores.cpp
  EraseShapeAssumptions.cpp
  ResolveDimQueries.cpp
  FormGrid.cpp
  DecomposeReshape.cpp
  Normalize.cpp
  MergeContiguousDims.cpp
  StaticPersistence.cpp
  TileReductions.cpp
  MaterializeDefaultStrides.cpp
  OutlineKernel.cpp
  TileAnalyzerPass.cpp
  TileSelectionPass.cpp
  ExpandOpsPass.cpp

  DEPENDS
  NVTensorIRTransformPassesIncGen

  LINK_COMPONENTS CodeGen Object ${host_codegen_components}

  LINK_LIBS PUBLIC
  MLIRAffineDialect
  MLIRAffineToStandard
  MLIRArithDialect
  MLIRArithToLLVM
  MLIRArithTransforms
  MLIRArithUtils
  MLIRArithValueBoundsOpInterfaceImpl
  MLIRBufferizationDialect
  MLIRControlFlowDialect
  MLIRControlFlowToLLVM
  MLIRDialectUtils
  MLIRFuncDialect
  MLIRFuncToLLVM
  MLIRGPUDialect
  MLIRIR
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRMemRefDialect
  MLIRMemRefToLLVM
  MLIRMemRefTransforms
  MLIRPass
  MLIRPtrDialect
  MLIRPtrToLLVM
  MLIRSCFDialect
  MLIRSCFUtils
  MLIRTensorDialect
  MLIRSupport
  MLIRTransforms
  MLIRUBDialect
  MLIRUBToLLVM
  CudaTileDialect
  CudaTileBytecodeWriter
  NVTensorIRTileIRAssembly
  NVTensorIR::CompilerOptions
  MLIRTargetLLVMIRExport
  NVTensorIR::Analysis
  NVTensorIR::CompilerOptions
  NVTensorIR::TilingAnalysis
  NVTensorIR::Dialect
  NVTensorIR::ToCudaTileConversion
  NVTensorIR::Utils
)
