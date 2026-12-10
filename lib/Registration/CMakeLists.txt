# Keep compiler-wide registry composition out of libMLIR. Consumers opt in to
# this dependency when they need the complete TensorIR compiler environment.

set(stablehlo_libs)
if(TENSOR_IR_ENABLE_STABLEHLO)
  set_source_files_properties(Registration.cpp PROPERTIES
    COMPILE_DEFINITIONS TENSOR_IR_ENABLE_STABLEHLO)
  set(stablehlo_libs
    ChloOps
    StablehloOps
    NVTensorIR::StablehloToTensorIRConversion)
endif()

add_tensor_ir_library(NVTensorIRRegistration
  Registration.cpp

  EXCLUDE_FROM_LIBMLIR

  LINK_LIBS PUBLIC
  CudaTileDialect
  CudaTileTransforms

  MLIRArithDialect
  MLIRArithToLLVM
  MLIRArithTransforms
  MLIRArithValueBoundsOpInterfaceImpl
  MLIRBufferizationDialect
  MLIRBufferizationTransforms
  MLIRBuiltinToLLVMIRTranslation
  MLIRCastInterfaces
  MLIRComplexToLLVM
  MLIRControlFlowToLLVM
  MLIRFuncDialect
  MLIRFuncInlinerExtension
  MLIRFuncToLLVM
  MLIRGPUDialect
  MLIRGPUToGPURuntimeTransforms
  MLIRGPUTransforms
  MLIRIR
  MLIRIndexToLLVM
  MLIRLinalgDialect
  MLIRLinalgTransforms
  MLIRLLVMDialect
  MLIRLLVMIRToLLVMTranslation
  MLIRLLVMIRTransforms
  MLIRLLVMToLLVMIRTranslation
  MLIRMathDialect
  MLIRMathToLLVM
  MLIRMemRefDialect
  MLIRMemRefToLLVM
  MLIRMemRefTransforms
  MLIRNVVMDialect
  MLIRPtrDialect
  MLIRPtrToLLVM
  MLIRSCFDialect
  MLIRSCFToControlFlow
  MLIRSCFTransforms
  MLIRTensorDialect
  MLIRTensorTransforms
  MLIRTransformDialect
  MLIRTransformDialectTransforms
  MLIRTransformTuneExtension
  MLIRTransforms
  MLIRUBDialect
  MLIRUBToLLVM
  MLIRVectorDialect
  MLIRVectorToLLVM
  MLIRVectorTransforms

  NVTensorIR::CudaTilePipelines
  NVTensorIR::Dialect
  NVTensorIR::LinalgPipelines
  NVTensorIR::ToCudaTileConversion
  NVTensorIR::ToLinalgConversion
  NVTensorIR::Transform
  ${stablehlo_libs}
)
