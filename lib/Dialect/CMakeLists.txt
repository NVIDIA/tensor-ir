set(LLVM_TARGET_DEFINITIONS TensorOpsCanonicalization.td)
mlir_tablegen(TensorOpsCanonicalization.inc -gen-rewriters)
add_public_tablegen_target(TensorIROpsCanonicalizationIncGen)

add_tensor_ir_dialect_library(NVTensorIRDialect
  Canonicalization.cpp
  DomainBuilders.cpp
  ExternalModels.cpp
  TensorAttrs.cpp
  TensorDialect.cpp
  TensorOps.cpp
  TensorTypes.cpp
  TileableOpModels.cpp

  DEPENDS
  TensorIRIncGen
  TensorIROpsCanonicalizationIncGen

  LINK_LIBS PUBLIC
  CudaTileDialect
  NVTensorIR::CompilerOptionsEnums
  NVTensorIR::PolyExprs
  NVTensorIR::Support
  MLIRArithDialect
  MLIRControlFlowInterfaces
  MLIRDialectUtils
  MLIRFunctionInterfaces
  MLIRGPUDialect
  MLIRInferTypeOpInterface
  MLIRIR
  MLIRPtrDialect
  MLIRShapedOpInterfaces
  MLIRTensorDialect
  MLIRValueBoundsOpInterface
  MLIRViewLikeInterface
 )

target_include_directories(NVTensorIRDialect
  PRIVATE
  ${CMAKE_CURRENT_BINARY_DIR}

  INTERFACE
  ${TENSOR_IR_COMPILER_INCLUDE_DIR}
  ${TENSOR_IR_COMPILER_BINARY_INCLUDE_DIR}
  ${TENSOR_IR_COMPILER_BINARY_LIB_DIR}
)
