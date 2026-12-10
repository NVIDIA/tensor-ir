add_tensor_ir_library(NVTensorIRLinalgScalarBuilder
  ScalarBuilder.cpp
  PARTIAL_SOURCES_INTENDED

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRArithUtils
  MLIRMathDialect
  NVTensorIR::Dialect
)

add_tensor_ir_conversion_library(NVTensorIRToLinalgConversion
  ConvertMathToLibm.cpp
  ExpandArithOps.cpp
  GatherScatterOps.cpp
  TensorToLinalg.cpp
  PARTIAL_SOURCES_INTENDED

  DEPENDS
  MLIRTensorToLinalgConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRArithDialect
  MLIRArithTransforms
  MLIRArithUtils
  MLIRFuncDialect
  MLIRFuncTransforms
  MLIRLinalgDialect
  MLIRMathDialect
  MLIRMathToLibm
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRTransformUtils
  MLIRVectorDialect
  NVTensorIR::Dialect
  NVTensorIR::LinalgScalarBuilder
)
