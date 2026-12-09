add_tensor_ir_conversion_library(NVTensorIRStablehloToTensorIRConversion
  DynamicShapeOps.cpp
  ElementwiseOps.cpp
  GatherScatterOps.cpp
  MatmulAndReduceOps.cpp
  StablehloToTensorIR.cpp
  StructuralOps.cpp

  DEPENDS
  MLIRStablehloToTensorIRConversionPassIncGen

  LINK_LIBS PUBLIC
  ChloOps
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRPass
  MLIRTensorDialect
  MLIRTransformUtils
  NVTensorIR::Dialect
  StablehloOps
)
