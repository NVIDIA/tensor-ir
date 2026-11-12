add_tensor_ir_conversion_library(NVTensorIRToCudaTileConversion
  ComputeOps.cpp
  EmitHelpers.cpp
  KernelConversion.cpp
  LegacyAffineMap.cpp
  LegacyAffineMapPointwiseOps.cpp
  MinVersionInfo.cpp
  PointwiseOps.cpp
  TensorToCudaTile.cpp

  DEPENDS
  MLIRTensorToCudaTileConversionPassIncGen

  LINK_LIBS PUBLIC
  CudaTileDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRGPUDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRTransformUtils

  # For TileAnalyzer and analyzeTileSizeForGraph
  NVTensorIR::Analysis
  NVTensorIR::CompilerOptions
 )
