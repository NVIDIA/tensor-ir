add_tensor_ir_test_library(NVTensorIRTestAnalysis
  TestControlFlowInterface.cpp
  TestIterationSpace.cpp
  TestLayoutPropagation.cpp
  TestShapeOracle.cpp
  TestTileAnalyzer.cpp
  TestTilingEnumerator.cpp
  TestTilingEvaluator.cpp

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRPass
  NVTensorIR::Analysis
  NVTensorIR::IterationSpaceAnalysis
  NVTensorIR::TilingAnalysis
  NVTensorIR::Utils
)

target_include_directories(obj.NVTensorIRTestAnalysis PRIVATE
  ${TENSOR_IR_SOURCE_DIR}/lib/Analysis/IterationSpace
)
