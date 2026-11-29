add_tensor_ir_test_library(NVTensorIRTestAnalysis
  TestControlFlowInterface.cpp
  TestLayoutPropagation.cpp
  TestShapeOracle.cpp
  TestTileAnalyzer.cpp
  TestTilingEnumerator.cpp
  TestTilingEvaluator.cpp

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRPass
  NVTensorIR::Analysis
  NVTensorIR::TilingAnalysis
  NVTensorIR::Utils
)
