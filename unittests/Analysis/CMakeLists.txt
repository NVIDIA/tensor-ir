set(_TIR_ANALYSIS_TEST_SOURCES
  PolyExprsTests.cpp
  SymbolicLayoutTests.cpp
)

add_tensor_ir_ut(TensorIRAnalysisTests
  SRCS ${_TIR_ANALYSIS_TEST_SOURCES}
  LINK_LIBS
  NVTensorIR::Analysis
  NVTensorIR::PolyExprs
  MLIRParser
)
