add_tensor_ir_ut(TensorIRAnalysisTests
  SRCS
  PolyExprsTests.cpp
  SymbolicLayoutTests.cpp
  LINK_LIBS
  NVTensorIR::Analysis
  NVTensorIR::PolyExprs
  MLIRParser
)

add_tensor_ir_ut(TensorIRIterationSpaceTests
  SRCS IterationSpaceTests.cpp
  LINK_LIBS
  NVTensorIR::IterationSpaceAnalysis
)
target_include_directories(TensorIRIterationSpaceTests PRIVATE
  ${TENSOR_IR_SOURCE_DIR}/lib/Analysis/IterationSpace
)
