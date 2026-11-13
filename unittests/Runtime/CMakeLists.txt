set(_TIR_RUNTIME_TEST_SOURCES
  NativeHostModuleTests.cpp
  RuntimeOperandAccessorTests.cpp
)

add_tensor_ir_ut(TensorIRRuntimeTests
  SRCS ${_TIR_RUNTIME_TEST_SOURCES}
  LINK_LIBS
  NVTensorIR::Runtime
  NVTensorIR::Compiler
)

target_include_directories(TensorIRRuntimeTests PRIVATE
  ${TENSOR_IR_SOURCE_DIR}/lib/Runtime)
