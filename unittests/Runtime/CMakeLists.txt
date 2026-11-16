add_tensor_ir_ut(TensorIRRuntimeTests
  SRCS NativeHostModuleTests.cpp
  LINK_LIBS
  NVTensorIR::Runtime
  NVTensorIR::Compiler
)

target_include_directories(TensorIRRuntimeTests PRIVATE
  ${TENSOR_IR_SOURCE_DIR}/lib/Runtime)
