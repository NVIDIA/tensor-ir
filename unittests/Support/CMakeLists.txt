set(_TIR_SUPPORT_TEST_SOURCES
  TCutegenTests.cpp
)

add_tensor_ir_ut(TensorIRSupportTests
  SRCS ${_TIR_SUPPORT_TEST_SOURCES}
  LINK_LIBS
  NVTensorIR::Support
)
