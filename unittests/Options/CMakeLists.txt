add_tensor_ir_ut(TensorIROptionsTests
  SRCS
  CLOptionsTests.cpp
  OptionsTests.cpp
  LINK_LIBS
  NVTensorIR::CompilerCLOptions
  NVTensorIR::CompilerOptions
)

add_tensor_ir_ut(TensorIRCAPIOptionsTests
  SRCS CAPIOptionsTests.cpp
  LINK_LIBS
  NVTensorIR::CAPI
)
