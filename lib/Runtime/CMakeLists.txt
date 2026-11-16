# TensorIR Runtime library

add_library(NVTensorIRRuntime STATIC
  RuntimeExecutable.cpp
  NativeHostModule.cpp
)

tensor_ir_register_library(NVTensorIRRuntime)


target_include_directories(NVTensorIRRuntime
  PUBLIC
    $<BUILD_INTERFACE:${TENSOR_IR_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${TENSOR_IR_BINARY_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(NVTensorIRRuntime
  PUBLIC
    NVTensorIR::CudaApi
    NVTensorIR::Artifact
  PRIVATE
    CudaTileDialect
    CudaTileBytecodeWriter
    LLVMSupport
    NVTensorIRTileIRAssembly
)

# Native host objects are relocated in process by LLVM ORC.
llvm_map_components_to_libnames(_tensor_ir_host_llvm_libs
  orcjit jitlink object support)
target_link_libraries(NVTensorIRRuntime PRIVATE ${_tensor_ir_host_llvm_libs})
llvm_update_compile_flags(NVTensorIRRuntime)
