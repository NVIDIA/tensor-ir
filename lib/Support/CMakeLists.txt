add_tensor_ir_library(NVTensorIRSupport
  TCutegen.cpp
  TIROverrideOptions.cpp
  PARTIAL_SOURCES_INTENDED

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
)

add_tensor_ir_library(NVTensorIRTileIRAssembly
  TileIRAssembly.cpp
  PARTIAL_SOURCES_INTENDED

  LINK_COMPONENTS Support
  LINK_LIBS PUBLIC
    NVTensorIR::CompilerOptions
)

set(cudart_libs)
if(TENSOR_IR_CUDART_LINKAGE STREQUAL "STATIC")
  if(NOT TARGET CUDA::cudart_static)
    message(FATAL_ERROR
      "TENSOR_IR_CUDART_LINKAGE=STATIC requires CUDA::cudart_static")
  endif()
  set_source_files_properties(CudaApi.cpp PROPERTIES
    COMPILE_DEFINITIONS TENSOR_IR_STATIC_LINK_CUDART=1)
  set(cudart_libs CUDA::cudart_static)
elseif(NOT TENSOR_IR_CUDART_LINKAGE STREQUAL "DYNAMIC")
  message(FATAL_ERROR
    "Invalid TENSOR_IR_CUDART_LINKAGE='${TENSOR_IR_CUDART_LINKAGE}'; "
    "expected DYNAMIC or STATIC")
endif()

add_tensor_ir_library(NVTensorIRCudaApi STATIC
  CudaApi.cpp
  PARTIAL_SOURCES_INTENDED

  LINK_LIBS
  PRIVATE
    ${CMAKE_DL_LIBS}
    ${cudart_libs}
  PUBLIC
    CUDA::toolkit
)
