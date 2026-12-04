# Defines TensorIR's canonical library targets and component aliases.
#
# add_mlir_library() may compile a library's sources in a separate obj.<name>
# target, which target_*() calls on <name> after creation do not reach. Declare
# every link dependency of an add_tensor_ir_*library() target, including
# feature-conditional ones, through its LINK_LIBS, and attach conditional
# compile definitions to the source files. Do not use
# mlir_target_link_libraries(): it links libMLIR in place of the listed
# libraries under MLIR_LINK_MLIR_DYLIB, and libMLIR contains neither TensorIR
# nor its dependencies.

include_guard(GLOBAL)

set_property(GLOBAL PROPERTY TENSOR_IR_LIBS "")

function(tensor_ir_register_library name)
  cmake_parse_arguments(ARG "TEST_LIBRARY" "" "" ${ARGN})

  if(NOT TARGET "${name}")
    message(FATAL_ERROR
      "Cannot register TensorIR library '${name}': target does not exist")
  endif()

  string(REGEX REPLACE "^NVTensorIR" "" component "${name}")
  if(component STREQUAL name OR component STREQUAL "")
    message(FATAL_ERROR
      "TensorIR library '${name}' must be named NVTensorIR<Component>")
  endif()

  set(alias "NVTensorIR::${component}")
  if(TARGET "${alias}")
    message(FATAL_ERROR
      "Cannot register TensorIR library '${name}': alias '${alias}' exists")
  endif()

  add_library("${alias}" ALIAS "${name}")
  if(NOT ARG_TEST_LIBRARY)
    set_property(GLOBAL APPEND PROPERTY TENSOR_IR_LIBS "${name}")
  endif()
endfunction()
