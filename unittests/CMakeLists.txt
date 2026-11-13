add_custom_target(TensorIRUnitTests)

function(add_tensor_ir_ut ARG_TARGET)
  # The test/Unit lit suite runs only the GoogleTest binaries recorded here.
  set_property(GLOBAL APPEND PROPERTY TENSOR_IR_UNIT_TEST_TARGETS ${ARG_TARGET})

  cmake_parse_arguments(ARG "" "" "SRCS;LINK_LIBS" ${ARGN})
  # The test/Unit lit suite discovers the binary that add_unittest places in
  # the build tree's unittests/ directory.
  add_unittest(TensorIRUnitTests ${ARG_TARGET} ${ARG_SRCS}
    PARTIAL_SOURCES_INTENDED)
  target_link_libraries(${ARG_TARGET} PRIVATE ${ARG_LINK_LIBS})
  if(TENSOR_IR_INSTALL_TESTS)
    install(TARGETS ${ARG_TARGET}
      RUNTIME DESTINATION test/tensor_ir)
  endif()
endfunction()

add_subdirectory(Analysis)

add_subdirectory(Artifact)
add_subdirectory(Dialect)
add_subdirectory(Options)
add_subdirectory(Reference)
add_subdirectory(Runtime)
add_subdirectory(Support)
