if(TENSOR_IR_INCLUDE_TESTS)
  # Passed to lit.site.cfg.py.in to set up the path where to find libraries.
  set(MLIR_LIB_DIR ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})
  set(CUDA_TILE_TOOLS_DIR "")
  if(TARGET cuda-tile-translate)
    get_property(CUDA_TILE_TOOLS_DIR TARGET cuda-tile-translate
      PROPERTY RUNTIME_OUTPUT_DIRECTORY)
  endif()

  llvm_canonicalize_cmake_booleans(
    TENSOR_IR_INCLUDE_TESTS
    TENSOR_IR_ENABLE_BINDINGS_PYTHON
  )

  configure_lit_site_cfg(
    ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
    ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
    MAIN_CONFIG
    ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
  )

  get_property(TENSOR_IR_UNIT_TEST_TARGETS GLOBAL
    PROPERTY TENSOR_IR_UNIT_TEST_TARGETS)
  file(WRITE "${TENSOR_IR_BINARY_DIR}/unittests/targets.txt"
    "${TENSOR_IR_UNIT_TEST_TARGETS}")
  if(TENSOR_IR_INSTALL_TESTS)
    install(FILES "${TENSOR_IR_BINARY_DIR}/unittests/targets.txt"
      DESTINATION test/tensor_ir)
  endif()
  configure_lit_site_cfg(
    ${CMAKE_CURRENT_SOURCE_DIR}/Unit/lit.site.cfg.py.in
    ${CMAKE_CURRENT_BINARY_DIR}/Unit/lit.site.cfg.py
    MAIN_CONFIG
    ${CMAKE_CURRENT_SOURCE_DIR}/Unit/lit.cfg.py
    )

  set(MLIR_TEST_DEPENDS
    FileCheck
    mlir-runner
    mlir_c_runner_utils
    not
    split-file
    tensor_ir-compiler
    tensor_ir-opt
    tensor_ir-tblgen
    TensorIRUnitTests
  )

  if(TARGET cuda-tile-translate)
    list(APPEND MLIR_TEST_DEPENDS cuda-tile-translate)
  endif()

  if(TENSOR_IR_ENABLE_BINDINGS_PYTHON)

    list(APPEND MLIR_TEST_DEPENDS
      TensorIRPythonModules
    )
  endif()

  # This target can be used to just build the dependencies
  # for the check-mlir target without executing the tests.
  # This is useful for bots when splitting the build step
  # from the testing step.
  add_custom_target(check-tensor-ir-build-only
    DEPENDS ${MLIR_TEST_DEPENDS}
  )

  add_lit_testsuite(check-tensor-ir "Running the TENSOR_IR regression tests"
    ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${MLIR_TEST_DEPENDS}
  )
  set_target_properties(check-tensor-ir PROPERTIES FOLDER "Tests")

endif()
