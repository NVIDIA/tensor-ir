# Fetch and build the StableHLO and CHLO dialects for TensorIR, reusing
# parent-project targets when already present in the build.

include_guard(GLOBAL)

include("${CMAKE_CURRENT_LIST_DIR}/TensorIRDependencyPins.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/TensorIRFetchContent.cmake")

set(TENSOR_IR_STABLEHLO_SOURCE_URL ""
    CACHE STRING "Override the pinned StableHLO source archive URL")
set(TENSOR_IR_STABLEHLO_GIT_REPOSITORY ""
    CACHE STRING
    "Fetch the pinned StableHLO commit from this Git repository instead of a source archive")

# Makes the `StablehloOps` and `ChloOps` dialect libraries available to
# TensorIR. The VHLO dialect (serialized portable artifacts) is not linked.
#
# Only the dialect, transforms, and Linalg conversion subdirectories are added
# with EXCLUDE_FROM_ALL so StableHLO's tools, tests, Python bindings, and C++
# builder (whose custom `mlir_builder_tblgen` tool does not cross-compile under
# CMake < 3.21 / CMP0126 OLD) are not configured or attached to `mlir-headers`.
function(tensor_ir_fetch_stablehlo)
  if(TARGET StablehloOps AND TARGET ChloOps)
    return()
  endif()
  if(TARGET StablehloOps OR TARGET ChloOps)
    message(FATAL_ERROR
      "tensor_ir_fetch_stablehlo() requires both StablehloOps and ChloOps, or neither")
  endif()

  if(TENSOR_IR_STABLEHLO_SOURCE_URL)
    set(fetch_content_args
        URL "${TENSOR_IR_STABLEHLO_SOURCE_URL}"
        URL_HASH "SHA256=${TENSOR_IR_PINNED_STABLEHLO_ARCHIVE_SHA256}")
  elseif(TENSOR_IR_STABLEHLO_GIT_REPOSITORY)
    set(fetch_content_args
        GIT_REPOSITORY "${TENSOR_IR_STABLEHLO_GIT_REPOSITORY}"
        GIT_TAG "${TENSOR_IR_PINNED_STABLEHLO_COMMIT}")
  else()
    set(fetch_content_args
        URL "https://github.com/openxla/stablehlo/archive/${TENSOR_IR_PINNED_STABLEHLO_COMMIT}.tar.gz"
        URL_HASH "SHA256=${TENSOR_IR_PINNED_STABLEHLO_ARCHIVE_SHA256}")
  endif()

  message(STATUS "Fetching StableHLO ${TENSOR_IR_PINNED_STABLEHLO_COMMIT}")
  # Populate without adding StableHLO's top-level CMakeLists.txt (`docs` has no
  # CMakeLists.txt, so FetchContent_MakeAvailable populates only).
  tensor_ir_fetch_content(
    tensor_ir_stablehlo stablehlo_source_dir stablehlo_binary_dir
    POPULATE_ONLY
    SOURCE_SUBDIR docs
    FETCH_CONTENT_ARGS ${fetch_content_args})

  if(NOT EXISTS "${stablehlo_source_dir}/stablehlo/dialect/CMakeLists.txt")
    message(FATAL_ERROR
      "Fetched StableHLO source does not contain stablehlo/dialect/CMakeLists.txt: "
      "${stablehlo_source_dir}")
  endif()

  # StableHLO declares its libraries with add_mlir_*_library(). Restore MLIR's
  # global export and aggregation lists so StableHLO stays out of libMLIR and
  # parent-project export checks, and keep install rules disabled.
  set(global_lists
      MLIR_ALL_LIBS
      MLIR_CONVERSION_LIBS
      MLIR_DIALECT_LIBS
      MLIR_EXPORTS
      MLIR_EXTENSION_LIBS
      MLIR_LLVM_LINK_COMPONENTS
      MLIR_STATIC_LIBS
      MLIR_TRANSLATION_LIBS)
  foreach(list_name IN LISTS global_lists)
    get_property(saved_${list_name} GLOBAL PROPERTY ${list_name})
  endforeach()
  set(LLVM_INSTALL_TOOLCHAIN_ONLY ON)

  # Subdirectories inherit caller directory properties; scope StableHLO's
  # include paths and warning suppression strictly to the added directories.
  get_directory_property(saved_include_dirs INCLUDE_DIRECTORIES)
  get_directory_property(saved_compile_options COMPILE_OPTIONS)
  get_directory_property(saved_compile_definitions COMPILE_DEFINITIONS)

  include_directories(SYSTEM "${stablehlo_source_dir}" "${stablehlo_binary_dir}")
  # Keep these QCC diagnostics visible while building the pinned dependency.
  add_compile_options(
    $<$<CXX_COMPILER_ID:GNU,Clang>:-w>
    $<$<COMPILE_LANG_AND_ID:CXX,QCC>:-Wno-error=redundant-move>
    $<$<COMPILE_LANG_AND_ID:CXX,QCC>:-Wno-error=stringop-overflow>
    $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
  if(MSVC)
    add_compile_definitions(_USE_MATH_DEFINES)
  endif()

  set(STABLEHLO_SOURCE_DIR "${stablehlo_source_dir}")
  set(STABLEHLO_BINARY_DIR "${stablehlo_binary_dir}")
  foreach(subdir IN ITEMS dialect transforms conversions/linalg/transforms)
    add_subdirectory("${stablehlo_source_dir}/stablehlo/${subdir}"
                     "${stablehlo_binary_dir}/stablehlo/${subdir}"
                     EXCLUDE_FROM_ALL)
  endforeach()

  set_property(DIRECTORY PROPERTY INCLUDE_DIRECTORIES "${saved_include_dirs}")
  set_property(DIRECTORY PROPERTY COMPILE_OPTIONS "${saved_compile_options}")
  set_property(DIRECTORY PROPERTY COMPILE_DEFINITIONS "${saved_compile_definitions}")

  foreach(list_name IN LISTS global_lists)
    set_property(GLOBAL PROPERTY ${list_name} ${saved_${list_name}})
  endforeach()

  foreach(target StablehloOps ChloOps)
    target_include_directories(${target} SYSTEM INTERFACE
      "$<BUILD_INTERFACE:${stablehlo_source_dir}>"
      "$<BUILD_INTERFACE:${stablehlo_binary_dir}>")
  endforeach()
endfunction()
