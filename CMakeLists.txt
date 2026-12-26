cmake_minimum_required(VERSION 3.15)
project(NeuralWrapper VERSION 0.6.0 LANGUAGES C CXX)

include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# -----------------------
# Global Settings
# -----------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Makefile and Ninja generators ignore `--config Release` and build without optimisation unless
# a build type is set, so default to Release.
get_property(NNW_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT NNW_MULTI_CONFIG AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include_directories(${PROJECT_SOURCE_DIR}/include)

# -----------------------
# Source Files
# -----------------------
file(GLOB_RECURSE LIB_SRCS CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp
)

# -----------------------
# Library Target
# -----------------------
# Optional GPU backend (WebGPU). Native builds link wgpu-native; WebAssembly builds use
# Emscripten's emdawnwebgpu port and JSPI so the module can wait for the browser's GPU. Off by
# default; the CPU path is always kept and used as the fallback.
option(NNW_ENABLE_WEBGPU "Accelerate dense/conv layers with WebGPU" OFF)

if(EMSCRIPTEN)
  message(STATUS "Building for WebAssembly")

  # Common link options for both JS and MJS targets
  set(WASM_COMMON_LINK_OPTIONS
    "-O3"
    "-sWASM=1"
    "-sALLOW_MEMORY_GROWTH=1"
    "-sEXPORTED_FUNCTIONS=@${CMAKE_CURRENT_SOURCE_DIR}/exported_functions.json"
    "-sEXPORTED_RUNTIME_METHODS=['HEAPF32','HEAPU8','HEAP32','HEAPU32','ccall','cwrap','FS','UTF8ToString','getExceptionMessage','addFunction','removeFunction']"
    "-sALLOW_TABLE_GROWTH=1"
    "--no-entry"
  )
  # JavaScript-based exceptions (-fexceptions) route every try/catch through JS invoke_ shims,
  # which cannot coexist with JSPI suspension; the GPU build uses WebAssembly exceptions.
  set(NNW_WASM_EH "-fexceptions")

  set(NNW_WASM_NAME "nn")
  set(NNW_WASM_GPU_COMPILE "")
  if(NNW_ENABLE_WEBGPU)
    set(NNW_WASM_EH "-fwasm-exceptions")
    # A separate artifact (nn_gpu*): every export that can wait for the GPU returns a Promise.
    set(NNW_WASM_NAME "nn_gpu")
    set(NNW_WASM_GPU_COMPILE "--use-port=emdawnwebgpu")
    list(APPEND WASM_COMMON_LINK_OPTIONS
      "--use-port=emdawnwebgpu"
      "-sJSPI"
      "-sJSPI_EXPORTS=@${CMAKE_CURRENT_SOURCE_DIR}/exported_jspi_functions.json"
    )
  endif()

  # 1. Legacy Target (CommonJS - nn.js)
  add_executable(nn ${LIB_SRCS})
  set_target_properties(nn PROPERTIES
    OUTPUT_NAME "${NNW_WASM_NAME}"
    PREFIX ""
    SUFFIX ".js"
  )
  target_compile_options(nn PRIVATE -O3 ${NNW_WASM_EH} ${NNW_WASM_GPU_COMPILE})
  if(NNW_ENABLE_WEBGPU)
    target_compile_definitions(nn PRIVATE NNW_ENABLE_WEBGPU=1)
  endif()
  target_link_options(nn PRIVATE
    ${WASM_COMMON_LINK_OPTIONS}
    ${NNW_WASM_EH}
    "-sMODULARIZE=1"
    "-sEXPORT_NAME=createNNModule"
  )

  set_property(TARGET nn APPEND PROPERTY LINK_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/exported_functions.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/exported_jspi_functions.json")

  # 2. Modern Target (ES Module - nn.mjs)
  add_executable(nn_mjs ${LIB_SRCS})
  set_target_properties(nn_mjs PROPERTIES
    OUTPUT_NAME "${NNW_WASM_NAME}_esm"
    PREFIX ""
    SUFFIX ".mjs"
  )
  target_compile_options(nn_mjs PRIVATE -O3 ${NNW_WASM_EH} ${NNW_WASM_GPU_COMPILE})
  if(NNW_ENABLE_WEBGPU)
    target_compile_definitions(nn_mjs PRIVATE NNW_ENABLE_WEBGPU=1)
  endif()
  target_link_options(nn_mjs PRIVATE
    ${WASM_COMMON_LINK_OPTIONS}
    ${NNW_WASM_EH}
    "-sEXPORT_ES6=1"
    "-sUSE_ES6_IMPORT_META=1"
  )
  set_property(TARGET nn_mjs APPEND PROPERTY LINK_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/exported_functions.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/exported_jspi_functions.json")

else()
  message(STATUS "Building native library")

  if(MSVC)
    set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
  endif()

  add_library(nn SHARED ${LIB_SRCS})
  target_compile_features(nn PUBLIC cxx_std_17)
  target_include_directories(nn PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  )

  set_target_properties(nn PROPERTIES
    OUTPUT_NAME "nn"
    PREFIX ""
  )

  target_compile_options(nn PRIVATE
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>
  )

  # Optional GPU backend (WebGPU through wgpu-native). Off by default; the CPU path is always
  # kept and used as the fallback when no suitable device exists.
  if(NNW_ENABLE_WEBGPU)
    set(WGPU_NATIVE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/wgpu-native" CACHE PATH
        "Directory with the wgpu-native release (include/ and lib/)")
    find_library(WGPU_NATIVE_LIB NAMES libwgpu_native.a wgpu_native
                 PATHS "${WGPU_NATIVE_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
    target_include_directories(nn PRIVATE "${WGPU_NATIVE_DIR}/include")
    target_compile_definitions(nn PRIVATE NNW_ENABLE_WEBGPU=1)
    if(APPLE)
      message(FATAL_ERROR "NNW_ENABLE_WEBGPU is not supported on macOS yet")
    elseif(WIN32)
      # wgpu-native is a Rust static library. It embeds most Windows import stubs and only asks
      # the linker for these (plus the default ones such as kernel32).
      target_link_libraries(nn PRIVATE "${WGPU_NATIVE_LIB}" ws2_32 userenv ntdll bcrypt advapi32)
    else()
      target_link_libraries(nn PRIVATE "${WGPU_NATIVE_LIB}" ${CMAKE_DL_LIBS} m pthread)
    endif()
  endif()

  # -----------------------
  # Examples
  # -----------------------
option(BUILD_EXAMPLES "Build example executables" ON)
option(NNW_ENABLE_SIMD "Enable SIMD kernels when supported" ON)
  if(NNW_ENABLE_SIMD)
    target_compile_definitions(nn PRIVATE NNW_ENABLE_SIMD=1)
  endif()

  if(BUILD_EXAMPLES)
    add_executable(nnw_c_examples examples/c/nnw_examples.c)
    target_link_libraries(nnw_c_examples PRIVATE nn)
    if(UNIX)
      target_link_libraries(nnw_c_examples PRIVATE m)
    endif()

    add_executable(nnw_cpp_examples examples/cpp/nnw_examples.cpp)
    target_link_libraries(nnw_cpp_examples PRIVATE nn)
  endif()

  option(BUILD_TESTS "Build NNW tests" ON)
  if(BUILD_TESTS)
    add_executable(nn_checkpoint_exchange tests/bindings/checkpoint_exchange.cpp)
    target_link_libraries(nn_checkpoint_exchange PRIVATE nn)
    file(GLOB NNW_TEST_FILES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/*_tests.cpp)
    foreach(TEST_FILE ${NNW_TEST_FILES})
      get_filename_component(TEST_NAME ${TEST_FILE} NAME_WE)
      add_executable(nn_${TEST_NAME} ${TEST_FILE})
      target_link_libraries(nn_${TEST_NAME} PRIVATE nn)
      target_include_directories(nn_${TEST_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
      add_test(NAME nn_${TEST_NAME} COMMAND nn_${TEST_NAME})
    endforeach()
    # Small networks normally stay on the CPU; this test needs them on the GPU, when there is one.
    set_tests_properties(nn_gpu_training_tests PROPERTIES ENVIRONMENT NNW_GPU=force)
  endif()

  option(BUILD_BENCHMARKS "Build NNW benchmarks" OFF)
  if(BUILD_BENCHMARKS)
    add_library(nn_benchmark_scalar SHARED ${LIB_SRCS})
    add_library(nn_benchmark_simd SHARED ${LIB_SRCS})
    target_include_directories(nn_benchmark_scalar PRIVATE ${PROJECT_SOURCE_DIR}/include)
    target_include_directories(nn_benchmark_simd PRIVATE ${PROJECT_SOURCE_DIR}/include)
    target_compile_definitions(nn_benchmark_simd PRIVATE NNW_ENABLE_SIMD=1)

    add_executable(nn_tensor_benchmark_scalar benchmarks/tensor_benchmark.cpp)
    add_executable(nn_tensor_benchmark_simd benchmarks/tensor_benchmark.cpp)
    add_executable(nn_training_benchmark_scalar benchmarks/training_benchmark.cpp)
    add_executable(nn_training_benchmark_simd benchmarks/training_benchmark.cpp)
    target_link_libraries(nn_tensor_benchmark_scalar PRIVATE nn_benchmark_scalar)
    target_link_libraries(nn_tensor_benchmark_simd PRIVATE nn_benchmark_simd)
    target_link_libraries(nn_training_benchmark_scalar PRIVATE nn_benchmark_scalar)
    target_link_libraries(nn_training_benchmark_simd PRIVATE nn_benchmark_simd)
    target_compile_definitions(nn_tensor_benchmark_simd PRIVATE NNW_ENABLE_SIMD=1)
    target_compile_definitions(nn_training_benchmark_simd PRIVATE NNW_ENABLE_SIMD=1)
  endif()

  # -----------------------
  # Installation rules
  # -----------------------
  install(TARGETS nn
    EXPORT NNWTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION bin
  )
  install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(EXPORT NNWTargets
    FILE NNWTargets.cmake
    NAMESPACE NNW::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NNW
  )

  configure_package_config_file(
    ${PROJECT_SOURCE_DIR}/cmake/NNWConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/NNWConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NNW
  )
  write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/NNWConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
  )
  install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/NNWConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/NNWConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NNW
  )

endif()
