cmake_minimum_required(VERSION 3.18)
project(llm_cpu_sgemm_baseline LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(BLAS_BACKEND "openblas" CACHE STRING "BLAS backend: openblas or mkl")
set_property(CACHE BLAS_BACKEND PROPERTY STRINGS openblas mkl)

add_executable(llm_cpu_sgemm_sweep src/llm_cpu_sgemm_sweep.cpp)
target_compile_options(llm_cpu_sgemm_sweep PRIVATE -O3 -march=native)
target_compile_definitions(llm_cpu_sgemm_sweep PRIVATE CPU_BLAS_BACKEND="${BLAS_BACKEND}")

if(BLAS_BACKEND STREQUAL "openblas")
  find_path(CBLAS_INCLUDE_DIR
    NAMES cblas.h
    PATHS
      /usr/include/x86_64-linux-gnu/openblas-pthread
      /usr/include/x86_64-linux-gnu
      /usr/local/include)
  find_library(BLAS_LIBRARY NAMES openblas)
  if(NOT CBLAS_INCLUDE_DIR OR NOT BLAS_LIBRARY)
    message(FATAL_ERROR "OpenBLAS headers/library not found")
  endif()
  target_include_directories(llm_cpu_sgemm_sweep PRIVATE "${CBLAS_INCLUDE_DIR}")
  target_link_libraries(llm_cpu_sgemm_sweep PRIVATE "${BLAS_LIBRARY}")
elseif(BLAS_BACKEND STREQUAL "mkl")
  find_path(MKL_INCLUDE_DIR NAMES mkl_cblas.h PATHS ENV MKLROOT PATH_SUFFIXES include)
  find_library(MKL_RT_LIBRARY NAMES mkl_rt libmkl_rt.so.3 PATHS ENV MKLROOT PATH_SUFFIXES lib lib/intel64)
  if(NOT MKL_INCLUDE_DIR OR NOT MKL_RT_LIBRARY)
    message(FATAL_ERROR "MKL headers/library not found; set MKLROOT or install oneMKL")
  endif()
  target_compile_definitions(llm_cpu_sgemm_sweep PRIVATE USE_MKL)
  target_include_directories(llm_cpu_sgemm_sweep PRIVATE "${MKL_INCLUDE_DIR}")
  target_link_libraries(llm_cpu_sgemm_sweep PRIVATE "${MKL_RT_LIBRARY}" dl pthread m)
  get_filename_component(MKL_LIBRARY_DIR "${MKL_RT_LIBRARY}" DIRECTORY)
  set_target_properties(llm_cpu_sgemm_sweep PROPERTIES BUILD_RPATH "${MKL_LIBRARY_DIR}")
else()
  message(FATAL_ERROR "Unsupported BLAS_BACKEND=${BLAS_BACKEND}")
endif()
