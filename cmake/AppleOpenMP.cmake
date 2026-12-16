#
# OpenMP with Apple's compiler (decision D81).
#
# Apple's clang understands OpenMP but brings no runtime, and find_package(OpenMP) does not find the one of
# Homebrew (brew install libomp), which is not in a default search path. This file sets the variables that
# find_package(OpenMP) reads. Values given on the command line are kept. -DOpenMP_ROOT=DIR names another libomp.

# (a build directory where find_package(OpenMP) failed before has NOTFOUND in the cache, which is not a value)
if (NOT APPLE OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang" OR OpenMP_CXX_FLAGS)
  return()
endif()

# Homebrew installs to /opt/homebrew on arm64 and to /usr/local on x86_64; take the one of the target
if (OTFFT_TARGET_ARM64)
  set(_OTFFT_LIBOMP_PREFIX /opt/homebrew/opt/libomp)
else()
  set(_OTFFT_LIBOMP_PREFIX /usr/local/opt/libomp)
endif()

find_path(OTFFT_LIBOMP_INCLUDE_DIR omp.h
  HINTS ${OpenMP_ROOT} $ENV{OpenMP_ROOT} ${_OTFFT_LIBOMP_PREFIX} PATH_SUFFIXES include)
find_library(OTFFT_LIBOMP_LIBRARY omp
  HINTS ${OpenMP_ROOT} $ENV{OpenMP_ROOT} ${_OTFFT_LIBOMP_PREFIX} PATH_SUFFIXES lib)

if (NOT OTFFT_LIBOMP_INCLUDE_DIR OR NOT OTFFT_LIBOMP_LIBRARY)
  message(FATAL_ERROR
    "OpenMP runtime not found. Apple's compiler does not bring one: run 'brew install libomp', "
    "or give the directory of another libomp with -DOpenMP_ROOT=DIR.")
endif()

foreach(_lang C CXX)
  set(OpenMP_${_lang}_FLAGS "-Xpreprocessor -fopenmp -I${OTFFT_LIBOMP_INCLUDE_DIR}")
  set(OpenMP_${_lang}_LIB_NAMES omp)
endforeach()
set(OpenMP_omp_LIBRARY ${OTFFT_LIBOMP_LIBRARY})
