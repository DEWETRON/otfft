#
# otfft unit tests

set(TEST_NAME otfft.${UNIT_TEST_SUFFIX})

set(UNIT_TEST_HEADERS
  otfft_test_checks.h
  otfft_test_utils.h
  otfft_class_check.h
  otfft_dft_check.h
)

set(UNIT_TEST_SOURCES
  test_module.cpp
  otfft_algorithm_table_test.cpp
  otfft_avx512_test.cpp
  otfft_backend_test.cpp
  otfft_basic_test.cpp
  otfft_bluestein_test.cpp
  otfft_dct_test.cpp
  otfft_exp_test.cpp
  otfft_mixed_avx_test.cpp
  otfft_omp_threshold_test.cpp
  otfft_placement_test.cpp
  otfft_find_peak_test.cpp
  otfft_fwd0from_test.cpp
  otfft_optimization_test.cpp
  otfft_prime_test.cpp
  otfft_radix35_test.cpp
  otfft_radix7_test.cpp
  otfft_realdit_test.cpp
  otfft_sixstep_test.cpp
  otfft_transform_test.cpp
  otfft_tuning_test.cpp
  otfft_twophase_test.cpp
  otfft_twophasemixed_test.cpp
)

add_executable(${TEST_NAME}
  ${UNIT_TEST_HEADERS}
  ${UNIT_TEST_SOURCES}
)

target_include_directories(${TEST_NAME} SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party
)

# otfft_tuning_test.cpp reads the internal lookup of the loaded tuning (D22)
target_include_directories(${TEST_NAME} PRIVATE
  ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(${TEST_NAME}
  otfft
)

SetStandardLinkLibrariesForTest(${TEST_NAME})
SetPlatformSpecificOptimizationFlagsForTarget(${TEST_NAME})

#
# add this to Visual Studio group UnitTests
set_target_properties(${TEST_NAME} PROPERTIES FOLDER "3rd_party/unit_tests")

add_test(NAME ${TEST_NAME}
  COMMAND ${TEST_NAME}
)

#
# The C interface test (OTFFT_BUILD_C_API=ON): a plain C program, run by ctest
if (OTFFT_BUILD_C_API)
  add_executable(otfft_c_api_test otfft_c_api_test.c)
  target_link_libraries(otfft_c_api_test otfft_c)
  if (UNIX)
    target_link_libraries(otfft_c_api_test m)
  endif()
  set_target_properties(otfft_c_api_test PROPERTIES FOLDER "3rd_party/unit_tests")
  add_test(NAME otfft_c_api_test COMMAND otfft_c_api_test)

  # the thread count per plan: run with 8 OpenMP threads set for the process (D84)
  add_executable(otfft_c_threads_test otfft_c_threads_test.c)
  target_link_libraries(otfft_c_threads_test otfft_c)
  if (UNIX)
    target_link_libraries(otfft_c_threads_test m)
  endif()
  set_target_properties(otfft_c_threads_test PROPERTIES FOLDER "3rd_party/unit_tests")
  add_test(NAME otfft_c_threads_test COMMAND otfft_c_threads_test)
  set_tests_properties(otfft_c_threads_test PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=8")

  # which lengths use threads (CFFT-11): one process per length, run with 8 OpenMP threads (D88)
  add_executable(otfft_c_threadprobe otfft_c_threadprobe.c)
  target_link_libraries(otfft_c_threadprobe otfft_c)
  set_target_properties(otfft_c_threadprobe PROPERTIES FOLDER "3rd_party/unit_tests")
  foreach(probe "complex;1024;none" "complex;30000;none" "complex;4194304;some" "real;1024;none" "real;60000;none" "real;4194304;some")
    list(GET probe 0 probe_kind)
    list(GET probe 1 probe_n)
    list(GET probe 2 probe_expect)
    add_test(NAME otfft_c_threadprobe_${probe_kind}_${probe_n} COMMAND otfft_c_threadprobe ${probe_kind} ${probe_n} auto ${probe_expect})
    set_tests_properties(otfft_c_threadprobe_${probe_kind}_${probe_n} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=8" SKIP_RETURN_CODE 77)
  endforeach()
endif()
