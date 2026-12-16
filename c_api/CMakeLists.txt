#
# otfft_c: the C interface (OTFFT_BUILD_C_API=ON, decision D79).
#
# A shared library by default (OTFFT_C_SHARED=ON), a static one otherwise. The shared library
# exports the functions of otfft_c.h and nothing else: __declspec(dllexport) on Windows, a
# version script on Linux, an export list on macOS. The static OTFFT libraries are built
# position independent for it (set in the top level CMakeLists.txt).

file(STRINGS ${PROJECT_SOURCE_DIR}/version_info/MajorVersion.h _OTFFT_C_VERSION_LINES REGEX "#define +VERSION_(MAJOR|MINOR) ")
string(REGEX REPLACE ".*VERSION_MAJOR +([0-9]+).*" "\\1" _OTFFT_C_MAJOR "${_OTFFT_C_VERSION_LINES}")
string(REGEX REPLACE ".*VERSION_MINOR +([0-9]+).*" "\\1" _OTFFT_C_MINOR "${_OTFFT_C_VERSION_LINES}")
set(OTFFT_C_VERSION "${_OTFFT_C_MAJOR}.${_OTFFT_C_MINOR}")

if (OTFFT_C_SHARED)
  set(_OTFFT_C_TYPE SHARED)
else()
  set(_OTFFT_C_TYPE STATIC)
endif()

add_library(otfft_c ${_OTFFT_C_TYPE} otfft_c.cpp otfft_c.h)
target_include_directories(otfft_c PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(otfft_c PRIVATE otfft)
target_compile_definitions(otfft_c PRIVATE otfft_c_BUILDING OTFFT_C_VERSION_STRING="${OTFFT_C_VERSION}")
if (NOT OTFFT_C_SHARED)
  target_compile_definitions(otfft_c PUBLIC OTFFT_C_STATIC)
endif()
set_target_properties(otfft_c PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)

if (OTFFT_C_SHARED)
  if (APPLE)
    target_link_options(otfft_c PRIVATE -Wl,-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/otfft_c.exp)
  elseif (UNIX)
    target_link_options(otfft_c PRIVATE -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/otfft_c.map)
  endif()
  if (UNIX)
    target_link_libraries(otfft_c PRIVATE pthread)
  endif()
endif()

if (CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  install(TARGETS otfft_c ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
  install(FILES otfft_c.h DESTINATION include)
endif()
