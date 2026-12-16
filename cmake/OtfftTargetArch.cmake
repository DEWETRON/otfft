#
# The architecture the library is built for (decision D81).
#
# Sets OTFFT_TARGET_ARM64 and OTFFT_TARGET_X86. The compiler is asked, not CMAKE_SYSTEM_PROCESSOR, which names
# the build machine also when CMAKE_OSX_ARCHITECTURES or a Visual Studio platform selects another target.

if (APPLE)
  list(LENGTH CMAKE_OSX_ARCHITECTURES _OTFFT_ARCH_COUNT)
  if (_OTFFT_ARCH_COUNT GREATER 1)
    message(FATAL_ERROR
      "OTFFT cannot be built for several architectures at once (CMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}): "
      "each backend needs its own compiler flags. Build one architecture per build directory and join them with lipo.")
  endif()
endif()

include(CheckCXXSourceCompiles)

# not cached: the architecture can change in an existing build directory
unset(OTFFT_TARGET_ARM64 CACHE)
check_cxx_source_compiles("
#if !defined(__aarch64__) && !defined(__arm64__) && !defined(_M_ARM64)
#error not ARM64
#endif
int main() { return 0; }
" OTFFT_TARGET_ARM64)

unset(OTFFT_TARGET_X86 CACHE)
check_cxx_source_compiles("
#if !defined(__x86_64__) && !defined(__i386__) && !defined(_M_X64) && !defined(_M_IX86)
#error not x86
#endif
int main() { return 0; }
" OTFFT_TARGET_X86)
