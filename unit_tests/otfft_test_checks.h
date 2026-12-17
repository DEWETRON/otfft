// Copyright (C) DEWETRON GmbH 2017
#pragma once

// Test framework (doctest, vendored in third_party/doctest) plus the few
// numeric checks the tests use.

#include <doctest/doctest.h>

#include <cmath>
#include <cstddef>
#if defined(__aarch64__) || defined(_M_ARM64)
#include <stdlib.h>
#else
#include <xmmintrin.h>
#endif
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

namespace OTFFT
{
namespace test
{
    // False if the CPU cannot run the AVX-512 backend: tests that call its classes directly (not through
    // the dispatcher, which checks the CPU) must skip them there. MSVC has no __builtin_cpu_supports and
    // asks CPUID and XCR0, as the dispatcher in otfft.cpp does.
    inline bool runsAvx512()
    {
#if defined(__aarch64__) || defined(_M_ARM64)
        return false;
#elif defined(__GNUC__) || defined(__clang__)
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
               __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#elif defined(_MSC_VER)
        int info[4];
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuid(info, 1);
        const int fma_xsave_osxsave_avx = 0x1C001000;
        if ((info[2] & fma_xsave_osxsave_avx) != fma_xsave_osxsave_avx) return false;
        // the operating system saves the SSE, AVX, opmask and ZMM registers
        if ((_xgetbv(0) & 0xE6) != 0xE6) return false;
        __cpuidex(info, 7, 0);
        const unsigned avx2_f_dq_vl = 0x80030020u;
        return (static_cast<unsigned>(info[1]) & avx2_f_dq_vl) == avx2_f_dq_vl;
#else
        return false;
#endif
    }

    // 64-byte aligned memory, for the code paths that need more than simd_malloc gives on every backend
    inline void* aligned64Malloc(std::size_t size)
    {
#if defined(__aarch64__) || defined(_M_ARM64)
        void* p = nullptr;
        return posix_memalign(&p, 64, size) == 0 ? p : nullptr;
#else
        return _mm_malloc(size, 64);
#endif
    }

    inline void aligned64Free(void* p)
    {
#if defined(__aarch64__) || defined(_M_ARM64)
        free(p);
#else
        _mm_free(p);
#endif
    }

    // True when a and b differ by at most pct percent of *each* of them
    // (the same "strong" comparison Boost.Test's BOOST_CHECK_CLOSE used).
    inline bool close_pct(double a, double b, double pct)
    {
        if (a == b)
        {
            return true;
        }
        const double diff = std::fabs(a - b);
        const double tol = pct / 100.0;
        return diff <= tol * std::fabs(a) && diff <= tol * std::fabs(b);
    }
}
}

// |x| <= tol
#define CHECK_SMALL(x, tol) CHECK_MESSAGE(std::fabs(x) <= (tol), (x) << " is not small (tol " << (tol) << ")")

// a and b are equal within pct percent
#define CHECK_CLOSE_PCT(a, b, pct) \
    CHECK_MESSAGE(OTFFT::test::close_pct((a), (b), (pct)), (a) << " is not close to " << (b) << " (" << (pct) << "%)")
