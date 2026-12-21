// The exp kernels of the radix-8 and radix-16 classes (roadmap R1.9, decision D19): from
// N = 2^18 the classes DIF8, DIT8, DIF16 and DIT16 compute the twiddle factors in registers
// instead of reading a weight table. The table of createComplexFFT picks one class per length,
// so this test calls each class of each backend directly. It checks all six transform
// functions (scales 1/N, 1, 1/sqrt(N)) against the direct sum, for lengths 2^18 to 2^21 (all
// remainders of log2(N) modulo 3 and 4), with one thread and with four.
#include "otfft_class_check.h"

// The AVX-512 backend's class is declared here, not in otfft_class_check.h: the other tests that include that
// header declare the namespace themselves (otfft_if.h must not be included twice in one namespace).
#ifdef OTFFT_WITH_AVX512
namespace OTFFT_AVX512
{
#include "otfft_if.h"
    namespace OTFFT_AVXDIT16 { extern std::unique_ptr<FFT_IF> instance(); }
}
#endif

namespace
{
    using OTFFT::test::checkClassLengths;
    using OTFFT::test::ClassTestThreads;

#define OTFFT_EXP_TEST_BACKEND(NS)                                                           \
    checkClassLengths(#NS " DIF8", NS::OTFFT_AVXDIF8::instance, 18, 21);                     \
    checkClassLengths(#NS " DIT8", NS::OTFFT_AVXDIT8::instance, 18, 21);                     \
    checkClassLengths(#NS " DIF16", NS::OTFFT_AVXDIF16::instance, 18, 21);                   \
    checkClassLengths(#NS " DIT16", NS::OTFFT_AVXDIT16::instance, 18, 21);

    // DIF16 and DIT16 below the exp kernels (D73): the serial switch, then the omp kernels (2^15 to 2^17, from
    // 2^14 for DIT16), whose dispatchers have cases only for the lengths that reach them
#define OTFFT_RADIX16_LOW_BACKEND(NS)                                                        \
    checkClassLengths(#NS " DIF16", NS::OTFFT_AVXDIF16::instance, 1, 17);                    \
    checkClassLengths(#NS " DIT16", NS::OTFFT_AVXDIT16::instance, 1, 17);

    void checkLowLengths()
    {
#ifdef OTFFT_WITH_SSE2
        OTFFT_RADIX16_LOW_BACKEND(OTFFT_SSE2)
#endif
#ifdef OTFFT_WITH_NEON
        OTFFT_RADIX16_LOW_BACKEND(OTFFT_NEON)
#endif
#ifdef OTFFT_WITH_AVX
        OTFFT_RADIX16_LOW_BACKEND(OTFFT_AVX)
#endif
#ifdef OTFFT_WITH_AVX2
        OTFFT_RADIX16_LOW_BACKEND(OTFFT_AVX2)
#endif
    }

    // DIF8 and DIT8 below the exp kernels (D74): the serial switch, then the omp kernels (2^16 and 2^17)
#define OTFFT_RADIX8_LOW_BACKEND(NS)                                                         \
    checkClassLengths(#NS " DIF8", NS::OTFFT_AVXDIF8::instance, 1, 17);                      \
    checkClassLengths(#NS " DIT8", NS::OTFFT_AVXDIT8::instance, 1, 17);

    void checkRadix8LowLengths()
    {
#ifdef OTFFT_WITH_SSE2
        OTFFT_RADIX8_LOW_BACKEND(OTFFT_SSE2)
#endif
#ifdef OTFFT_WITH_NEON
        OTFFT_RADIX8_LOW_BACKEND(OTFFT_NEON)
#endif
#ifdef OTFFT_WITH_AVX
        OTFFT_RADIX8_LOW_BACKEND(OTFFT_AVX)
#endif
#ifdef OTFFT_WITH_AVX2
        OTFFT_RADIX8_LOW_BACKEND(OTFFT_AVX2)
#endif
    }

    // SSE2 runs the radix-16 exp stages through one kernel with run-time n and s (D75); 2^22 and 2^23 add the
    // largest stage counts (s up to 2^19) to the 2^18 to 2^21 of checkAllBackends
    void checkSse2Large()
    {
#ifdef OTFFT_WITH_SSE2
        checkClassLengths("OTFFT_SSE2 DIF16", OTFFT_SSE2::OTFFT_AVXDIF16::instance, 22, 23);
        checkClassLengths("OTFFT_SSE2 DIT16", OTFFT_SSE2::OTFFT_AVXDIT16::instance, 22, 23);
#endif
#ifdef OTFFT_WITH_NEON
        checkClassLengths("OTFFT_NEON DIF16", OTFFT_NEON::OTFFT_AVXDIF16::instance, 22, 23);
        checkClassLengths("OTFFT_NEON DIT16", OTFFT_NEON::OTFFT_AVXDIT16::instance, 22, 23);
#endif
    }

    // AVX and AVX2 run the DIF16 exp stages through the run-time kernel too (D76)
    void checkAvxDif16Large()
    {
#ifdef OTFFT_WITH_AVX
        checkClassLengths("OTFFT_AVX DIF16", OTFFT_AVX::OTFFT_AVXDIF16::instance, 22, 23);
#endif
#ifdef OTFFT_WITH_AVX2
        checkClassLengths("OTFFT_AVX2 DIF16", OTFFT_AVX2::OTFFT_AVXDIF16::instance, 22, 23);
#endif
    }

    // AVX and AVX2 run the DIT16 exp stages through the run-time kernel too (D77)
    void checkAvxDit16Large()
    {
#ifdef OTFFT_WITH_AVX
        checkClassLengths("OTFFT_AVX DIT16", OTFFT_AVX::OTFFT_AVXDIT16::instance, 22, 23);
#endif
#ifdef OTFFT_WITH_AVX2
        checkClassLengths("OTFFT_AVX2 DIT16", OTFFT_AVX2::OTFFT_AVXDIT16::instance, 22, 23);
#endif
    }

    // DIF8 and DIT8 run the exp stages through the run-time kernel on SSE2, AVX and AVX2 (D78); 2^22 and 2^23
    // add the largest stage counts to the 2^18 to 2^21 of checkAllBackends
#define OTFFT_RADIX8_LARGE_BACKEND(NS)                                                       \
    checkClassLengths(#NS " DIF8", NS::OTFFT_AVXDIF8::instance, 22, 23);                     \
    checkClassLengths(#NS " DIT8", NS::OTFFT_AVXDIT8::instance, 22, 23);

    void checkRadix8Large()
    {
#ifdef OTFFT_WITH_SSE2
        OTFFT_RADIX8_LARGE_BACKEND(OTFFT_SSE2)
#endif
#ifdef OTFFT_WITH_NEON
        OTFFT_RADIX8_LARGE_BACKEND(OTFFT_NEON)
#endif
#ifdef OTFFT_WITH_AVX
        OTFFT_RADIX8_LARGE_BACKEND(OTFFT_AVX)
#endif
#ifdef OTFFT_WITH_AVX2
        OTFFT_RADIX8_LARGE_BACKEND(OTFFT_AVX2)
#endif
    }

    // The AVX-512 backend runs the DIT16 exp stages as radix-32 passes with 512-bit vectors (D96): the first stage
    // (s = 1) with four values of p at a time, the others through one kernel with run-time n and s, and a radix-16,
    // -8, -4 or -2 tail. 2^18 to 2^24 have every tail (log2(N) modulo 5 is 3, 4, 0, 1, 2, 3, 4 and the chain ends in
    // n = 8, 16, 32 (radix 16 then 2), 2, 4, 8, 16). Needs a CPU with AVX-512: the classes are called directly.
    void checkAvx512Dit16()
    {
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512())
        {
            checkClassLengths("OTFFT_AVX512 DIT16", OTFFT_AVX512::OTFFT_AVXDIT16::instance, 18, 24);
        }
#endif
    }

    void checkAllBackends()
    {
#ifdef OTFFT_WITH_SSE2
        OTFFT_EXP_TEST_BACKEND(OTFFT_SSE2)
#endif
#ifdef OTFFT_WITH_NEON
        OTFFT_EXP_TEST_BACKEND(OTFFT_NEON)
#endif
#ifdef OTFFT_WITH_AVX
        OTFFT_EXP_TEST_BACKEND(OTFFT_AVX)
#endif
#ifdef OTFFT_WITH_AVX2
        OTFFT_EXP_TEST_BACKEND(OTFFT_AVX2)
#endif
    }
}

TEST_SUITE("otfft_exp_test")
{

TEST_CASE("TestExpKernelsOneThread")
{
    ClassTestThreads threads(1);
    checkAllBackends();
}

TEST_CASE("TestExpKernelsFourThreads")
{
    ClassTestThreads threads(4);
    checkAllBackends();
}

TEST_CASE("TestAvx512Radix32OneThread")
{
    ClassTestThreads threads(1);
    checkAvx512Dit16();
}

TEST_CASE("TestAvx512Radix32FourThreads")
{
    ClassTestThreads threads(4);
    checkAvx512Dit16();
}

TEST_CASE("TestRadix16LowLengthsOneThread")
{
    ClassTestThreads threads(1);
    checkLowLengths();
}

TEST_CASE("TestRadix16LowLengthsFourThreads")
{
    ClassTestThreads threads(4);
    checkLowLengths();
}

TEST_CASE("TestRadix8LowLengthsOneThread")
{
    ClassTestThreads threads(1);
    checkRadix8LowLengths();
}

TEST_CASE("TestRadix8LowLengthsFourThreads")
{
    ClassTestThreads threads(4);
    checkRadix8LowLengths();
}

TEST_CASE("TestSse2RuntimeKernelsLargeOneThread")
{
    ClassTestThreads threads(1);
    checkSse2Large();
}

TEST_CASE("TestSse2RuntimeKernelsLargeFourThreads")
{
    ClassTestThreads threads(4);
    checkSse2Large();
}

TEST_CASE("TestAvxRuntimeDif16LargeOneThread")
{
    ClassTestThreads threads(1);
    checkAvxDif16Large();
}

TEST_CASE("TestAvxRuntimeDif16LargeFourThreads")
{
    ClassTestThreads threads(4);
    checkAvxDif16Large();
}

TEST_CASE("TestAvxRuntimeDit16LargeOneThread")
{
    ClassTestThreads threads(1);
    checkAvxDit16Large();
}

TEST_CASE("TestAvxRuntimeDit16LargeFourThreads")
{
    ClassTestThreads threads(4);
    checkAvxDit16Large();
}

TEST_CASE("TestRadix8LargeOneThread")
{
    ClassTestThreads threads(1);
    checkRadix8Large();
}

TEST_CASE("TestRadix8LargeFourThreads")
{
    ClassTestThreads threads(4);
    checkRadix8Large();
}

}
