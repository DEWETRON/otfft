// fwd0From of the serial Stockham classes (decision D67, spec CFFT-29, RFFT-14): below 2^14 DIF4, DIF8,
// DIF16 and the mixed radix class read the input of fwd0From in their first pass instead of a copy. Each
// class of each backend the CPU supports is checked against fwd0 of a copy, bit for bit, with the input
// left unchanged; lengths whose first pass is also the last, lengths from 2^14, and an input that is not
// aligned to the register width return false without writing anything. The real FFT, which uses
// fwd0From for its inner FFT, gives the same values for an aligned and a shifted input.
#include "otfft_class_check.h"

#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#define OTFFT_DECLARE_FROM_CLASSES                                                 \
    namespace OTFFT_AVXDIF4    { extern std::unique_ptr<FFT_IF> instance(); }     \
    namespace OTFFT_MixedRadix { extern std::unique_ptr<FFT_IF> instance(); }

#ifdef OTFFT_WITH_SSE2
namespace OTFFT_SSE2 { OTFFT_DECLARE_FROM_CLASSES }
#endif
#ifdef OTFFT_WITH_NEON
namespace OTFFT_NEON { OTFFT_DECLARE_FROM_CLASSES }
#endif
#ifdef OTFFT_WITH_AVX
namespace OTFFT_AVX { OTFFT_DECLARE_FROM_CLASSES }
#endif
#ifdef OTFFT_WITH_AVX2
namespace OTFFT_AVX2 { OTFFT_DECLARE_FROM_CLASSES }
#endif
#ifdef OTFFT_WITH_AVX512
namespace OTFFT_AVX512
{
#include "otfft_if.h"
    namespace OTFFT_AVXDIF8  { extern std::unique_ptr<FFT_IF> instance(); }
    namespace OTFFT_AVXDIF16 { extern std::unique_ptr<FFT_IF> instance(); }
    OTFFT_DECLARE_FROM_CLASSES
}
#endif

namespace
{
    using OTFFT::complex_t;
    using OTFFT::complex_vector;

    // n complex values (plus one spare), 64-byte aligned
    struct Aligned
    {
        complex_t* p;
        explicit Aligned(int n) : p(static_cast<complex_t*>(OTFFT::test::aligned64Malloc(sizeof(complex_t) * (n + 1)))) {}
        ~Aligned() { OTFFT::test::aligned64Free(p); }
        Aligned(const Aligned&) = delete;
        Aligned& operator=(const Aligned&) = delete;
    };

    void fill(complex_t* p, int n, unsigned seed)
    {
        std::mt19937 gen(seed);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        for (int i = 0; i < n; ++i) p[i] = complex_t(dist(gen), dist(gen));
    }

    // fwd0From of n values: true and equal to fwd0 of a copy when `expected`, else false and nothing
    // written; the input is unchanged either way. With `wide` (a backend with 256- or 512-bit registers)
    // an input shifted by one value (16 bytes) must give false too.
    template <class Make>
    void checkClass(const char* name, Make make, int n, bool expected, bool wide)
    {
        CAPTURE(name);
        CAPTURE(n);
        auto obj = make();
        obj->setup(n);
        Aligned src(n), copy(n), a(n), b(n), w1(n), w2(n);
        fill(src.p, n, 17u + static_cast<unsigned>(n));
        for (int i = 0; i < n; ++i) { copy.p[i] = src.p[i]; b.p[i] = src.p[i]; a.p[i] = complex_t(7, 7); }

        const bool took = obj->fwd0From(src.p, complex_vector{a.p}, complex_vector{w1.p});
        CHECK(took == expected);
        bool untouched = true;
        for (int i = 0; i < n; ++i)
            untouched = untouched && src.p[i].Re == copy.p[i].Re && src.p[i].Im == copy.p[i].Im;
        CHECK(untouched);
        if (took)
        {
            obj->fwd0(complex_vector{b.p}, complex_vector{w2.p});
            bool same = true;
            for (int i = 0; i < n; ++i)
                same = same && a.p[i].Re == b.p[i].Re && a.p[i].Im == b.p[i].Im;
            CHECK(same);
        }
        else
        {
            CHECK((a.p[0].Re == 7 && a.p[n - 1].Im == 7));
        }

        if (wide && expected)
        {
            // the same values one complex further on: 16-byte aligned only
            Aligned shifted(n + 1);
            for (int i = 0; i < n; ++i) shifted.p[i + 1] = src.p[i];
            for (int i = 0; i < n; ++i) a.p[i] = complex_t(7, 7);
            CHECK_FALSE(obj->fwd0From(shifted.p + 1, complex_vector{a.p}, complex_vector{w1.p}));
            CHECK((a.p[0].Re == 7 && a.p[n - 1].Im == 7));
        }
    }

    template <class Make4, class Make8, class Make16, class MakeMixed>
    void checkBackend(const char* name, Make4 dif4, Make8 dif8, Make16 dif16, MakeMixed mixed, bool wide)
    {
        CAPTURE(name);
        // DIF4 from 8, DIF8 from 16, DIF16 from 32, all below 2^14
        for (int n : {8, 16, 64, 1024, 8192}) checkClass("DIF4", dif4, n, true, wide);
        for (int n : {16, 32, 512, 8192}) checkClass("DIF8", dif8, n, true, wide);
        for (int n : {32, 64, 2048, 8192}) checkClass("DIF16", dif16, n, true, wide);
        for (int n : {6, 10, 21, 22, 33, 48, 160, 480, 1000, 3000, 10080}) checkClass("mixed", mixed, n, true, wide);
        // the first pass would also be the last, or the length is 2^14 or more: the caller copies
        checkClass("DIF4", dif4, 4, false, wide);
        checkClass("DIF8", dif8, 8, false, wide);
        checkClass("DIF16", dif16, 16, false, wide);
        for (int n : {1 << 14, 1 << 15}) {
            checkClass("DIF4", dif4, n, false, wide);
            checkClass("DIF8", dif8, n, false, wide);
            checkClass("DIF16", dif16, n, false, wide);
        }
        for (int n : {5, 7, 8, 11, 13, 16384, 20160}) checkClass("mixed", mixed, n, false, wide);
    }

}

TEST_CASE("TestSerialClassesFwd0FromSeparateInput")
{
#ifdef OTFFT_WITH_SSE2
    checkBackend("OTFFT_SSE2", OTFFT_SSE2::OTFFT_AVXDIF4::instance, OTFFT_SSE2::OTFFT_AVXDIF8::instance,
                 OTFFT_SSE2::OTFFT_AVXDIF16::instance, OTFFT_SSE2::OTFFT_MixedRadix::instance, false);
#endif
#ifdef OTFFT_WITH_NEON
    checkBackend("OTFFT_NEON", OTFFT_NEON::OTFFT_AVXDIF4::instance, OTFFT_NEON::OTFFT_AVXDIF8::instance,
                 OTFFT_NEON::OTFFT_AVXDIF16::instance, OTFFT_NEON::OTFFT_MixedRadix::instance, false);
#endif
#ifdef OTFFT_WITH_AVX
    checkBackend("OTFFT_AVX", OTFFT_AVX::OTFFT_AVXDIF4::instance, OTFFT_AVX::OTFFT_AVXDIF8::instance,
                 OTFFT_AVX::OTFFT_AVXDIF16::instance, OTFFT_AVX::OTFFT_MixedRadix::instance, true);
#endif
#ifdef OTFFT_WITH_AVX2
    checkBackend("OTFFT_AVX2", OTFFT_AVX2::OTFFT_AVXDIF4::instance, OTFFT_AVX2::OTFFT_AVXDIF8::instance,
                 OTFFT_AVX2::OTFFT_AVXDIF16::instance, OTFFT_AVX2::OTFFT_MixedRadix::instance, true);
#endif
#ifdef OTFFT_WITH_AVX512
    // the AVX-512 classes are called directly here, so the test itself must know whether the CPU runs them
    if (OTFFT::test::runsAvx512())
        checkBackend("OTFFT_AVX512", OTFFT_AVX512::OTFFT_AVXDIF4::instance, OTFFT_AVX512::OTFFT_AVXDIF8::instance,
                 OTFFT_AVX512::OTFFT_AVXDIF16::instance, OTFFT_AVX512::OTFFT_MixedRadix::instance, true);
#endif
}

TEST_CASE("TestRealFftShiftedInputMatchesAligned")
{
    // the inner FFT reads an aligned input directly and copies a shifted one (D67): same values
    for (int n : {64, 256, 1000, 1024, 3000, 4096, 16384})
    {
        CAPTURE(n);
        auto rfft = OTFFT::Factory::createRealFFT(n);
        std::vector<double> in(static_cast<std::size_t>(n));
        std::mt19937 gen(5u + static_cast<unsigned>(n));
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        for (double& v : in) v = dist(gen);
        double* raw = static_cast<double*>(OTFFT::test::aligned64Malloc(sizeof(double) * (n + 2)));
        Aligned y1(n), y2(n);
        for (int i = 0; i < n; ++i) raw[i] = in[i];
        rfft->fwd0(raw, complex_vector{y1.p});
        for (int i = n - 1; i >= 0; --i) raw[i + 2] = in[i];   // 16 bytes on
        rfft->fwd0(raw + 2, complex_vector{y2.p});
        bool same = true;
        for (int i = 0; i < n; ++i) same = same && y1.p[i].Re == y2.p[i].Re && y1.p[i].Im == y2.p[i].Im;
        CHECK(same);
        OTFFT::test::aligned64Free(raw);
    }
}
