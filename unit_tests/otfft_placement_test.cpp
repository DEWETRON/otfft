// The work buffer of the complex FFT is moved inside its allocation so that its distance to the
// input is a fixed value modulo 4096 bytes (roadmap R1.5, decision D31). The result must not depend
// on where the input is: the input is placed at every multiple of 32 bytes inside a page, the
// largest shift of the work buffer (4064 bytes) is among them. With the NEON backend the distance is a
// fixed value modulo 16384 bytes, the page size of Apple CPUs (D83).
#include "otfft.h"

#include "otfft_test_checks.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef OTFFT_WITH_SSE2
namespace OTFFT_SSE2 { bool realOwnWork(int n) noexcept; }
#endif
#ifdef OTFFT_WITH_NEON
namespace OTFFT_NEON { bool realOwnWork(int n) noexcept; }
#endif

namespace
{
#ifdef OTFFT_WITH_NEON
    const std::size_t PAGE = 16384;
#else
    const std::size_t PAGE = 4096;
#endif

    // A block of memory with room for the input at any offset 0, 32, ..., PAGE - 32 bytes.
    struct Block
    {
        explicit Block(std::size_t bytes) : p(OTFFT::simd_malloc(bytes + PAGE)) {}
        ~Block() { OTFFT::simd_free(p); }
        char* at(std::size_t offset) const { return static_cast<char*>(p) + offset; }
        void* p;
    };

    std::vector<OTFFT::complex_t> makeSignal(int n)
    {
        std::vector<OTFFT::complex_t> x(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) x[static_cast<std::size_t>(i)] = OTFFT::complex_t(((i * 7) % 11) - 5.0, ((i * 5) % 13) - 6.0);
        return x;
    }

    void checkLength(int n)
    {
        CAPTURE(n);
        const auto input = makeSignal(n);
        auto fft = OTFFT::Factory::createComplexFFT(n);

        auto reference = input;
        fft->fwd0(OTFFT::complex_vector{reference.data()});

        Block block(static_cast<std::size_t>(n) * sizeof(OTFFT::complex_t));
        for (std::size_t offset = 0; offset < PAGE; offset += 32)
        {
            CAPTURE(offset);
            auto* x = reinterpret_cast<OTFFT::complex_t*>(block.at(offset));
            std::copy(input.begin(), input.end(), x);
            fft->fwd0(OTFFT::complex_vector{x});
            double d = 0;
            for (int i = 0; i < n; ++i)
            {
                d = std::max(d, std::max(std::fabs(x[i].Re - reference[static_cast<std::size_t>(i)].Re),
                                         std::fabs(x[i].Im - reference[static_cast<std::size_t>(i)].Im)));
            }
            CHECK(d < 1e-9);

            // and back: inverse after forward gives n times the input
            fft->inv0(OTFFT::complex_vector{x});
            double e = 0;
            for (int i = 0; i < n; i += 13)
            {
                e = std::max(e, std::fabs(x[i].Re - n * input[static_cast<std::size_t>(i)].Re));
            }
            CHECK(e < 1e-6 * n);
        }
    }
}

TEST_SUITE("otfft_placement_test")
{

TEST_CASE("TestPowerOfTwoAtEveryPageOffset")
{
    for (int n : {64, 1024, 4096})
    {
        checkLength(n);
    }
}

TEST_CASE("TestMixedRadixAtEveryPageOffset")
{
    // a factor 2 before the odd factors (AVX passes), odd lengths, a first pass of radix 4 and 8
    for (int n : {96, 1000, 1260, 3840, 2520})
    {
        checkLength(n);
    }
}

TEST_CASE("TestBluesteinPathAtEveryPageOffset")
{
    // a prime factor above 100: the plan uses Bluestein, which has its own buffers
    for (int n : {1009, 2 * 1009})
    {
        checkLength(n);
    }
}

TEST_CASE("TestRealFftAndDctAtEveryPageOffset")
{
    // the real FFT and the DCT run a complex FFT on their own buffers
    const int n = 2048;
    std::vector<double> input(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) input[static_cast<std::size_t>(i)] = ((i * 7) % 11) - 5.0;
    auto dct = OTFFT::Factory::createDCT(n);
    auto reference = input;
    dct->fwd0(reference.data());

    Block block(static_cast<std::size_t>(n) * sizeof(double));
    for (std::size_t offset = 0; offset < PAGE; offset += 32)
    {
        CAPTURE(offset);
        auto* x = reinterpret_cast<double*>(block.at(offset));
        std::copy(input.begin(), input.end(), x);
        dct->fwd0(x);
        double d = 0;
        for (int i = 0; i < n; ++i) d = std::max(d, std::fabs(x[i] - reference[static_cast<std::size_t>(i)]));
        CHECK(d < 1e-9);
    }
}

// The complex FFT inside the real FFT has a work buffer of its own with the NEON backend for some lengths
// (D90, RFFT-16): the rule, per thread count.
TEST_CASE("TestRealOwnWorkRule")
{
#ifdef OTFFT_WITH_SSE2
    for (int n : {1 << 14, 1 << 18, 1 << 20}) CHECK_FALSE(OTFFT_SSE2::realOwnWork(n));
#endif
#ifdef OTFFT_WITH_NEON
#ifdef _OPENMP
    const int saved = omp_get_max_threads();
    for (int threads : {1, 2, 4, 10})
    {
        omp_set_num_threads(threads);
        CAPTURE(threads);
        // powers of two whose inner FFT runs on several threads: no buffer (D92)
        for (int n : {1 << 16, 1 << 18, 1 << 19, 1 << 20, 1 << 22}) { CAPTURE(n); CHECK(OTFFT_NEON::realOwnWork(n) == (threads == 1)); }
#endif
        // inner FFT TwoPhaseMixed: no buffer (D93)
        for (int n : {24576, 49152, 196608, 3 << 19}) { CAPTURE(n); CHECK_FALSE(OTFFT_NEON::realOwnWork(n)); }
        for (int n : {1 << 14, 1 << 15}) { CAPTURE(n); CHECK(OTFFT_NEON::realOwnWork(n)); }
        for (int n : {2, 4096, 8192, 24000, 100000, 1000000}) { CAPTURE(n); CHECK_FALSE(OTFFT_NEON::realOwnWork(n)); }
#ifdef _OPENMP
    }
    omp_set_num_threads(saved);
#endif
#endif
}

// The four forward and the four inverse functions of the real FFT against the complex FFT, at lengths on both
// sides of that rule and with the spectrum array at several places of a page.
TEST_CASE("TestRealFftAtPageOffsets")
{
#ifdef _OPENMP
    const int saved = omp_get_max_threads();
    for (int threads : {1, 4})
    {
        omp_set_num_threads(threads);
        CAPTURE(threads);
#endif
        for (int n : {8192, 16384, 24000, 49152, 65536, 1 << 20})
        {
            CAPTURE(n);
            const std::size_t size = static_cast<std::size_t>(n);
            std::vector<double> input(size), output(size);
            std::vector<OTFFT::complex_t> reference(size);
            for (int i = 0; i < n; ++i)
            {
                input[static_cast<std::size_t>(i)] = ((i * 7) % 11) - 5.0 + 0.25 * ((i * 3) % 5);
                reference[static_cast<std::size_t>(i)] = OTFFT::complex_t(input[static_cast<std::size_t>(i)], 0.0);
            }
            OTFFT::Factory::createComplexFFT(n)->fwd0(OTFFT::complex_vector{reference.data()});
            double largest = 0;
            for (const auto& z : reference) largest = std::max(largest, std::max(std::fabs(z.Re), std::fabs(z.Im)));

            auto rfft = OTFFT::Factory::createRealFFT(n);
            Block block(size * sizeof(OTFFT::complex_t));
            const double root = std::sqrt(static_cast<double>(n));
            for (std::size_t offset : {std::size_t(0), std::size_t(16), std::size_t(1728), PAGE / 2, PAGE - 32})
            {
                CAPTURE(offset);
                auto* const p = reinterpret_cast<OTFFT::complex_t*>(block.at(offset));
                OTFFT::complex_vector y{p};
                for (int function = 0; function < 4; ++function)
                {
                    CAPTURE(function);
                    double scale = 1.0;
                    switch (function)
                    {
                    case 0: rfft->fwd(input.data(), y);  scale = 1.0 / n; break;
                    case 1: rfft->fwd0(input.data(), y); break;
                    case 2: rfft->fwdu(input.data(), y); scale = 1.0 / root; break;
                    default: rfft->fwdn(input.data(), y); scale = 1.0 / n; break;
                    }
                    double worst = 0;
                    for (std::size_t k = 0; k < size; ++k)
                    {
                        worst = std::max(worst, std::max(std::fabs(p[k].Re - scale * reference[k].Re),
                                                         std::fabs(p[k].Im - scale * reference[k].Im)));
                    }
                    CHECK(worst < 1e-13 * scale * largest);
                    switch (function)
                    {
                    case 0: rfft->inv(y, output.data()); break;
                    case 1: rfft->invn(y, output.data()); break;
                    case 2: rfft->invu(y, output.data()); break;
                    default: rfft->inv0(y, output.data()); break;
                    }
                    double error = 0;
                    for (std::size_t i = 0; i < size; ++i) error = std::max(error, std::fabs(output[i] - input[i]));
                    CHECK(error < 1e-11);
                }
            }
        }
#ifdef _OPENMP
    }
    omp_set_num_threads(saved);
#endif
}

}
