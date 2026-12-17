// The forward real FFT by decimation in time (RealDIT, decisions D50, D60 and D93, spec RFFT-11): with
// the AVX2 and AVX-512 backends and one OpenMP thread, N = 2^20 and 2^21 use it. Its whole spectrum (all N bins)
// is compared with the complex FFT of the same data for the four forward functions; the default rule is
// checked per backend.
#include "otfft.h"

#include "otfft_test_checks.h"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef OTFFT_WITH_SSE2
namespace OTFFT_SSE2 { bool selectedRealDIT(int n) noexcept; }
#endif
#ifdef OTFFT_WITH_NEON
namespace OTFFT_NEON { bool selectedRealDIT(int n) noexcept; }
#endif
#ifdef OTFFT_WITH_AVX
namespace OTFFT_AVX { bool selectedRealDIT(int n) noexcept; }
#endif
#ifdef OTFFT_WITH_AVX2
namespace OTFFT_AVX2 { bool selectedRealDIT(int n) noexcept; }
#endif
#ifdef OTFFT_WITH_AVX512
namespace OTFFT_AVX512 { bool selectedRealDIT(int n) noexcept; }
#endif

namespace
{
    struct ThreadCount
    {
#ifdef _OPENMP
        int saved = omp_get_max_threads();
        explicit ThreadCount(int n) { omp_set_num_threads(n); }
        ~ThreadCount() { omp_set_num_threads(saved); }
#else
        explicit ThreadCount(int) {}
#endif
    };

    std::vector<double> makeRealSignal(int n)
    {
        std::vector<double> x(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) x[static_cast<std::size_t>(i)] = std::sin(0.01 * i) + ((i * 7) % 11) - 5.0 + 0.25 * ((i * 3) % 5);
        return x;
    }

    std::vector<OTFFT::complex_t> referenceSpectrum(const std::vector<double>& input)
    {
        const int n = static_cast<int>(input.size());
        std::vector<OTFFT::complex_t> reference(input.size());
        for (int i = 0; i < n; ++i) reference[static_cast<std::size_t>(i)] = OTFFT::complex_t(input[static_cast<std::size_t>(i)], 0.0);
        ThreadCount one(1);
        OTFFT::Factory::createComplexFFT(n)->fwd0(OTFFT::complex_vector{reference.data()});
        return reference;
    }

    // the worst difference over all N bins of one forward function (0 fwd, 1 fwd0, 2 fwdu, 3 fwdn),
    // relative to the largest value of the scaled reference
    double worstError(const OTFFT::RealFFTPtr& rfft, int function, const std::vector<double>& input,
                      const std::vector<OTFFT::complex_t>& reference)
    {
        const int n = static_cast<int>(input.size());
        std::vector<OTFFT::complex_t> spectrum(static_cast<std::size_t>(n), OTFFT::complex_t(1e300, 1e300));
        OTFFT::complex_vector y{spectrum.data()};
        double scale = 1;
        switch (function)
        {
        case 0: rfft->fwd(input.data(), y); scale = 1.0 / n; break;
        case 1: rfft->fwd0(input.data(), y); break;
        case 2: rfft->fwdu(input.data(), y); scale = 1.0 / std::sqrt(static_cast<double>(n)); break;
        default: rfft->fwdn(input.data(), y); scale = 1.0 / n; break;
        }
        double largest = 0, worst = 0;
        for (std::size_t k = 0; k < spectrum.size(); ++k)
        {
            largest = std::max(largest, scale * std::max(std::fabs(reference[k].Re), std::fabs(reference[k].Im)));
            worst = std::max(worst, std::max(std::fabs(spectrum[k].Re - scale * reference[k].Re),
                                             std::fabs(spectrum[k].Im - scale * reference[k].Im)));
        }
        return worst / largest;
    }
}

TEST_SUITE("otfft_realdit_test")
{

TEST_CASE("TestRealDitDefaultRule")
{
    struct Case { int threads; int n; bool dit; };
    const Case cases[] = {
        {1, 1 << 19, false},          // slower there
        {1, 1 << 20, true},
        {1, 1 << 21, true},
        {1, 1 << 22, false},          // the inner TwoPhase is faster there (D60)
        {1, 1 << 23, false},          // slower there
        {1, 1000000, false},          // not a power of two: slower
        {1, 3 << 19, false},
        {2, 1 << 20, false},          // several threads: the inner complex FFT and the split
        {12, 1 << 22, false},
        {2, 48000, false},            // the NEON backend used it there before D93
        {4, 393216, false},
        {10, 196608, false},
    };
    for (const Case& c : cases)
    {
        ThreadCount count(c.threads);
        CAPTURE(c.threads);
        CAPTURE(c.n);
#ifdef OTFFT_WITH_SSE2
        CHECK_FALSE(OTFFT_SSE2::selectedRealDIT(c.n));
#endif
#ifdef OTFFT_WITH_NEON
        CHECK_FALSE(OTFFT_NEON::selectedRealDIT(c.n));   // at no length (D93)
#endif
#ifdef OTFFT_WITH_AVX
        CHECK_FALSE(OTFFT_AVX::selectedRealDIT(c.n));
#endif
#if defined(_OPENMP)
#ifdef OTFFT_WITH_AVX2
        CHECK(OTFFT_AVX2::selectedRealDIT(c.n) == c.dit);
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512()) CHECK(OTFFT_AVX512::selectedRealDIT(c.n) == c.dit);
#endif
#endif
    }
}

// Several threads: the inner complex FFT (TwoPhase, TwoPhaseMixed or mixed radix) and the split, also with more and
// fewer threads than the plan was made for. Runs on every backend; with NEON RealDIT was used here before D93.
TEST_CASE("TestRealThreadedWholeSpectrum")
{
    for (int n : {1000, 24576, 1 << 15, 32770, 48000, 49152, 1 << 16, 96096, 100000, 1 << 17, 196608, 1 << 18, 1000000})
    {
        const auto input = makeRealSignal(n);
        const auto reference = referenceSpectrum(input);
        for (int planned : {2, 4, 10})
        {
            OTFFT::RealFFTPtr rfft;
            {
                ThreadCount count(planned);
                rfft = OTFFT::Factory::createRealFFT(n);
            }
            for (int threads : {1, 2, 4, 10})
            {
                ThreadCount count(threads);
                CAPTURE(n);
                CAPTURE(planned);
                CAPTURE(threads);
                CHECK(worstError(rfft, 1, input, reference) < 1e-13);
                if (threads != planned) continue;
                for (int function : {0, 2, 3})
                {
                    CAPTURE(function);
                    CHECK(worstError(rfft, function, input, reference) < 1e-13);
                }
            }
        }
    }
}

TEST_CASE("TestRealDitWholeSpectrumAllForwardFunctions")
{
    // with one thread: the two lengths of the rule, and 2^22, which has left it (D60); the bins are
    // checked over the whole array, the mirrored half included
    for (int n : {1 << 20, 1 << 21, 1 << 22})
    {
        const auto input = makeRealSignal(n);
        const auto reference = referenceSpectrum(input);
        ThreadCount count(1);
        auto rfft = OTFFT::Factory::createRealFFT(n);
        for (int function = 0; function < 4; ++function)
        {
            CAPTURE(n);
            CAPTURE(function);
            CHECK(worstError(rfft, function, input, reference) < 1e-13);
        }
    }
}

TEST_CASE("TestRealDitInverseRoundTrip")
{
    // the inverse functions keep the inner complex FFT; fwd then inv gives back the input
    for (int n : {1 << 20, 1 << 21})
    {
        ThreadCount count(1);
        CAPTURE(n);
        const auto input = makeRealSignal(n);
        auto rfft = OTFFT::Factory::createRealFFT(n);
        std::vector<OTFFT::complex_t> spectrum(static_cast<std::size_t>(n));
        std::vector<double> output(static_cast<std::size_t>(n));
        rfft->fwd(input.data(), OTFFT::complex_vector{spectrum.data()});
        rfft->inv(OTFFT::complex_vector{spectrum.data()}, output.data());
        double worst = 0;
        for (int i = 0; i < n; ++i) worst = std::max(worst, std::fabs(output[static_cast<std::size_t>(i)] - input[static_cast<std::size_t>(i)]));
        CHECK(worst < 1e-12);
    }
}

TEST_CASE("TestRealDitPlanSurvivesThreadCountChange")
{
    // a plan made with one thread gives the same spectrum when it runs with 3 or 12 (the 8 sequences
    // are then transformed in parallel)
    const int n = 1 << 20;
    const auto input = makeRealSignal(n);
    const auto reference = referenceSpectrum(input);
    OTFFT::RealFFTPtr rfft;
    {
        ThreadCount count(1);
        rfft = OTFFT::Factory::createRealFFT(n);
    }
    for (int threads : {3, 12})
    {
        ThreadCount count(threads);
        CAPTURE(threads);
        CHECK(worstError(rfft, 1, input, reference) < 1e-13);
    }
}

}
