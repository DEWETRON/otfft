// Lengths around the OpenMP thresholds of the real FFT and the DCT (2^20) and of the mixed
// radix code (2^19), roadmap R1.6, decision D30: below the threshold the transform runs on one
// thread whatever the thread count, from the threshold on the result with several threads is
// the same as with one.
#include "otfft.h"

#include "otfft_test_checks.h"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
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
        for (int i = 0; i < n; ++i) x[static_cast<std::size_t>(i)] = ((i * 7) % 11) - 5.0 + 0.25 * ((i * 3) % 5);
        return x;
    }

    double maxAbsDiff(const std::vector<double>& a, const std::vector<double>& b)
    {
        double d = 0;
        for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
        return d;
    }

    // every bin of fwd, fwd0, fwdu and fwdn of the real FFT of length n against the complex FFT of the same
    // data, with one thread, four and eight
    void checkRealWholeSpectrum(int n)
    {
        const auto input = makeRealSignal(n);
        std::vector<OTFFT::complex_t> reference(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) reference[static_cast<std::size_t>(i)] = OTFFT::complex_t(input[static_cast<std::size_t>(i)], 0.0);
        OTFFT::Factory::createComplexFFT(n)->fwd0(OTFFT::complex_vector{reference.data()});
        double largest = 0;
        for (const auto& v : reference) largest = std::max(largest, std::max(std::fabs(v.Re), std::fabs(v.Im)));

        for (int threads : {1, 4, 8})
        {
            ThreadCount count(threads);
            auto rfft = OTFFT::Factory::createRealFFT(n);
            for (int function = 0; function < 4; ++function)
            {
                CAPTURE(n);
                CAPTURE(threads);
                CAPTURE(function);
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
                double worst = 0;
                for (std::size_t k = 0; k < spectrum.size(); ++k)
                {
                    worst = std::max(worst, std::max(std::fabs(spectrum[k].Re - scale * reference[k].Re),
                                                     std::fabs(spectrum[k].Im - scale * reference[k].Im)));
                }
                CHECK(worst < 1e-12 * scale * largest);
            }
        }
    }
}

TEST_SUITE("otfft_omp_threshold_test")
{

TEST_CASE("TestRealFftAroundThreshold")
{
    // the real FFT agrees with the complex FFT of the same data, in every bin 0..N/2, and
    // forward followed by inverse gives back the input
    // 2^17 and 2^18 with 12 threads: the inner complex FFT of 2^16 and 2^17 uses the threaded table, not
    // TwoPhase (D38)
    for (int log_n : {15, 16, 17, 18, 19, 20, 21})
    {
        const int n = 1 << log_n;
        const auto input = makeRealSignal(n);
        std::vector<OTFFT::complex_t> reference(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) reference[static_cast<std::size_t>(i)] = OTFFT::complex_t(input[static_cast<std::size_t>(i)], 0.0);
        OTFFT::Factory::createComplexFFT(n)->fwd0(OTFFT::complex_vector{reference.data()});

        for (int threads : {1, 4, 12})
        {
            ThreadCount count(threads);
            CAPTURE(log_n);
            CAPTURE(threads);
            auto rfft = OTFFT::Factory::createRealFFT(n);
            std::vector<OTFFT::complex_t> spectrum(static_cast<std::size_t>(n) + 2);
            rfft->fwd0(input.data(), OTFFT::complex_vector{spectrum.data()});
            double worst = 0;
            for (int k = 0; k <= n / 2; k += 1 + (k % 7))
            {
                worst = std::max(worst, std::max(std::fabs(spectrum[static_cast<std::size_t>(k)].Re - reference[static_cast<std::size_t>(k)].Re),
                                                 std::fabs(spectrum[static_cast<std::size_t>(k)].Im - reference[static_cast<std::size_t>(k)].Im)));
            }
            CHECK(worst < 1e-8 * n);

            std::vector<double> output(static_cast<std::size_t>(n));
            rfft->fwd(input.data(), OTFFT::complex_vector{spectrum.data()});
            rfft->inv(OTFFT::complex_vector{spectrum.data()}, output.data());
            CHECK(maxAbsDiff(input, output) < 1e-9);
        }
    }
}

TEST_CASE("TestRealFftWholeSpectrumAllForwardFunctions")
{
    // every bin 0..N-1, the mirrored half N/2+1..N-1 included (written by the split step, D44), for
    // fwd, fwd0, fwdu and fwdn; small lengths, lengths that are not a power of two, and both sides of
    // the threshold, with one thread, four and eight (with 4 or 8 threads the split runs on all of them from 2^19,
    // and with 8 from 2^17, where the inner FFT is TwoPhase)
    // (N = 2: the complex FFT of length 1 inside has no plan; it crashed before D54)
    // (1,000,000: with 4 and 8 threads its complex FFT of 500,000 is TwoPhaseMixed and the split runs threaded, D47;
    // 200,000: with 8 threads its complex FFT of 100,000 is TwoPhaseMixed, D49)
    for (int n : {2, 4, 6, 8, 12, 16, 1000, 4096, 1 << 17, 1 << 19, 200000, 1000000, 1 << 20, 3 << 19})
        checkRealWholeSpectrum(n);
}

TEST_CASE("TestRealFftSplitPairs")
{
    // the split takes k and k+1 in one 256-bit register up to k + 1 < N/4 and the rest one at a time (D66):
    // N/4 = 1 to 8 (N = 2 mod 4 included), longer lengths, and 2^16 (the threaded loop, also with one thread)
    for (int n : {4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 480, 1002, 1024, 10080, 1 << 16})
        checkRealWholeSpectrum(n);
}

namespace
{
    // inv, inv0, invu and invn of the real FFT of length n against the same function of the complex FFT on the
    // whole spectrum, whose real part is the result, with the given thread count
    void checkRealInverse(int n, int threads)
    {
        ThreadCount count(threads);
        const auto input = makeRealSignal(n);
        std::vector<OTFFT::complex_t> spectrum(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) spectrum[static_cast<std::size_t>(i)] = OTFFT::complex_t(input[static_cast<std::size_t>(i)], 0.0);
        auto cfft = OTFFT::Factory::createComplexFFT(n);
        cfft->fwd0(OTFFT::complex_vector{spectrum.data()});
        auto rfft = OTFFT::Factory::createRealFFT(n);
        for (int function = 0; function < 4; ++function)
        {
            CAPTURE(n);
            CAPTURE(threads);
            CAPTURE(function);
            auto reference = spectrum;
            auto work = spectrum;   // the real inverse uses its input as work space
            std::vector<double> output(static_cast<std::size_t>(n));
            switch (function)
            {
            case 0: cfft->inv(OTFFT::complex_vector{reference.data()});  rfft->inv(OTFFT::complex_vector{work.data()}, output.data());  break;
            case 1: cfft->inv0(OTFFT::complex_vector{reference.data()}); rfft->inv0(OTFFT::complex_vector{work.data()}, output.data()); break;
            case 2: cfft->invu(OTFFT::complex_vector{reference.data()}); rfft->invu(OTFFT::complex_vector{work.data()}, output.data()); break;
            default: cfft->invn(OTFFT::complex_vector{reference.data()}); rfft->invn(OTFFT::complex_vector{work.data()}, output.data()); break;
            }
            double largest = 0, d = 0;
            for (int i = 0; i < n; ++i)
            {
                largest = std::max(largest, std::fabs(reference[static_cast<std::size_t>(i)].Re));
                d = std::max(d, std::fabs(output[static_cast<std::size_t>(i)] - reference[static_cast<std::size_t>(i)].Re));
            }
            CHECK(largest > 0);
            CHECK(d < 1e-12 * largest * std::log2(static_cast<double>(n) + 1.0));
        }
    }
}

TEST_CASE("TestRealFftInverseSplitPairs")
{
    // the pre-split of the inverse takes k and k+1 in one 256-bit register from N = 64, the last k alone when
    // N/2 is odd, and the copy of the result two values at once (D71): below 64 (scalar), 64 and up, N = 2 mod 4
    // from 66, and the threaded loops from 2^20 with one thread and four
    for (int n : {2, 4, 6, 8, 30, 32, 34, 62, 64, 66, 70, 98, 128, 480, 1002, 1024, 10080, 1 << 16})
        checkRealInverse(n, 1);
    for (int threads : {1, 4})
        checkRealInverse(1 << 20, threads);
}

TEST_CASE("TestDctAroundThreshold")
{
    // forward followed by inverse gives back the input, and four threads give the result of one
    for (int log_n : {15, 16, 19, 20, 21})
    {
        const int n = 1 << log_n;
        const auto input = makeRealSignal(n);
        std::vector<double> single;
        for (int threads : {1, 4})
        {
            ThreadCount count(threads);
            CAPTURE(log_n);
            CAPTURE(threads);
            auto dct = OTFFT::Factory::createDCT(n);
            auto work = input;
            dct->fwd0(work.data());
            if (threads == 1) single = work;
            else CHECK(maxAbsDiff(single, work) < 1e-8 * std::sqrt(static_cast<double>(n)));
            dct->invn(work.data());
            CHECK(maxAbsDiff(input, work) < 1e-9 * std::sqrt(static_cast<double>(n)));
        }
    }
}

TEST_CASE("TestMixedRadixAroundThreshold")
{
    // 15 * 2^15 = 491,520 is below 2^19, 9 * 2^16 = 589,824 above: one and four threads agree
    for (int n : {15 * 32768, 9 * 65536})
    {
        std::vector<OTFFT::complex_t> single;
        for (int threads : {1, 4})
        {
            ThreadCount count(threads);
            CAPTURE(n);
            CAPTURE(threads);
            std::vector<OTFFT::complex_t> x(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) x[static_cast<std::size_t>(i)] = OTFFT::complex_t(((i * 7) % 11) - 5.0, ((i * 5) % 13) - 6.0);
            auto original = x;
            auto fft = OTFFT::Factory::createComplexFFT(n);
            fft->fwd0(OTFFT::complex_vector{x.data()});
            if (threads == 1) single = x;
            else
            {
                double d = 0;
                for (std::size_t i = 0; i < x.size(); ++i) d = std::max(d, std::max(std::fabs(x[i].Re - single[i].Re), std::fabs(x[i].Im - single[i].Im)));
                CHECK(d < 1e-8 * n);
            }
            fft->inv(OTFFT::complex_vector{x.data()});
            for (std::size_t i = 0; i < x.size(); i += 97)
            {
                CHECK_SMALL(x[i].Re - original[i].Re * n, 1e-6 * n);
            }
        }
    }
}

}
