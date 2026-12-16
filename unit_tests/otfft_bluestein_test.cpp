// Copyright (c) Dewetron 2017
#include "otfft.h"

#include "otfft_test_checks.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// the length of Bluestein's convolution for 2N-1 = m with the current thread count (src/otfft_algo.cpp, D42)
#ifdef OTFFT_WITH_AVX2
namespace OTFFT_AVX2 { int bluesteinPaddedLength(int m) noexcept; }
#endif
#ifdef OTFFT_WITH_NEON
namespace OTFFT_NEON { int bluesteinPaddedLength(int m) noexcept; }
#endif

TEST_SUITE("otfft_bluestein_test")
{

TEST_CASE("TestBluesteinEven")
{
    const auto SIZE = 16;
    std::vector<OTFFT::complex_t> expected{
        {136.0, 136.0},
        {-48.218715937006785, 32.218715937006785},
        {-27.31370849898476, 11.313708498984761},
        {-19.97284610132391, 3.9728461013239116},
        {-16.0, 0.0},
        {-13.34542910335439, -2.6545708966456107},
        {-11.313708498984761, -4.686291501015239},
        {-9.591298939037264, -6.408701060962734},
        {-8.0, -8.0},
        {-6.408701060962734, -9.591298939037264},
        {-4.686291501015239, -11.313708498984761},
        {-2.6545708966456107, -13.34542910335439},
        {0.0, -16.0},
        {3.9728461013239116, -19.97284610132391},
        {11.313708498984761, -27.31370849898476},
        {32.218715937006785, -48.218715937006785}
    };
    std::vector<OTFFT::complex_t> spectrum;

    for (auto n = 1; n <= SIZE; ++n)
    {
        spectrum.emplace_back(n, n);
    }

    auto fft = OTFFT::Factory::createBluesteinFFT(static_cast<int>(SIZE));
    {
        OTFFT::complex_vector spectrum_pointer{spectrum.data()};
        fft->fwd0(spectrum_pointer);
    }

    for (std::size_t idx{0}; idx < SIZE / 2; ++idx)
    {
        if (std::fabs(expected[idx].Re) < 1e-10)
        {
            CHECK_SMALL(spectrum[idx].Re, 1e-8);
        }
        else
        {
            CHECK_CLOSE_PCT(expected[idx].Re, spectrum[idx].Re, .1);
        }

        if (std::fabs(expected[idx].Im) < 1e-10)
        {
            CHECK_SMALL(spectrum[idx].Im, 1e-8);
        }
        else
        {
            CHECK_CLOSE_PCT(expected[idx].Im, spectrum[idx].Im, .1);
        }
    }

    expected.clear();

    for (auto n = 1; n <= SIZE; ++n)
    {
        expected.emplace_back(n, n);
    }

    {
        OTFFT::complex_vector spectrum_pointer{spectrum.data()};
        fft->invn(spectrum_pointer);
    }

    for (std::size_t idx{0}; idx < SIZE / 2; ++idx)
    {
        if (std::fabs(expected[idx].Re) < 1e-10)
        {
            CHECK_SMALL(spectrum[idx].Re, 1e-8);
        }
        else
        {
            CHECK_CLOSE_PCT(expected[idx].Re, spectrum[idx].Re, .1);
        }

        if (std::fabs(expected[idx].Im) < 1e-10)
        {
            CHECK_SMALL(spectrum[idx].Im, 1e-8);
        }
        else
        {
            CHECK_CLOSE_PCT(expected[idx].Im, spectrum[idx].Im, .1);
        }
    }
}

TEST_CASE("TestBluesteinOdd")
{
    const auto SIZE = 13;
    std::vector<OTFFT::complex_t> expected{
        {91.0, 91.0},
        {-32.8715366566478, 19.8715366566477},
        {-18.8847152734699, 5.88471527347}  ,
        {-13.8369832905716, 0.8369832905716},
        {-10.9866260527999, -2.0133739472}   ,
        {-8.9651248401381, -4.0348751598618},
        {-7.2892428909446, -5.7107571090552},
        {-5.7107571090552, -7.2892428909446},
        {-4.0348751598618, -8.9651248401381},
        {-2.0133739472000, -10.9866260527999},
        {0.8369832905716, -13.8369832905716},
        {5.8847152734700, -18.8847152734699},
        {19.8715366566477, -32.8715366566478}
    };
    std::vector<OTFFT::complex_t> spectrum;

    for (auto n = 1; n <= SIZE; ++n)
    {
        spectrum.emplace_back(n, n);
    }

    auto fft = OTFFT::Factory::createBluesteinFFT(static_cast<int>(SIZE));
    {
        OTFFT::complex_vector spectrum_pointer{spectrum.data()};
        fft->fwd0(spectrum_pointer);
    }

    for (std::size_t idx{0}; idx < SIZE / 2; ++idx)
    {
        if (std::fabs(expected[idx].Re) < 1e-10)
        {
            CHECK_SMALL(spectrum[idx].Re, 1e-8);
        }
        else
        {
            CHECK_CLOSE_PCT(expected[idx].Re, spectrum[idx].Re, .1);
        }

        if (std::fabs(expected[idx].Im) < 1e-10)
        {
            CHECK_SMALL(spectrum[idx].Im, 1e-8);
        }
        else
        {
            CHECK_CLOSE_PCT(expected[idx].Im, spectrum[idx].Im, .1);
        }
    }

    expected.clear();

    for (auto n = 1; n <= SIZE; ++n)
    {
        expected.emplace_back(n, n);
    }

    {
        OTFFT::complex_vector spectrum_pointer{spectrum.data()};
        fft->invn(spectrum_pointer);
    }

    for (std::size_t idx{0}; idx < SIZE / 2; ++idx)
    {
        if (std::fabs(expected[idx].Re) < 1e-10)
        {
            CHECK_SMALL(spectrum[idx].Re, 1e-8);
        }
        else
        {
            CHECK_CLOSE_PCT(expected[idx].Re, spectrum[idx].Re, .1);
        }

        if (std::fabs(expected[idx].Im) < 1e-10)
        {
            CHECK_SMALL(spectrum[idx].Im, 1e-8);
        }
        else
        {
            CHECK_CLOSE_PCT(expected[idx].Im, spectrum[idx].Im, .1);
        }
    }
}


TEST_CASE("TestBluesteinAllFunctionsPrimeLengths")
{
    // all eight functions against the direct sum in four bins, at prime lengths below and above the
    // threshold of the threaded loops (2^15), with 1 and 4 threads (D41: the kernel's spectrum is made
    // once in setup, the inverse uses it mirrored)
    const double pi = 3.14159265358979323846;
    for (int n : {17, 1009, 10007, 40009, 100003})
    {
        std::vector<OTFFT::complex_t> input(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) input[static_cast<std::size_t>(i)] = OTFFT::complex_t(std::sin(0.01 * i) + ((i * 7) % 11) - 5.0, ((i * 5) % 13) - 6.0);
        const int bins[] = {0, 1, n / 3, n - 1};
        for (int threads : {1, 4})
        {
#ifdef _OPENMP
            const int saved = omp_get_max_threads();
            omp_set_num_threads(threads);
#endif
            auto fft = OTFFT::Factory::createBluesteinFFT(n);
            for (int f = 0; f < 8; ++f)
            {
                CAPTURE(n);
                CAPTURE(threads);
                CAPTURE(f);
                const bool inverse = f >= 4;
                const double scales[8] = {1.0 / n, 1.0, 1.0 / std::sqrt(double(n)), 1.0 / n, 1.0, 1.0, 1.0 / std::sqrt(double(n)), 1.0 / n};
                auto x = input;
                OTFFT::complex_vector v{x.data()};
                switch (f)
                {
                case 0: fft->fwd(v); break;
                case 1: fft->fwd0(v); break;
                case 2: fft->fwdu(v); break;
                case 3: fft->fwdn(v); break;
                case 4: fft->inv(v); break;
                case 5: fft->inv0(v); break;
                case 6: fft->invu(v); break;
                default: fft->invn(v); break;
                }
                for (int k : bins)
                {
                    double re = 0, im = 0;
                    for (int j = 0; j < n; ++j)
                    {
                        const double angle = (inverse ? 2.0 : -2.0) * pi * static_cast<double>((static_cast<int64_t>(j) * k) % n) / n;
                        const auto& a = input[static_cast<std::size_t>(j)];
                        re += a.Re * std::cos(angle) - a.Im * std::sin(angle);
                        im += a.Re * std::sin(angle) + a.Im * std::cos(angle);
                    }
                    CAPTURE(k);
                    CHECK(std::fabs(x[static_cast<std::size_t>(k)].Re - re * scales[f]) < 1e-9 * n * scales[f]);
                    CHECK(std::fabs(x[static_cast<std::size_t>(k)].Im - im * scales[f]) < 1e-9 * n * scales[f]);
                }
            }
#ifdef _OPENMP
            omp_set_num_threads(saved);
#endif
        }
    }
}


TEST_CASE("TestBluesteinPaddedLength")
{
    // the smallest 2^a 3^b 5^c (b <= 3, c <= 2) at or above 2N-1; with 4 or more threads the power of two
    // from 2^19, and at 2^18 unless the other length is at most 3/4 of it (D42)
#if (defined(OTFFT_WITH_AVX2) || defined(OTFFT_WITH_NEON)) && defined(_OPENMP)
    struct Case { int threads; int m; int length; };
    const Case cases[] = {
        {1, 2047, 2048},       {1, 20013, 20480},    {1, 80017, 81920},     {1, 200005, 204800},
        {1, 600005, 614400},   {1, 150001, 153600},  {2, 600005, 614400},   {4, 20013, 20480},
        {4, 200005, 262144},   {12, 80017, 81920},   {12, 150001, 153600},  {12, 200005, 262144},
        {12, 327681, 524288},  {12, 600005, 1048576}};
    const int saved = omp_get_max_threads();
    for (const Case& c : cases)
    {
        omp_set_num_threads(c.threads);
        CAPTURE(c.threads);
        CAPTURE(c.m);
#ifdef OTFFT_WITH_AVX2
        CHECK(OTFFT_AVX2::bluesteinPaddedLength(c.m) == c.length);
#endif
#ifdef OTFFT_WITH_NEON
        CHECK(OTFFT_NEON::bluesteinPaddedLength(c.m) == c.length);
#endif
    }
    omp_set_num_threads(saved);
#endif
}

}
