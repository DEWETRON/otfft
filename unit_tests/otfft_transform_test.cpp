// Copyright (c) Dewetron 2017
#include "otfft.h"

#undef VALGRIND_MEM_LEAK_DETECTION

#include "otfft_test_checks.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace
{
    /**
     * Test that spectrum of a delta signal is constant.
     */
    template <std::size_t SIZE>
    void deltaSpectrumTest()
    {
        // delta signal: 1, 0, 0, 0...
        double testArray[SIZE] = {0};
        testArray[0] = 1;

        std::vector<OTFFT::complex_t> spectrum(SIZE);
        {
            auto fft = OTFFT::Factory::createRealFFT(static_cast<int>(SIZE));
            OTFFT::double_vector fft_in{testArray};
            OTFFT::complex_vector fft_out{spectrum.data()};
            fft->fwd0(fft_in, fft_out);
        }

        double absSpectrum[SIZE] = {0};
        std::transform(std::begin(spectrum), std::end(spectrum), absSpectrum, [] (OTFFT::complex_t x) {
            return std::sqrt(OTFFT::norm(x));
        });

        double expected[SIZE];
        std::fill_n(expected, SIZE, 1.0);
        for (std::size_t idx{0}; idx < SIZE / 2; ++idx)
        {
            if (std::fabs(expected[idx]) < 1e-10)
            {
                CHECK_SMALL(absSpectrum[idx], 1e-8);
            }
            else
            {
                CHECK_CLOSE_PCT(expected[idx], absSpectrum[idx], .1);
            }
        }
    }

    /**
     * Test that spectrum of a constant signal is a scaled delta.
     */
    template <std::size_t SIZE>
    void constSpectrumTest()
    {
        double testArray[SIZE];
        std::fill_n(testArray, SIZE, 1.0);

        std::vector<OTFFT::complex_t> spectrum(SIZE);
        {
            auto fft = OTFFT::Factory::createRealFFT(static_cast<int>(SIZE));
            OTFFT::double_vector fft_in{testArray};
            OTFFT::complex_vector fft_out{spectrum.data()};
            fft->fwd0(fft_in, fft_out);
        }

        double absSpectrum[SIZE] = {0};
        std::transform(std::begin(spectrum), std::end(spectrum), absSpectrum, [] (OTFFT::complex_t x) {
            return std::sqrt(OTFFT::norm(x));
        });

        // expecting a delta scaled by SIZE
        double expected[SIZE] = {0};
        expected[0] = SIZE * 1.0;
        for (std::size_t idx{0}; idx < SIZE / 2; ++idx)
        {
            if (std::fabs(expected[idx]) < 1e-10)
            {
                CHECK_SMALL(absSpectrum[idx], 1e-8);
            }
            else
            {
                CHECK_CLOSE_PCT(expected[idx], absSpectrum[idx], .1);
            }
        }
    }

    /**
     * Test that inverse of a delta spectrum is a constant signal.
     */
    template <std::size_t SIZE>
    void deltaInverseTest()
    {
        std::vector<OTFFT::complex_t> spectrum(SIZE, 0);
        spectrum[0] = SIZE * 1.0;
        std::vector<double> output(SIZE);
        {
            auto fft = OTFFT::Factory::createRealFFT(static_cast<int>(SIZE));
            OTFFT::complex_vector fft_in{spectrum.data()};
            OTFFT::double_vector fft_out{output.data()};
            fft->invn(fft_in, fft_out);
        }

        double expected[SIZE];
        std::fill_n(expected, SIZE, 1.0);
        for (std::size_t idx{0}; idx < SIZE / 2; ++idx)
        {
            if (std::fabs(expected[idx]) < 1e-10)
            {
                CHECK_SMALL(output[idx], 1e-8);
            }
            else
            {
                CHECK_CLOSE_PCT(expected[idx], output[idx], .1);
            }
        }
    }

    /**
     * Test that inverse of a constant spectrum is a delta signal.
     */
    template <std::size_t SIZE>
    void constInverseTest()
    {
        std::vector<OTFFT::complex_t> spectrum(SIZE, 1.0);
        std::vector<double> output(SIZE);
        {
            auto fft = OTFFT::Factory::createRealFFT(static_cast<int>(SIZE));
            OTFFT::complex_vector fft_in{spectrum.data()};
            OTFFT::double_vector fft_out{output.data()};
            fft->invn(fft_in, fft_out);
        }

        double expected[SIZE] = {0};
        expected[0] = 1.0;
        for (std::size_t idx{0}; idx < SIZE / 2; ++idx)
        {
            if (std::fabs(expected[idx]) < 1e-10)
            {
                CHECK_SMALL(output[idx], 1e-8);
            }
            else
            {
                CHECK_CLOSE_PCT(expected[idx], output[idx], .1);
            }
        }
    }

    /**
     * Test that IFFT(FFT(x)) == x.
     */
    template <std::size_t SIZE>
    void identityTest()
    {
        std::vector<double> testArray(SIZE);
        std::fill_n(testArray.begin(), SIZE, 1.0);

        std::vector<OTFFT::complex_t> spectrum(SIZE);
        {
            auto fft = OTFFT::Factory::createRealFFT(static_cast<int>(SIZE));
            OTFFT::double_vector fft_in{testArray.data()};
            OTFFT::complex_vector fft_out{spectrum.data()};
            fft->fwd(fft_in, fft_out);
        }

        std::vector<double> output(SIZE);
        {
            auto fft = OTFFT::Factory::createRealFFT(static_cast<int>(SIZE));
            OTFFT::complex_vector fft_in{spectrum.data()};
            OTFFT::double_vector fft_out{output.data()};
            fft->inv(fft_in, fft_out);
        }

        for (std::size_t idx{0}; idx < SIZE / 2; ++idx)
        {
            CHECK_CLOSE_PCT(testArray[idx], output[idx], .1);
        }
    }

    void fftUtilize(std::size_t fft_size, OTFFT::TransformationType fft_type)
    {
        switch (fft_type)
        {
        case OTFFT::TransformationType::TRANSFORM_FFT_REAL:
            {
                std::vector<double> workspace_real(fft_size, 1.0);
                std::vector<OTFFT::complex_t> workspace_complex(fft_size);
                {
                    auto fft = OTFFT::Factory::createRealFFT(static_cast<int>(fft_size));
                    OTFFT::double_vector fft_in{workspace_real.data()};
                    OTFFT::complex_vector fft_out{workspace_complex.data()};
                    fft->fwd(fft_in, fft_out);
                }

                {
                    auto fft = OTFFT::Factory::createRealFFT(static_cast<int>(fft_size));
                    OTFFT::complex_vector fft_in{workspace_complex.data()};
                    OTFFT::double_vector fft_out{workspace_real.data()};
                    fft->inv(fft_in, fft_out);
                }
            }
            break;
        case OTFFT::TransformationType::TRANSFORM_FFT_COMPLEX:
            {
                std::vector<OTFFT::complex_t> workspace(fft_size, OTFFT::complex_t(1.0, 1.0));
                {
                    auto fft = OTFFT::Factory::createComplexFFT(static_cast<int>(fft_size));
                    OTFFT::complex_vector workspace_ptr{workspace.data()};
                    fft->fwd(workspace_ptr);
                }

                {
                    auto fft = OTFFT::Factory::createComplexFFT(static_cast<int>(fft_size));
                    OTFFT::complex_vector workspace_ptr{workspace.data()};
                    fft->inv(workspace_ptr);
                }
            }
            break;
        case OTFFT::TransformationType::TRANSFORM_DCT:
            {
                std::vector<double> workspace(fft_size, 1.0);
                {
                    auto fft = OTFFT::Factory::createDCT(static_cast<int>(fft_size));
                    OTFFT::double_vector workspace_ptr{workspace.data()};
                    fft->fwd(workspace_ptr);
                }

                {
                    auto fft = OTFFT::Factory::createDCT(static_cast<int>(fft_size));
                    OTFFT::double_vector workspace_ptr{workspace.data()};
                    fft->inv(workspace_ptr);
                }
            }
            break;
        case OTFFT::TransformationType::TRANSFORM_BLUESTEIN:
            {
                std::vector<OTFFT::complex_t> workspace(fft_size, OTFFT::complex_t(1.0, 1.0));
                {
                    auto fft = OTFFT::Factory::createBluesteinFFT(static_cast<int>(fft_size));
                    OTFFT::complex_vector workspace_ptr{workspace.data()};
                    fft->fwd(workspace_ptr);
                }

                {
                    auto fft = OTFFT::Factory::createBluesteinFFT(static_cast<int>(fft_size));
                    OTFFT::complex_vector workspace_ptr{workspace.data()};
                    fft->inv(workspace_ptr);
                }
            }
            break;
        }
    }
}

TEST_SUITE("otfft_transform_test")
{

TEST_CASE("TestDeltaSpectrum")
{
    deltaSpectrumTest<8>();
    deltaSpectrumTest<16>();
    deltaSpectrumTest<256>();
    deltaSpectrumTest<512>();
    deltaSpectrumTest<1024>();
    deltaSpectrumTest<8192>();
    deltaSpectrumTest<16384>();
}

TEST_CASE("TestConstSpectrum")
{
    constSpectrumTest<8>();
    constSpectrumTest<16>();
    constSpectrumTest<256>();
    constSpectrumTest<512>();
    constSpectrumTest<1024>();
    constSpectrumTest<8192>();
    constSpectrumTest<16384>();
}

TEST_CASE("TestDeltaInverse")
{
    deltaInverseTest<8>();
    deltaInverseTest<16>();
    deltaInverseTest<256>();
    deltaInverseTest<512>();
    deltaInverseTest<1024>();
    deltaInverseTest<8192>();
    deltaInverseTest<16384>();
}

TEST_CASE("TestConstInverse")
{
    constInverseTest<8>();
    constInverseTest<16>();
    constInverseTest<256>();
    constInverseTest<512>();
    constInverseTest<1024>();
    constInverseTest<8192>();
    constInverseTest<16384>();
}

TEST_CASE("TestIdentity")
{
    identityTest<8>();
    identityTest<16>();
    identityTest<256>();
    identityTest<512>();
    identityTest<1024>();
    identityTest<8192>();
    identityTest<16384>();
}

#ifdef VALGRIND_MEM_LEAK_DETECTION
TEST_CASE("TestValgrind")
{
    const std::size_t N = static_cast<std::size_t>(std::pow(2, 24));

    for (std::size_t n = 8; n < N;)
    {
        fftUtilize(n, OTFFT::TransformationType::TRANSFORM_FFT_COMPLEX);
        fftUtilize(n, OTFFT::TransformationType::TRANSFORM_BLUESTEIN);

        if ((n & 1) == 0)
        {
            fftUtilize(n, OTFFT::TransformationType::TRANSFORM_FFT_REAL);
            fftUtilize(n, OTFFT::TransformationType::TRANSFORM_DCT);
        }

        const std::size_t log_n = static_cast<std::size_t>(std::log2(n));
        n += static_cast<std::size_t>(std::ceil(std::pow(log_n, std::sqrt(log_n))));
    }

    CHECK(true);
}
#endif

}

namespace
{
    std::vector<OTFFT::OptimizationType> backendsToTry()
    {
        std::vector<OTFFT::OptimizationType> types{OTFFT::OptimizationType::OPTIMIZED_FFT_AUTO};
#ifdef OTFFT_WITH_SSE2
        types.push_back(OTFFT::OptimizationType::OPTIMIZED_FFT_SSE2);
#endif
#ifdef OTFFT_WITH_NEON
        types.push_back(OTFFT::OptimizationType::OPTIMIZED_FFT_NEON);
#endif
#ifdef OTFFT_WITH_AVX
        types.push_back(OTFFT::OptimizationType::OPTIMIZED_FFT_AVX);
#endif
#ifdef OTFFT_WITH_AVX2
        types.push_back(OTFFT::OptimizationType::OPTIMIZED_FFT_AVX2);
#endif
#ifdef OTFFT_WITH_AVX512
        types.push_back(OTFFT::OptimizationType::OPTIMIZED_FFT_AVX512);
#endif
        return types;
    }
}

TEST_CASE("TestSmallestLengths")
{
    // The complex FFT of length 1 has no plan inside; it used to crash, and with it the real FFT
    // of length 2, whose complex FFT has length 1 (CFFT-24, RFFT-12)
    for (const auto type : backendsToTry())
    {
        CAPTURE(static_cast<int>(type));
        OTFFT::ComplexFFTPtr fft;
        try { fft = OTFFT::Factory::createComplexFFT(1, type); }
        catch (const std::domain_error&) { continue; }   // the CPU lacks this backend

        // complex, N = 1: every function leaves the value as it is (1/N and 1/sqrt(N) are 1)
        for (int function = 0; function < 8; ++function)
        {
            CAPTURE(function);
            OTFFT::complex_t value[1] = {OTFFT::complex_t(3.0, 4.0)};
            OTFFT::complex_vector x{value};
            switch (function)
            {
            case 0: fft->fwd(x); break;
            case 1: fft->fwd0(x); break;
            case 2: fft->fwdu(x); break;
            case 3: fft->fwdn(x); break;
            case 4: fft->inv(x); break;
            case 5: fft->inv0(x); break;
            case 6: fft->invu(x); break;
            default: fft->invn(x); break;
            }
            CHECK(value[0].Re == 3.0);
            CHECK(value[0].Im == 4.0);
        }

        // real, N = 2: x = {3, -1} has the spectrum {3 + (-1), 3 - (-1)} = {2, 4}
        auto rfft = OTFFT::Factory::createRealFFT(2, type);
        const double input[2] = {3.0, -1.0};
        const double s2 = std::sqrt(2.0);
        for (int function = 0; function < 4; ++function)
        {
            CAPTURE(function);
            OTFFT::complex_t spectrum[2];
            double output[2] = {0.0, 0.0};
            OTFFT::complex_vector y{spectrum};
            double scale = 1.0;
            switch (function)
            {
            case 0: rfft->fwd(input, y); scale = 0.5; break;
            case 1: rfft->fwd0(input, y); break;
            case 2: rfft->fwdu(input, y); scale = 1.0 / s2; break;
            default: rfft->fwdn(input, y); scale = 0.5; break;
            }
            CHECK(spectrum[0].Re == doctest::Approx(2.0 * scale));
            CHECK(spectrum[0].Im == doctest::Approx(0.0));
            CHECK(spectrum[1].Re == doctest::Approx(4.0 * scale));
            CHECK(spectrum[1].Im == doctest::Approx(0.0));
            // and back with the matching inverse function
            switch (function)
            {
            case 0: rfft->inv(y, output); break;
            case 1: rfft->invn(y, output); break;
            case 2: rfft->invu(y, output); break;
            default: rfft->inv0(y, output); break;
            }
            CHECK(output[0] == doctest::Approx(3.0));
            CHECK(output[1] == doctest::Approx(-1.0));
        }

        // DCT, N = 2 (it runs the real FFT of length 2): forward and back
        auto dct = OTFFT::Factory::createDCT(2, type);
        double values[2] = {3.0, -1.0};
        dct->fwd(values);
        dct->inv(values);
        CHECK(values[0] == doctest::Approx(3.0));
        CHECK(values[1] == doctest::Approx(-1.0));
        dct->fwd0(values);
        dct->invn(values);
        CHECK(values[0] == doctest::Approx(3.0));
        CHECK(values[1] == doctest::Approx(-1.0));
    }
}
