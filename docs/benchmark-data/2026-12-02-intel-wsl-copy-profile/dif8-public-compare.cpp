#include "otfft.h"

#include <fftw3.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace
{
    using Complex = OTFFT::complex_t;
    using Clock = std::chrono::steady_clock;

    struct Buffer
    {
        Complex* data;
        explicit Buffer(std::size_t n) : data(static_cast<Complex*>(fftw_malloc(n * sizeof(Complex))))
        {
            if (!data) { std::fprintf(stderr, "allocation failed\n"); std::exit(1); }
        }
        ~Buffer() { fftw_free(data); }
        Buffer(const Buffer&) = delete;
        Buffer& operator=(const Buffer&) = delete;
    };

    double elapsedUs(Clock::time_point start)
    {
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }

    double median(std::vector<double> samples)
    {
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    }

    void check(const Complex* got, const Complex* expected, std::size_t n)
    {
        double diff = 0, norm = 0;
        for (std::size_t i = 0; i < n; ++i)
        {
            const double re = got[i].Re - expected[i].Re;
            const double im = got[i].Im - expected[i].Im;
            diff += re * re + im * im;
            norm += expected[i].Re * expected[i].Re + expected[i].Im * expected[i].Im;
        }
        const double error = std::sqrt(diff / norm);
        if (!(error < 1e-10))
        {
            std::fprintf(stderr, "FFT validation failed: %.4g\n", error);
            std::exit(1);
        }
    }
}

int main(int argc, char** argv)
{
    if (argc != 3)
    {
        std::fprintf(stderr, "usage: dif8-public-compare <1|8 threads> <tuning-file>\n");
        return 1;
    }
    const int threads = std::atoi(argv[1]);
    if (threads != 1 && threads != 8) { std::fprintf(stderr, "invalid thread count\n"); return 1; }
    constexpr int n = 1 << 20;
    const std::size_t bytes = std::size_t(n) * sizeof(Complex);
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    std::string error;
    if (!OTFFT::loadTuningFile(argv[2], error))
    {
        std::fprintf(stderr, "tuning file: %s\n", error.c_str());
        return 1;
    }
    auto otfft = OTFFT::Factory::createComplexFFT(n, OTFFT::OptimizationType::OPTIMIZED_FFT_AVX2);
    if (!otfft) { std::fprintf(stderr, "OTFFT plan failed\n"); return 1; }
    if (!fftw_init_threads()) { std::fprintf(stderr, "FFTW thread initialization failed\n"); return 1; }
    fftw_plan_with_nthreads(threads);
    fftw_set_timelimit(10.0);
    Buffer input(n), x(n), expected(n);
    auto* fftw_x = reinterpret_cast<fftw_complex*>(x.data);
    auto forward = fftw_plan_dft_1d(n, fftw_x, fftw_x, FFTW_FORWARD, FFTW_MEASURE);
    auto inverse = fftw_plan_dft_1d(n, fftw_x, fftw_x, FFTW_BACKWARD, FFTW_MEASURE);
    if (!forward || !inverse) { std::fprintf(stderr, "FFTW plan failed\n"); return 1; }
    for (int i = 0; i < n; ++i)
    {
        input.data[i].Re = std::sin(i * 0.001) + std::cos(i * 0.000037);
        input.data[i].Im = std::cos(i * 0.0013) - std::sin(i * 0.000023);
    }
    auto run = [&](bool use_fftw, bool inv) {
        const auto start = Clock::now();
        std::memcpy(x.data, input.data, bytes);
        if (use_fftw) fftw_execute(inv ? inverse : forward);
        else if (inv) otfft->inv0(OTFFT::complex_vector{x.data});
        else otfft->fwd0(OTFFT::complex_vector{x.data});
        return elapsedUs(start);
    };
    for (int direction = 0; direction < 2; ++direction)
    {
        run(true, direction != 0);
        std::memcpy(expected.data, x.data, bytes);
        run(false, direction != 0);
        check(x.data, expected.data, n);
    }
    for (int round = 1; round <= 5; ++round)
    {
        for (int order = 0; order < 2; ++order)
        {
            const bool inv = ((round + order) % 2 == 0);
            std::vector<double> ot_times, fftw_times, ratios;
            for (int batch = 0; batch < 7; ++batch)
            {
                double ot_total = 0, fftw_total = 0;
                for (int r = 0; r < 4; ++r)
                {
                    if ((batch + r + round) % 2 == 0) {
                        ot_total += run(false, inv);
                        fftw_total += run(true, inv);
                    } else {
                        fftw_total += run(true, inv);
                        ot_total += run(false, inv);
                    }
                }
                ot_times.push_back(ot_total / 4);
                fftw_times.push_back(fftw_total / 4);
                ratios.push_back(ot_total / fftw_total);
            }
            std::printf("%d,%d,%s,%.3f,%.3f,%.5f\n", round, threads,
                inv ? "inverse" : "forward", median(ot_times), median(fftw_times), median(ratios));
            std::fflush(stdout);
        }
    }
    fftw_destroy_plan(forward);
    fftw_destroy_plan(inverse);
    fftw_cleanup_threads();
}
