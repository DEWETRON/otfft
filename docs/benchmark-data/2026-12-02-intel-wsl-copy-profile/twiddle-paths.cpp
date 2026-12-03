#include "otfft_types.h"
#include "otfft_misc.h"
#include "otfft.h"
#include "otfft_platform.h"
#include "otfft_avx2.h"
#include "otfft_avxdif8.h"
#include "otfft_avxdif16.h"

#include <fftw3.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    if (argc != 2 || (std::strcmp(argv[1], "18") != 0 && std::strcmp(argv[1], "20") != 0))
    {
        std::fprintf(stderr, "usage: twiddle-paths <18|20>\n");
        return 1;
    }
    const int log_n = std::atoi(argv[1]);
    const int n = 1 << log_n;
    const int radix = log_n == 18 ? 16 : 8;
    const std::size_t bytes = std::size_t(n) * sizeof(Complex);
    omp_set_num_threads(1);
    Buffer input(n), x(n), y(n), w(n / radix), expected(n);
    const auto init = Clock::now();
    OTFFT_MISC::init_Wr1(radix, n, w.data);
    const double init_us = elapsedUs(init);
    for (int i = 0; i < n; ++i)
    {
        input.data[i].Re = std::sin(i * 0.001) + std::cos(i * 0.000037);
        input.data[i].Im = std::cos(i * 0.0013) - std::sin(i * 0.000023);
    }
    auto plan = fftw_plan_dft_1d(n, reinterpret_cast<fftw_complex*>(input.data),
                                 reinterpret_cast<fftw_complex*>(expected.data),
                                 FFTW_FORWARD, FFTW_ESTIMATE);
    if (!plan) { std::fprintf(stderr, "FFTW plan failed\n"); return 1; }
    fftw_execute(plan);

    auto run = [&](bool table) {
        std::memcpy(x.data, input.data, bytes);
        const auto start = Clock::now();
        if (radix == 8)
        {
            if (table) OTFFT_AVX2::OTFFT_AVXDIF8omp::fwd0(log_n, x.data, y.data, w.data);
            else OTFFT_AVX2::OTFFT_AVXDIF8exp::fwd0(log_n, x.data, y.data);
        }
        else
        {
            if (table) OTFFT_AVX2::OTFFT_AVXDIF16omp::fwd0(log_n, x.data, y.data, w.data);
            else OTFFT_AVX2::OTFFT_AVXDIF16exp::fwd0(log_n, x.data, y.data);
        }
        return elapsedUs(start);
    };

    run(false);
    check(x.data, expected.data, n);
    run(true);
    check(x.data, expected.data, n);

    std::vector<double> table_times, exp_times;
    const int reps = log_n == 18 ? 20 : 6;
    for (int batch = 0; batch < 11; ++batch)
    {
        double table_total = 0, exp_total = 0;
        for (int r = 0; r < reps; ++r)
        {
            if ((batch + r) % 2 == 0) { table_total += run(true); exp_total += run(false); }
            else { exp_total += run(false); table_total += run(true); }
        }
        table_times.push_back(table_total / reps);
        exp_times.push_back(exp_total / reps);
    }
    std::sort(table_times.begin(), table_times.end());
    std::sort(exp_times.begin(), exp_times.end());
    std::printf("log2N,radix,table_init_us,table_fft_us,exp_fft_us\n");
    std::printf("%d,%d,%.3f,%.3f,%.3f\n", log_n, radix, init_us, table_times[5], exp_times[5]);
    fftw_destroy_plan(plan);
}
