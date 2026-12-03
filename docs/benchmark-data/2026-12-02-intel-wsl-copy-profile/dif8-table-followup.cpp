#include "otfft_types.h"
#include "otfft_misc.h"
#include "otfft.h"
#include "otfft_platform.h"
#include "otfft_avx2.h"
#include "otfft_avxdif8.h"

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
        std::fprintf(stderr, "usage: dif8-table-followup <19|20|21> <1|8 threads>\n");
        return 1;
    }
    const int log_n = std::atoi(argv[1]);
    const int threads = std::atoi(argv[2]);
    if (log_n < 19 || log_n > 21 || (threads != 1 && threads != 8))
    {
        std::fprintf(stderr, "invalid arguments\n");
        return 1;
    }
    const int n = 1 << log_n;
    const std::size_t bytes = std::size_t(n) * sizeof(Complex);
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    if (!fftw_init_threads()) { std::fprintf(stderr, "FFTW thread initialization failed\n"); return 1; }
    fftw_plan_with_nthreads(threads);
    fftw_set_timelimit(10.0);

    Buffer input(n), x(n), y(n), expected(n);
    const auto init = Clock::now();
    Buffer w(n / 8);
    OTFFT_MISC::init_Wr1(8, n, w.data);
    const double table_setup_us = elapsedUs(init);

    const auto plan_start = Clock::now();
    auto* fftw_x = reinterpret_cast<fftw_complex*>(x.data);
    fftw_plan forward = fftw_plan_dft_1d(n, fftw_x, fftw_x, FFTW_FORWARD, FFTW_MEASURE);
    const double forward_plan_us = elapsedUs(plan_start);
    const auto inverse_plan_start = Clock::now();
    fftw_plan inverse = fftw_plan_dft_1d(n, fftw_x, fftw_x, FFTW_BACKWARD, FFTW_MEASURE);
    const double inverse_plan_us = elapsedUs(inverse_plan_start);
    if (!forward || !inverse) { std::fprintf(stderr, "FFTW plan failed\n"); return 1; }

    for (int i = 0; i < n; ++i)
    {
        input.data[i].Re = std::sin(i * 0.001) + std::cos(i * 0.000037);
        input.data[i].Im = std::cos(i * 0.0013) - std::sin(i * 0.000023);
    }
    auto run = [&](int mode, bool inv) {
        const auto start = Clock::now();
        std::memcpy(x.data, input.data, bytes);
        if (mode == 0)
        {
            if (inv) OTFFT_AVX2::OTFFT_AVXDIF8omp::inv0(log_n, x.data, y.data, w.data);
            else OTFFT_AVX2::OTFFT_AVXDIF8omp::fwd0(log_n, x.data, y.data, w.data);
        }
        else if (mode == 1)
        {
            if (inv) OTFFT_AVX2::OTFFT_AVXDIF8exp::inv0(log_n, x.data, y.data);
            else OTFFT_AVX2::OTFFT_AVXDIF8exp::fwd0(log_n, x.data, y.data);
        }
        else fftw_execute(inv ? inverse : forward);
        return elapsedUs(start);
    };

    for (int direction = 0; direction < 2; ++direction)
    {
        run(2, direction != 0);
        std::memcpy(expected.data, x.data, bytes);
        for (int mode = 0; mode < 2; ++mode)
        {
            run(mode, direction != 0);
            check(x.data, expected.data, n);
        }
    }

    const int reps = log_n == 19 ? 4 : log_n == 20 ? 3 : 2;
    for (int round = 1; round <= 5; ++round)
    {
        for (int order = 0; order < 2; ++order)
        {
            const bool inv = ((round + order) % 2 == 0);
            std::vector<double> times[3], table_exp, table_fftw, exp_fftw;
            for (int batch = 0; batch < 7; ++batch)
            {
                double totals[3] = {0, 0, 0};
                for (int r = 0; r < reps; ++r)
                {
                    for (int j = 0; j < 3; ++j)
                    {
                        const int mode = (j + batch + r + round) % 3;
                        totals[mode] += run(mode, inv);
                    }
                }
                for (int mode = 0; mode < 3; ++mode)
                    times[mode].push_back(totals[mode] / reps);
                table_exp.push_back(totals[0] / totals[1]);
                table_fftw.push_back(totals[0] / totals[2]);
                exp_fftw.push_back(totals[1] / totals[2]);
            }
            std::printf("%d,%d,%d,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.5f,%.5f,%.5f\n",
                round, log_n, threads, inv ? "inverse" : "forward", table_setup_us,
                forward_plan_us, inverse_plan_us, median(times[0]), median(times[1]),
                median(times[2]), median(table_exp), median(table_fftw), median(exp_fftw));
            std::fflush(stdout);
        }
    }
    fftw_destroy_plan(forward);
    fftw_destroy_plan(inverse);
    fftw_cleanup_threads();
}
