#include "otfft_complex.h"
#include <fftw3.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Complex = OTFFT::complex_t;
using Clock = std::chrono::steady_clock;
using Transform = void (*)(int, int, Complex*, Complex*);

extern "C" void baseline(int, int, Complex*, Complex*);
extern "C" void candidate(int, int, Complex*, Complex*);

struct Buffer
{
    Complex* data;
    explicit Buffer(int n) : data(static_cast<Complex*>(fftw_malloc(n * sizeof(Complex))))
    {
        if (!data) { std::fprintf(stderr, "allocation failed\n"); std::exit(1); }
    }
    ~Buffer() { fftw_free(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

int main(int argc, char** argv)
{
    if (argc != 4) {
        std::fprintf(stderr, "usage: twiddle-reuse <log2 N> <radix 8|16> <threads>\n");
        return 1;
    }
    const int log_n = std::atoi(argv[1]);
    const int radix = std::atoi(argv[2]);
    const int threads = std::atoi(argv[3]);
    if ((log_n != 18 && log_n != 20) || (radix != 8 && radix != 16) || threads < 1) {
        std::fprintf(stderr, "invalid arguments\n");
        return 1;
    }
    const int n = 1 << log_n;
    const std::size_t bytes = std::size_t(n) * sizeof(Complex);
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    Buffer input(n), x(n), y(n), expected(n);
    for (int i = 0; i < n; ++i) {
        input.data[i].Re = std::sin(i * 0.001) + std::cos(i * 0.000037);
        input.data[i].Im = std::cos(i * 0.0013) - std::sin(i * 0.000023);
    }
    fftw_plan plan = fftw_plan_dft_1d(n, reinterpret_cast<fftw_complex*>(input.data),
        reinterpret_cast<fftw_complex*>(expected.data), FFTW_FORWARD, FFTW_ESTIMATE);
    if (!plan) { std::fprintf(stderr, "FFTW plan failed\n"); return 1; }
    fftw_execute(plan);

    auto run = [&](Transform transform) {
        std::memcpy(x.data, input.data, bytes);
        const auto start = Clock::now();
        transform(log_n, radix, x.data, y.data);
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    };
    for (Transform transform : {baseline, candidate}) {
        run(transform);
        double diff = 0, norm = 0;
        for (int i = 0; i < n; ++i) {
            const double re = x.data[i].Re - expected.data[i].Re;
            const double im = x.data[i].Im - expected.data[i].Im;
            diff += re * re + im * im;
            norm += expected.data[i].Re * expected.data[i].Re
                + expected.data[i].Im * expected.data[i].Im;
        }
        const double error = std::sqrt(diff / norm);
        if (!(error < 1e-10)) {
            std::fprintf(stderr, "FFT validation failed: %.4g\n", error);
            return 1;
        }
    }
    const int reps = log_n == 18 ? 8 : 4;
    std::vector<double> original, modified, ratios;
    for (int batch = 0; batch < 11; ++batch) {
        double base_total = 0, new_total = 0;
        for (int r = 0; r < reps; ++r) {
            if ((batch + r) % 2 == 0) {
                base_total += run(baseline);
                new_total += run(candidate);
            } else {
                new_total += run(candidate);
                base_total += run(baseline);
            }
        }
        original.push_back(base_total / reps);
        modified.push_back(new_total / reps);
        ratios.push_back(new_total / base_total);
    }
    std::sort(original.begin(), original.end());
    std::sort(modified.begin(), modified.end());
    std::sort(ratios.begin(), ratios.end());
    std::printf("%d,%d,%d,%.3f,%.3f,%.5f\n",
        log_n, radix, threads, original[5], modified[5], ratios[5]);
    fftw_destroy_plan(plan);
}
