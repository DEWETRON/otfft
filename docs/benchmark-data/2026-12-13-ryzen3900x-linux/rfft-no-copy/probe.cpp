// Times OTFFT's complex (and real) FFT of one length with one thread: median of R repeats of a batch of calls.
// usage: probe KIND(c|r) N SECONDS
#include "otfft.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <omp.h>
int main(int argc, char** argv)
{
    omp_set_num_threads(1);
    const char kind = argv[1][0];
    const int n = std::atoi(argv[2]);
    const double secs = argc > 3 ? std::atof(argv[3]) : 1.0;
    OTFFT::complex_t* x = (OTFFT::complex_t*)OTFFT::simd_malloc(n * sizeof(OTFFT::complex_t));
    OTFFT::complex_t* y = (OTFFT::complex_t*)OTFFT::simd_malloc(n * sizeof(OTFFT::complex_t));
    double* r = (double*)OTFFT::simd_malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) { x[i] = OTFFT::complex_t(std::rand() / 1e9, 0.5); r[i] = std::rand() / 1e9; }
    auto cf = kind == 'c' ? OTFFT::Factory::createComplexFFT(n) : nullptr;
    auto rf = kind == 'r' ? OTFFT::Factory::createRealFFT(n) : nullptr;
    auto run = [&] { if (cf) cf->fwd0(x); else rf->fwd0(r, x); };
    std::vector<double> t;
    int batch = std::max(1, int(2e6 / n));
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) {
        auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < batch; i++) run();
        auto b = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double, std::micro>(b - a).count() / batch);
    }
    std::sort(t.begin(), t.end());
    std::printf("%c %d %.3f us\n", kind, n, t[t.size() / 2]);
}
