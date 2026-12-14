// Timing probe: probe2 i|e N SECONDS THREADS -> best time per transform, in us
//   i: RealFFT::inv, e: RealDCT::inv
#include "otfft.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <omp.h>
#include <mm_malloc.h>
int main(int argc, char** argv)
{
    const char kind = argv[1][0]; const int n = atoi(argv[2]); const double secs = atof(argv[3]);
    omp_set_num_threads(argc > 4 ? atoi(argv[4]) : 1);
    auto* x = (OTFFT::complex_t*)_mm_malloc(sizeof(OTFFT::complex_t) * n, 64);
    auto* r = (double*)_mm_malloc(sizeof(double) * n, 64);
    for (int i = 0; i < n; i++) { x[i] = OTFFT::complex_t(i % 7 - 3, i % 5 - 2); r[i] = i % 11 - 5; }
    OTFFT::RealFFTPtr rf; OTFFT::RealDCTPtr dc;
    if (kind == 'i') rf = OTFFT::Factory::createRealFFT(n); else dc = OTFFT::Factory::createDCT(n);
    using clk = std::chrono::steady_clock;
    auto run = [&] { if (rf) rf->invn(x, r); else dc->invn(r); };
    int reps = 1; double best = 1e30;
    for (;;) { auto t0 = clk::now(); for (int i = 0; i < reps; i++) run();
               double dt = std::chrono::duration<double>(clk::now() - t0).count(); if (dt > 0.01) break; reps *= 2; }
    const auto end = clk::now() + std::chrono::duration<double>(secs);
    while (clk::now() < end) {
        auto t0 = clk::now(); for (int i = 0; i < reps; i++) run();
        double dt = std::chrono::duration<double>(clk::now() - t0).count() / reps; if (dt < best) best = dt;
    }
    std::printf("%c %d %.4f us\n", kind, n, best * 1e6);
}
