// rprobe: kind(c|r|d) N threads seconds [tuning|-] [offset]; median ns per call over blocks of calls (resident)
#include "otfft.h"
#include <omp.h>
#include <immintrin.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>
int main(int argc, char** argv) {
    char kind = argv[1][0]; int n = atoi(argv[2]), t = atoi(argv[3]); double sec = atof(argv[4]);
    int off = argc > 6 ? atoi(argv[6]) : 0;
    if (argc > 5 && argv[5][0] != '-') { std::string e; if (!OTFFT::loadTuningFile(argv[5], e)) { fprintf(stderr, "%s\n", e.c_str()); return 1; } }
    omp_set_num_threads(t);
    auto* x = (double*)_mm_malloc(sizeof(double) * (2 * n + 2 * off), 4096) + 2 * off;
    auto* y = (OTFFT::complex_t*)_mm_malloc(sizeof(OTFFT::complex_t) * (n + off), 4096) + off;
    auto* w = (double*)_mm_malloc(sizeof(double) * n, 4096);
    for (int i = 0; i < 2 * n; i++) x[i] = rand() / (double)RAND_MAX - 0.5;
    OTFFT::ComplexFFTPtr c; OTFFT::RealFFTPtr r; OTFFT::RealDCTPtr d;
    if (kind == 'c') c = OTFFT::Factory::createComplexFFT(n);
    else if (kind == 'r') r = OTFFT::Factory::createRealFFT(n);
    else d = OTFFT::Factory::createDCT(n);
    auto run = [&] {
        if (c) c->fwd0((OTFFT::complex_t*)x);
        else if (r) r->fwd0(x, y);
        else d->fwd0(x);
    };
    for (int i = 0; i < 50; i++) run();
    std::vector<double> v;
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < sec) {
        const int R = 20;
        auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < R; i++) run();
        auto b = std::chrono::steady_clock::now();
        v.push_back(std::chrono::duration<double, std::nano>(b - a).count() / R);
    }
    std::sort(v.begin(), v.end());
    printf("%c %d %d %.0f\n", kind, n, t, v[v.size() / 2]);
    (void)w;
}
