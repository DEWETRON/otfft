// probe: complex fwd, N threads seconds [tuning file]; prints median ns per call over repeated calls (resident)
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
    int n = atoi(argv[1]), t = atoi(argv[2]); double sec = atof(argv[3]);
    int off = argc > 5 ? atoi(argv[5]) : 0;
    if (argc > 4 && argv[4][0] != '-') { std::string e; if (!OTFFT::loadTuningFile(argv[4], e)) { fprintf(stderr, "%s\n", e.c_str()); return 1; } }
    omp_set_num_threads(t);
    auto* x = (OTFFT::complex_t*)_mm_malloc(sizeof(OTFFT::complex_t) * (n + off), 4096) + off;
    for (int i = 0; i < n; i++) x[i] = OTFFT::complex_t(rand() / (double)RAND_MAX - 0.5, rand() / (double)RAND_MAX - 0.5);
    auto f = OTFFT::Factory::createComplexFFT(n);
    for (int i = 0; i < 50; i++) f->fwd0(x);
    std::vector<double> v;
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < sec) {
        const int R = 20;
        auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < R; i++) f->fwd0(x);
        auto b = std::chrono::steady_clock::now();
        v.push_back(std::chrono::duration<double, std::nano>(b - a).count() / R);
    }
    std::sort(v.begin(), v.end());
    printf("%d %d %.0f\n", n, t, v[v.size() / 2]);
}
