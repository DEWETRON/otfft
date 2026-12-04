#include "otfft.h"
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char** argv)
{
    omp_set_num_threads(std::atoi(argv[1]));
    for (int i = 2; i < argc; ++i)
    {
        const int n = std::atoi(argv[i]);
        std::vector<OTFFT::complex_t> x(n), s(n);
        for (int k = 0; k < n; ++k) s[k] = OTFFT::complex_t(std::sin(0.01 * k), 0.3);
        auto f = OTFFT::Factory::createComplexFFT(n);
        std::vector<double> t;
        for (int r = 0; r < 100; ++r) { x = s; double a = omp_get_wtime(); f->fwd0(OTFFT::complex_vector{x.data()}); t.push_back(omp_get_wtime() - a); }
        std::sort(t.begin(), t.end());
        std::printf("threads=%s L=%d %.1f us (%.2f ns/pt)\n", argv[1], n, 1e6 * t[t.size() / 2], 1e9 * t[t.size() / 2] / n);
    }
}
