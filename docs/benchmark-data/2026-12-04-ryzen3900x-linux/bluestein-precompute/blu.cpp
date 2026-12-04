#include "otfft.h"
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char** argv)
{
    const int n = std::atoi(argv[1]); omp_set_num_threads(std::atoi(argv[2]));
    std::vector<OTFFT::complex_t> x(n), s(n);
    for (int i = 0; i < n; ++i) s[i] = OTFFT::complex_t(std::sin(0.01 * i), 0.3);
    auto f = OTFFT::Factory::createComplexFFT(n);
    std::vector<double> t;
    for (int i = 0; i < 200; ++i) { x = s; double a = omp_get_wtime(); f->fwd(OTFFT::complex_vector{x.data()}); t.push_back(omp_get_wtime() - a); }
    std::sort(t.begin(), t.end());
    std::printf("n=%d threads=%s median %.1f us\n", n, argv[2], 1e6 * t[t.size() / 2]);
}
