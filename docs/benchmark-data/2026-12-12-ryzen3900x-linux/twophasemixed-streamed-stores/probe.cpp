#include "otfft.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <omp.h>
#include <immintrin.h>
// times fwd of a complex FFT (resident input), median of repeats, for each length on the command line
int main(int argc, char** argv)
{
    omp_set_num_threads(std::getenv("THREADS") ? std::atoi(std::getenv("THREADS")) : 1);
    for (int a = 1; a < argc; ++a)
    {
        const int n = std::atoi(argv[a]);
        auto fft = OTFFT::Factory::createComplexFFT(n);
        OTFFT::complex_t* xs = static_cast<OTFFT::complex_t*>(_mm_malloc(sizeof(OTFFT::complex_t) * n, 64)); std::vector<OTFFT::complex_t> dummy; struct { OTFFT::complex_t* p; OTFFT::complex_t& operator[](int i) { return p[i]; } OTFFT::complex_t* data() { return p; } } x{xs};
        for (int i = 0; i < n; ++i) x[i] = OTFFT::complex_t(std::sin(i * 0.37), std::cos(i * 0.11));
        std::vector<double> t;
        for (int r = 0; r < 41; ++r)
        {
            auto t0 = std::chrono::steady_clock::now();
            fft->fwd(OTFFT::complex_vector{x.data()});
            auto t1 = std::chrono::steady_clock::now();
            t.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            fft->inv(OTFFT::complex_vector{x.data()});
        }
        std::sort(t.begin(), t.end());
        std::printf("%d %.1f\n", n, t[t.size() / 2]);
    }
}
