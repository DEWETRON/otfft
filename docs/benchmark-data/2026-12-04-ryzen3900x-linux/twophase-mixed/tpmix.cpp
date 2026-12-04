// Scratch prototype: a two-phase threaded complex FFT for any N = R*M built from OTFFT's own
// serial plans (public API), against the library's complex FFT of N. Not library code.
//   x[n], n = R*m + r. Phase 1: for each r, F_r[k] = FFT_M(x[R*m + r]) -> y[k*R + r].
//   Phase 2: for each k, X[k + q*M] = FFT_R( y[k*R + r] * W_N^(r*k) )[q].
// Strips of C neighbouring r (phase 1) or k (phase 2) so that loads and stores move C*16 bytes.
#include "otfft.h"
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using OTFFT::complex_t;

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char** argv)
{
    const int R = argc > 1 ? std::atoi(argv[1]) : 500;
    const int M = argc > 2 ? std::atoi(argv[2]) : 1000;
    const int T = argc > 3 ? std::atoi(argv[3]) : 12;
    const int C = 4;
    const int N = R * M;
    omp_set_num_threads(T);

    std::vector<complex_t> src(N);
    for (int i = 0; i < N; ++i) src[i] = complex_t(std::sin(0.001 * i) + 0.2 * std::cos(0.37 * i), 0.5 * std::sin(0.013 * i));
    complex_t* x = static_cast<complex_t*>(aligned_alloc(64, sizeof(complex_t) * N));
    complex_t* y = static_cast<complex_t*>(aligned_alloc(64, sizeof(complex_t) * N));
    complex_t* ref = static_cast<complex_t*>(aligned_alloc(64, sizeof(complex_t) * N));

    // twiddles W_N^e, e = q*M + rem: hi[q] = W_N^(q*M), lo[rem] = W_N^rem
    std::vector<complex_t> lo(M), hi(R);
    for (int i = 0; i < M; ++i) { const long double t = -2.0L * M_PIl * i / N; lo[i] = complex_t(double(cosl(t)), double(sinl(t))); }
    for (int j = 0; j < R; ++j) { const long double t = -2.0L * M_PIl * (long double)j * M / N; hi[j] = complex_t(double(cosl(t)), double(sinl(t))); }

    // per-thread plans and tiles (an OTFFT plan has its own work buffer: one per thread)
    std::vector<OTFFT::ComplexFFTPtr> pm(T), pr(T);
    std::vector<std::vector<complex_t>> tiles(T);
    for (int t = 0; t < T; ++t)
    {
        pm[t] = OTFFT::Factory::createComplexFFT(M);
        pr[t] = OTFFT::Factory::createComplexFFT(R);
        tiles[t].resize(size_t(C) * std::max(M, R));
    }
    auto lib = OTFFT::Factory::createComplexFFT(N);

    auto twophase = [&]() {
#pragma omp parallel
        {
            const int t = omp_get_thread_num();
            complex_t* tile = tiles[t].data();
#pragma omp for schedule(static)
            for (int r0 = 0; r0 < R; r0 += C)
            {
                const int c = std::min(C, R - r0);
                for (int m = 0; m < M; ++m)
                    for (int b = 0; b < c; ++b) tile[size_t(b) * M + m] = x[size_t(R) * m + r0 + b];
                for (int b = 0; b < c; ++b) pm[t]->fwd0(OTFFT::complex_vector{tile + size_t(b) * M});
                for (int k = 0; k < M; ++k)
                    for (int b = 0; b < c; ++b) y[size_t(k) * R + r0 + b] = tile[size_t(b) * M + k];
            }
#pragma omp for schedule(static)
            for (int k0 = 0; k0 < M; k0 += C)
            {
                const int c = std::min(C, M - k0);
                for (int b = 0; b < c; ++b)
                {
                    const int k = k0 + b;
                    const complex_t* row = y + size_t(k) * R;
                    complex_t* dst = tile + size_t(b) * R;
                    int q = 0, rem = 0;   // e = r*k = q*M + rem
                    for (int r = 0; r < R; ++r)
                    {
                        const complex_t w(hi[q].Re * lo[rem].Re - hi[q].Im * lo[rem].Im, hi[q].Re * lo[rem].Im + hi[q].Im * lo[rem].Re);
                        const complex_t v = row[r];
                        dst[r] = complex_t(v.Re * w.Re - v.Im * w.Im, v.Re * w.Im + v.Im * w.Re);
                        rem += k; if (rem >= M) { rem -= M; if (++q == R) q = 0; }
                    }
                    pr[t]->fwd0(OTFFT::complex_vector{dst});
                }
                for (int qq = 0; qq < R; ++qq)
                    for (int b = 0; b < c; ++b) x[size_t(k0) + b + size_t(qq) * M] = tile[size_t(b) * R + qq];
            }
        }
    };

    // correctness
    std::memcpy(ref, src.data(), sizeof(complex_t) * N);
    lib->fwd0(OTFFT::complex_vector{ref});
    std::memcpy(x, src.data(), sizeof(complex_t) * N);
    twophase();
    double err = 0, mx = 0;
    for (int i = 0; i < N; ++i)
    {
        err = std::max(err, std::hypot(x[i].Re - ref[i].Re, x[i].Im - ref[i].Im));
        mx = std::max(mx, std::hypot(ref[i].Re, ref[i].Im));
    }
    std::printf("N=%d R=%d M=%d threads=%d  max err / max |X| = %.2e\n", N, R, M, T, err / mx);

    // timing: blocks of consecutive calls, the input copied by one thread before each call
    std::vector<double> tl, tp, tc;
    for (int blk = 0; blk < 10; ++blk)
    {
        for (int v = 0; v < 2; ++v)
            for (int i = 0; i < 25; ++i)
            {
                const double a = omp_get_wtime();
                std::memcpy(x, src.data(), sizeof(complex_t) * N);
                const double b = omp_get_wtime();
                if (v == 0) lib->fwd0(OTFFT::complex_vector{x}); else twophase();
                const double c = omp_get_wtime();
                if (i < 5) continue;
                (v == 0 ? tl : tp).push_back(c - b);
                tc.push_back(b - a);
            }
    }
    std::printf("library %.0f us, two-phase %.0f us, copy %.0f us (medians)\n", 1e6 * median(tl), 1e6 * median(tp), 1e6 * median(tc));
    return 0;
}
