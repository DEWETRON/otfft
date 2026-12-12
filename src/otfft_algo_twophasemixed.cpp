// Copyright DEWETRON GmbH 2026
// TwoPhaseMixed (decision D40): a threaded complex FFT in two parallel phases for lengths that are
// not a power of two, built from OTFFT's own serial plans of the two factors.
//
// N = R * M, x[n] with n = R*m + r (m < M, r < R). With F_r the FFT of size M of x[R*m + r]:
//     X[k + q*M] = sum over r of  W_R^(r*q) * ( W_N^(r*k) * F_r[k] )
//
// Phase 1: a work item is a strip of C neighbouring r. The C sequences x[R*m + r] are gathered
//          into a tile (each load moves C neighbouring values), transformed by the plan of size M,
//          and stored to y[k*R + r].
// Phase 2: a work item is a strip of C neighbouring k. The row y[k*R + r], r < R, is multiplied by
//          W_N^(r*k) while it is copied into the tile, transformed by the plan of size R, and the
//          C results are stored to x[k + q*M].
// Both phases run in one OpenMP parallel region (one barrier between them). x is input and output,
// y is the work array of N values. The plans of the factors are shared by the threads (they only
// read their tables); every thread has its own tile and work area. The scale factor of the six
// transform functions is folded into the table of the factors W_N^(r*k).

#include "otfft_types.h"
#include "otfft_misc.h"
#include "otfft.h"
#include "otfft_platform.h"

#ifdef USE_AVX2
#include "otfft_avx2.h"
#endif
#ifdef USE_AVX512
#include "otfft_avx512.h"
#endif
#ifdef USE_AVX
#include "otfft_avx.h"
#endif
#ifdef USE_SSE2
#include "otfft_sse2.h"
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace OTFFT_NAMESPACE
{
    namespace OTFFT_TwoPhaseMixed
    {
        // values per strip: C neighbouring complex values are 64 bytes, one cache line
        constexpr int C = 4;

        // The factor M of N = R*M: the largest divisor of n that is at most sqrt(n). 0 if the split
        // is not useful: M below 32, or R more than 16 times M (n has a large prime factor).
        int chooseM(const int n) noexcept
        {
            if (n < 1024) return 0;
            int m = static_cast<int>(std::sqrt(static_cast<double>(n)));
            while (m > 1 && static_cast<long long>(m + 1) * (m + 1) <= n) ++m;
            while (m > 1 && static_cast<long long>(m) * m > n) --m;
            for (; m >= 32; --m)
            {
                if (n % m == 0) return (n / m <= 16 * m) ? m : 0;
            }
            return 0;
        }

        // Whether a plan made with `threads` OpenMP threads writes phase 1's rows of the work array with
        // non-temporal stores (D62): with several threads, if the rows are whole cache lines (R a multiple
        // of C). Measured on a Ryzen 9 3900X with 12 threads: 0.88 to 0.93 of the time with a resident input
        // (complex 100,000 and 1,000,000, real 1,000,000), the same with a fresh one. With one thread only
        // 750,000 and 1,000,000 gained; 600,000 was 1.07 times slower and 1,500,000 to 2,500,000 the same.
        inline bool streamsWork(const int threads, const int r) noexcept
        {
            return threads > 1 && r % C == 0;
        }

        struct FFT0 : FFT_IF
        {
            int N = 0, M = 0, R = 0;
            bool stream = false;                 // phase 1 streams its rows of y (D62)
            ::OTFFT_NAMESPACE::FFT0 fftM, fftR;   // plans of the two factors (serial at these sizes)
            std::vector<complex_t> lo;           // W_N^e for e < M
            std::vector<complex_t> hi[3];        // scale * W_N^(q*M), q < R, scale 1, 1/N, 1/sqrt(N)
            simd_array<complex_t> buffers;       // per thread: a tile of C*max(M,R) values and a work area of max(M,R)
            size_t per_thread = 0;
            int nbuffers = 0;

            FFT0() noexcept {}
            FFT0(const int n) { setup(n); }

            void setup(const int n)
            {
                const int m = chooseM(n);
                if (m == 0) throw std::domain_error("OTFFT TwoPhaseMixed: the length has no useful factor pair");
                N = n; M = m; R = n / m;
                fftM.setup(M);
                fftR.setup(R);

                lo.resize(static_cast<size_t>(M));
                for (int i = 0; i < M; i++) lo[static_cast<size_t>(i)] = unit(i, N);
                const double scales[3] = {1.0, 1.0/N, 1.0/std::sqrt(double(N))};
                for (int t = 0; t < 3; t++) {
                    hi[t].resize(static_cast<size_t>(R));
                    for (int q = 0; q < R; q++) {
                        const complex_t w = unit(static_cast<long long>(q) * M, N);
                        hi[t][static_cast<size_t>(q)] = complex_t(w.Re*scales[t], w.Im*scales[t]);
                    }
                }

                int nt = 1;
#ifdef _OPENMP
                nt = omp_get_max_threads();
#endif
                nbuffers = nt;
                stream = streamsWork(nt, R);
                const size_t big = static_cast<size_t>(M > R ? M : R);
                per_thread = (C + 1) * big;
                buffers.setup(static_cast<int>(per_thread * static_cast<size_t>(nt)));
            }

            void setup2(const int n) { setup(1 << n); }

            static complex_t unit(const long long e, const int n)
            {
                const long double theta = -2.0L * 3.14159265358979323846264338327950288L * (long double)e / (long double)n;
                return complex_t(double(cosl(theta)), double(sinl(theta)));
            }

            // in: the input, read in phase 1 only; nullptr for a transform in place, which reads x (D48)
            template <bool inv> void transform(const int scale, const complex_t* in, complex_vector x, complex_vector y) const noexcept
            {
                const complex_t* const input = in ? in : x;
                // phase 1 writes its rows of y with non-temporal stores (D62) if the plan streams and y is
                // 64-byte aligned (every row of C values is then one cache line, since R is a multiple of C)
                const bool nty = stream && (reinterpret_cast<std::uintptr_t>(&y[0]) & 63) == 0;
                const complex_t* const H = hi[scale].data();
                const complex_t* const L = lo.data();
                complex_t* const base = &buffers;
#ifdef _OPENMP
                // never more threads than buffers (set at plan time) or than the user allows now
                const int nthreads = nbuffers < omp_get_max_threads() ? nbuffers : omp_get_max_threads();
#pragma omp parallel num_threads(nthreads)
#endif
                {
#ifdef _OPENMP
                    const int t = omp_get_thread_num();
#else
                    const int t = 0;
#endif
                    const size_t big = static_cast<size_t>(M > R ? M : R);
                    complex_t* const tile = base + static_cast<size_t>(t) * per_thread;
                    complex_t* const work = tile + C * big;

#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                    for (int r0 = 0; r0 < R; r0 += C) {
                        const int c = R - r0 < C ? R - r0 : C;
                        for (int m = 0; m < M; m++) {
                            const complex_t* const src = input + static_cast<size_t>(R) * m + r0;
                            for (int b = 0; b < c; b++) tile[static_cast<size_t>(b) * M + m] = src[b];
                        }
                        for (int b = 0; b < c; b++) {
                            complex_t* const v = tile + static_cast<size_t>(b) * M;
                            if (inv) fftM.inv0(v, work); else fftM.fwd0(v, work);
                        }
                        if (nty) {
                            for (int k = 0; k < M; k++) {
                                complex_t* const dst = y + static_cast<size_t>(k) * R + r0;
                                for (int b = 0; b < C; b++) {
                                    const double* const src = reinterpret_cast<const double*>(tile + static_cast<size_t>(b) * M + k);
                                    _mm_stream_pd(reinterpret_cast<double*>(dst + b), _mm_loadu_pd(src));
                                }
                            }
                        }
                        else for (int k = 0; k < M; k++) {
                            complex_t* const dst = y + static_cast<size_t>(k) * R + r0;
                            for (int b = 0; b < c; b++) dst[b] = tile[static_cast<size_t>(b) * M + k];
                        }
                    }
                    // each thread's streamed stores are visible before the barrier: y is complete after it
                    if (nty) _mm_sfence();
#ifdef _OPENMP
#pragma omp barrier
#endif

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (int k0 = 0; k0 < M; k0 += C) {
                        const int c = M - k0 < C ? M - k0 : C;
                        for (int b = 0; b < c; b++) {
                            const int k = k0 + b;
                            const complex_t* const row = y + static_cast<size_t>(k) * R;
                            complex_t* const v = tile + static_cast<size_t>(b) * R;
                            int q = 0, rem = 0;   // r*k = q*M + rem (mod N)
                            for (int r = 0; r < R; r++) {
                                const complex_t h = H[q], l = L[rem];
                                const double wr = h.Re*l.Re - h.Im*l.Im;
                                const double wi = inv ? -(h.Re*l.Im + h.Im*l.Re) : (h.Re*l.Im + h.Im*l.Re);
                                const complex_t a = row[r];
                                v[r] = complex_t(a.Re*wr - a.Im*wi, a.Re*wi + a.Im*wr);
                                rem += k;
                                if (rem >= M) { rem -= M; if (++q == R) q = 0; }
                            }
                            if (inv) fftR.inv0(v, work); else fftR.fwd0(v, work);
                        }
                        for (int q = 0; q < R; q++) {
                            complex_t* const dst = x + static_cast<size_t>(q) * M + k0;
                            for (int b = 0; b < c; b++) dst[b] = tile[static_cast<size_t>(b) * R + q];
                        }
                    }
                }
            }

            // scale: 0 = none, 1 = 1/N, 2 = 1/sqrt(N)
            void fwd(complex_vector x, complex_vector y) const noexcept { transform<false>(1, nullptr, x, y); }
            void fwd0(complex_vector x, complex_vector y) const noexcept { transform<false>(0, nullptr, x, y); }
            void fwdu(complex_vector x, complex_vector y) const noexcept { transform<false>(2, nullptr, x, y); }
            void fwdn(complex_vector x, complex_vector y) const noexcept { transform<false>(1, nullptr, x, y); }

            void inv(complex_vector x, complex_vector y) const noexcept { transform<true>(0, nullptr, x, y); }
            void inv0(complex_vector x, complex_vector y) const noexcept { transform<true>(0, nullptr, x, y); }
            void invu(complex_vector x, complex_vector y) const noexcept { transform<true>(2, nullptr, x, y); }
            void invn(complex_vector x, complex_vector y) const noexcept { transform<true>(1, nullptr, x, y); }

            // phase 1 gathers its strips from in instead of x (D48)
            bool fwd0From(const complex_t* in, complex_vector x, complex_vector y) const noexcept
            {
                transform<false>(0, in, x, y);
                return true;
            }
        };

        std::unique_ptr<FFT_IF> instance() { return std::unique_ptr<FFT_IF>(new FFT0()); }

        // whether a plan of n made now streams phase 1's rows of the work array (test hook, D62)
        bool streamsWorkAt(const int n) noexcept
        {
            int nt = 1;
#ifdef _OPENMP
            nt = omp_get_max_threads();
#endif
            const int m = chooseM(n);
            return m != 0 && streamsWork(nt, n / m);
        }
    }
}
