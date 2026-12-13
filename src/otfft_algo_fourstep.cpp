// Copyright DEWETRON GmbH 2026
// FourStep (decision D63): a complex FFT of 2^16 to 2^24 values for one thread, built from OTFFT's own serial
// plans of two factors. The default table gives it to the AVX2 and AVX-512 backends at 2^23 and 2^24 with one
// thread, where TwoPhase's strided accesses meet in a few L2 sets on contiguous pages (D53) and DIF16 makes six
// passes over the array (D52).
//
// N = R * M, x[n] with n = R*m + r (m < M, r < R), and k = k1 + M*k2 (k1 < M, k2 < R):
//     X[k1 + M*k2] = sum over r of  W_R^(r*k2) * ( W_N^(r*k1) * F_r[k1] ),  F_r = FFT of size M of x[R*m + r]
//
// Phase 1: a strip of C = 16 neighbouring r (256 bytes of every strided row) is gathered into a tile of 16 rows
//          of M values, each row is transformed by the plan of size M (in the L1 / L2 cache), and the values,
//          times W_N^(r*k1) and the scale, go to y[k1*R + r]: 256 bytes per row of y.
// Phase 2: blocks of 4 rows k1 of y (contiguous, R values each) are transformed in place by the plan of size R
//          (in the L2 cache), and their values are interleaved into x[k1 + M*k2]: one 64-byte line per k2.
// The strided side of both phases moves whole cache lines. Rows of y in phase 1 and the lines of x in phase 2
// are written with non-temporal stores when the array is 64-byte aligned: they are not read again in the phase.
// M = 2^10 for every length from 2^20: the tile of phase 1 is 16 * 2^10 values (256 KB) and the rows of phase 2
// are 2^13 or 2^14 values (128 or 256 KB) at 2^23 and 2^24. x is input and output, y is the work array of N
// values. The plan is not threaded; its tile and work area belong to the plan, as with the other classes.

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

#include "otfft_tuning.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <emmintrin.h>

namespace OTFFT_NAMESPACE
{
    namespace OTFFT_FourStep
    {
        // the lengths 2^MIN_LOG to 2^MAX_LOG are supported
        constexpr int MIN_LOG = 16;
        constexpr int MAX_LOG = 24;
        // columns per strip of phase 1 (256 bytes of a row) and rows per block of phase 2 (64 bytes of x)
        constexpr int C = 16;
        constexpr int B = 4;

        // log2 of M for a length 2^log_n: 2^10 from 2^20 (measured at 2^23 and 2^24, D63), else half of log_n
        inline int logM(const int log_n) noexcept
        {
            return log_n >= 20 ? 10 : log_n / 2;
        }

        struct FFT0 : FFT_IF
        {
            int N = 0, M = 0, R = 0, log_N = 0, log_M = 0;
            ::OTFFT_NAMESPACE::FFT0 fftM, fftR;   // plans of the two factors, made for one thread
            std::vector<complex_t> lo;           // W_N^e for e < M
            std::vector<complex_t> hi[3];        // scale * W_N^(j*M), j < R, scale 1, 1/N, 1/sqrt(N)
            simd_array<complex_t> buffers;       // the tile of C*M values and a work area of max(M, R) values

            FFT0() noexcept {}
            FFT0(const int n) { setup(n); }

            void setup(int n)
            {
                int l = 0;
                for (; n > 1; n >>= 1) l++;
                setup2(l);
            }

            void setup2(const int n)
            {
                if (n < MIN_LOG || n > MAX_LOG)
                    throw std::domain_error("OTFFT FourStep supports the lengths 2^16 to 2^24 only");
                log_N = n; N = 1 << n;
                log_M = logM(n); M = 1 << log_M; R = N / M;
                fftM.setup(M, false, true);
                fftR.setup(R, false, true);

                lo.resize(static_cast<size_t>(M));
                for (int i = 0; i < M; i++) lo[static_cast<size_t>(i)] = unit(i, N);
                const double scales[3] = {1.0, 1.0/N, 1.0/std::sqrt(double(N))};
                for (int t = 0; t < 3; t++) {
                    hi[t].resize(static_cast<size_t>(R));
                    for (int j = 0; j < R; j++) {
                        const complex_t w = unit(static_cast<long long>(j) * M, N);
                        hi[t][static_cast<size_t>(j)] = complex_t(w.Re*scales[t], w.Im*scales[t]);
                    }
                }
                const size_t big = static_cast<size_t>(M > R ? M : R);
                buffers.setup(static_cast<int>(static_cast<size_t>(C) * M + big));
            }

            static complex_t unit(const long long e, const int n)
            {
                const long double theta = -2.0L * 3.14159265358979323846264338327950288L * (long double)e / (long double)n;
                return complex_t(double(cosl(theta)), double(sinl(theta)));
            }

            // in: the input, read in phase 1 only; nullptr for a transform in place, which reads x (D45)
            template <bool inv> void transform(const int scale, const complex_t* in, complex_vector x, complex_vector y) const noexcept
            {
                const complex_t* const input = in ? in : x;
                const bool nty = (reinterpret_cast<std::uintptr_t>(&y[0]) & 63) == 0;
                const bool ntx = (reinterpret_cast<std::uintptr_t>(&x[0]) & 63) == 0;
                const complex_t* const H = hi[scale].data();
                const complex_t* const L = lo.data();
                complex_t* const tile = &buffers;
                complex_t* const work = tile + static_cast<size_t>(C) * M;
                const long long mask = N - 1;

                // phase 1: the M-point FFTs of the strided sequences, times W_N^(r*k1), to the rows of y
                for (int r0 = 0; r0 < R; r0 += C) {
                    for (int m = 0; m < M; m++) {
                        const complex_t* const src = input + static_cast<size_t>(R) * m + r0;
                        for (int b = 0; b < C; b++) tile[static_cast<size_t>(b) * M + m] = src[b];
                    }
                    for (int b = 0; b < C; b++) {
                        complex_t* const v = tile + static_cast<size_t>(b) * M;
                        if (inv) fftM.inv0(v, work); else fftM.fwd0(v, work);
                    }
                    for (int k1 = 0; k1 < M; k1++) {
                        complex_t* const dst = y + static_cast<size_t>(k1) * R + r0;
                        for (int b = 0; b < C; b++) {
                            const long long e = (static_cast<long long>(r0 + b) * k1) & mask;
                            const complex_t h = H[e >> log_M], l = L[e & (M - 1)];
                            complex_t w(h.Re*l.Re - h.Im*l.Im, h.Re*l.Im + h.Im*l.Re);
                            if (inv) w.Im = -w.Im;
                            const complex_t a = tile[static_cast<size_t>(b) * M + k1];
                            const complex_t v(a.Re*w.Re - a.Im*w.Im, a.Re*w.Im + a.Im*w.Re);
                            if (nty) _mm_stream_pd(reinterpret_cast<double*>(dst + b), _mm_set_pd(v.Im, v.Re));
                            else dst[b] = v;
                        }
                    }
                }

                // phase 2: the R-point FFTs of blocks of B rows of y, in place, interleaved into x
                for (int k1 = 0; k1 < M; k1 += B) {
                    for (int b = 0; b < B; b++) {
                        complex_t* const row = y + static_cast<size_t>(k1 + b) * R;
                        if (inv) fftR.inv0(row, work); else fftR.fwd0(row, work);
                    }
                    const complex_t* const rows = y + static_cast<size_t>(k1) * R;
                    for (int k2 = 0; k2 < R; k2++) {
                        complex_t* const dst = x + k1 + static_cast<size_t>(M) * k2;
                        for (int b = 0; b < B; b++) {
                            const complex_t v = rows[static_cast<size_t>(b) * R + k2];
                            if (ntx) _mm_stream_pd(reinterpret_cast<double*>(dst + b), _mm_set_pd(v.Im, v.Re));
                            else dst[b] = v;
                        }
                    }
                }
                // the non-temporal stores are weakly ordered: visible to the caller after the fence
                if (nty || ntx) _mm_sfence();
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

            // phase 1 gathers its strips from in instead of x (D45)
            bool fwd0From(const complex_t* in, complex_vector x, complex_vector y) const noexcept override
            {
                transform<false>(0, in, x, y);
                return true;
            }
        };

        std::unique_ptr<FFT_IF> instance() { return std::unique_ptr<FFT_IF>(new FFT0()); }
    }
}
