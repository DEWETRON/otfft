// Copyright DEWETRON GmbH 2026
// TwoPhase: see otfft_twophase.h and decision D35. Based on the kernels of OK-Ojisan Template FFT.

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
#ifdef USE_NEON
#include "otfft_neon.h"
#endif

#include "otfft_twophase.h"

#include <cmath>
#include <stdexcept>

namespace OTFFT_NAMESPACE
{
    namespace OTFFT_TwoPhase
    {
        struct FFT0 : FFT_IF
        {
            int N, log_N;
            bool serial;   // made with one thread: the wider strips of SerialShape (D56)
            simd_array<complex_t> weight1, weight2;
            simd_array<complex_t> tile_array;
            std::vector<complex_t> lo;
            std::vector<complex_t> hi[3];   // for the scale factors 1, 1/N and 1/sqrt(N)
            Context cx;

            FFT0() noexcept : N(0), log_N(0), serial(false), cx() {}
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
                    throw std::domain_error("OTFFT TwoPhase supports the lengths 2^16 to 2^24 only");
                log_N = n; N = 1 << n;
                int nt = 1;
#ifdef _OPENMP
                nt = omp_get_max_threads();
#endif
                serial = nt == 1 && n >= SERIAL_WIDE_MIN_LOG && n <= SERIAL_WIDE_MAX_LOG;
                int logm = 0, C = 0;
                shape(n, serial, logm, C);
                const int M = 1 << logm, R = N / M;

                weight1.setup(2*M*C);
                weight2.setup(2*R*C);
                cx.W1 = &weight1;
                cx.W2 = &weight2;
                init_Wt(8, M*C, cx.W1);
                init_Wt(8, R*C, cx.W2);

                lo.resize(M);
                for (int i = 0; i < M; i++) lo[i] = unit(i, N);
                const double scales[3] = {1.0, 1.0/N, 1.0/std::sqrt(double(N))};
                for (int t = 0; t < 3; t++) {
                    hi[t].resize(R);
                    for (int j = 0; j < R; j++) {
                        const complex_t w = unit((long long)j*M, N);
                        hi[t][j] = complex_t(w.Re*scales[t], w.Im*scales[t]);
                    }
                }

                cx.stream = streams(nt, n);
                cx.ntiles = nt;
                cx.tile_size = size_t(M*C > R*C ? M*C : R*C);
                tile_array.setup(2*size_t(nt)*cx.tile_size);
                cx.tiles = &tile_array;
                cx.lo = lo.data();
            }

            static void shape(const int n, const bool serial, int& logm, int& c)
            {
                if (serial) {
                    switch (n) {
                    case 21: logm = SerialShape<21>::logm; c = SerialShape<21>::c; return;
                    case 22: logm = SerialShape<22>::logm; c = SerialShape<22>::c; return;
                    default: break;
                    }
                }
                switch (n) {
                case 16: logm = Shape<16>::logm; c = Shape<16>::c; break;
                case 17: logm = Shape<17>::logm; c = Shape<17>::c; break;
                case 18: logm = Shape<18>::logm; c = Shape<18>::c; break;
                case 19: logm = Shape<19>::logm; c = Shape<19>::c; break;
                case 20: logm = Shape<20>::logm; c = Shape<20>::c; break;
                case 21: logm = Shape<21>::logm; c = Shape<21>::c; break;
                case 22: logm = Shape<22>::logm; c = Shape<22>::c; break;
                case 23: logm = Shape<23>::logm; c = Shape<23>::c; break;
                default: logm = Shape<24>::logm; c = Shape<24>::c; break;
                }
            }

            static complex_t unit(const long long e, const int n)
            {
                const long double theta = -2.0L * 3.14159265358979323846264338327950288L * (long double)e / (long double)n;
                return complex_t(double(cosl(theta)), double(sinl(theta)));
            }

            template <int LOGN, bool inv> void run(const Context& c, const complex_t* in, complex_vector x, complex_vector y) const noexcept
            {
                if (serial) Pass<LOGN, SerialShape<LOGN>::logm, SerialShape<LOGN>::c, inv>::run(c, in, x, y);
                else        Pass<LOGN, Shape<LOGN>::logm, Shape<LOGN>::c, inv>::run(c, in, x, y);
            }

            template <bool inv> void transform(const int scale, const complex_t* in, complex_vector x, complex_vector y) const noexcept
            {
                Context c = cx;
                c.hi = hi[scale].data();
                switch (log_N) {
                case 16: Pass<16, Shape<16>::logm, Shape<16>::c, inv>::run(c, in, x, y); break;
                case 17: Pass<17, Shape<17>::logm, Shape<17>::c, inv>::run(c, in, x, y); break;
                case 18: Pass<18, Shape<18>::logm, Shape<18>::c, inv>::run(c, in, x, y); break;
                case 19: Pass<19, Shape<19>::logm, Shape<19>::c, inv>::run(c, in, x, y); break;
                case 20: Pass<20, Shape<20>::logm, Shape<20>::c, inv>::run(c, in, x, y); break;
                case 21: run<21, inv>(c, in, x, y); break;
                case 22: run<22, inv>(c, in, x, y); break;
                case 23: Pass<23, Shape<23>::logm, Shape<23>::c, inv>::run(c, in, x, y); break;
                case 24: Pass<24, Shape<24>::logm, Shape<24>::c, inv>::run(c, in, x, y); break;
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

            // phase 1 gathers its strips from in instead of x (D45)
            bool fwd0From(const complex_t* in, complex_vector x, complex_vector y) const noexcept override
            {
                transform<false>(0, in, x, y);
                return true;
            }
        };

        std::unique_ptr<FFT_IF> instance() { return std::unique_ptr<FFT_IF>(new FFT0()); }

        // whether a plan of 2^log_n made now writes its strided rows with non-temporal stores (test hook, D58, D59)
        bool streamsStores(int log_n) noexcept
        {
            int nt = 1;
#ifdef _OPENMP
            nt = omp_get_max_threads();
#endif
            return streams(nt, log_n);
        }

        // the strip width C a plan of 2^log_n made now gets (test hook, D56)
        int stripWidth(int log_n) noexcept
        {
            int nt = 1;
#ifdef _OPENMP
            nt = omp_get_max_threads();
#endif
            int logm = 0, c = 0;
            FFT0::shape(log_n, nt == 1 && log_n >= SERIAL_WIDE_MIN_LOG && log_n <= SERIAL_WIDE_MAX_LOG, logm, c);
            return c;
        }
    }
}
