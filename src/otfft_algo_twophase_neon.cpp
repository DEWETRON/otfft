// Copyright DEWETRON GmbH 2026
// TwoPhase of the NEON backend: see otfft_twophase_neon.h and decision D92. Built instead of otfft_algo_twophase.cpp.

#include "otfft_types.h"
#include "otfft_misc.h"
#include "otfft.h"
#include "otfft_platform.h"
#include "otfft_neon.h"

#include "otfft_twophase_neon.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace OTFFT_NAMESPACE
{
    namespace OTFFT_TwoPhase
    {
        namespace
        {
            // exp(-2*pi*j * e/n) for 0 <= e < n, n a multiple of 4; the angle is reduced to -pi/4 .. pi/4 exactly
            complex_t unit(const long long e, const int n)
            {
                const long long quarter = n/4;
                const long long q = (e + quarter/2)/quarter;
                const double a = 2*M_PI*double(e - q*quarter)/n;
                const double c = std::cos(a), s = std::sin(a);
                switch (q & 3) {
                case 0:  return complex_t( c, -s);
                case 1:  return complex_t(-s, -c);
                case 2:  return complex_t(-c,  s);
                default: return complex_t( s,  c);
                }
            }

            // radix 8 while possible, with the last passes 8, 4 4, 4 or 2
            void plan(Child& f, const int log_n)
            {
                f.n = 1 << log_n;
                f.npass = 0;
                int rest = log_n;
                while (rest > 0) {
                    const int bits = (rest == 4 || rest == 2) ? 2 : rest >= 3 ? 3 : 1;
                    f.radix[f.npass++] = 1 << bits;
                    rest -= bits;
                }
                std::size_t size = 0;
                int n = f.n;
                for (int i = 0; i + 1 < f.npass; i++) {
                    f.offset[i] = size;
                    size += std::size_t(n/f.radix[i])*std::size_t(f.radix[i] - 1);
                    n /= f.radix[i];
                }
                f.tw.setup(int(size));
                n = f.n;
                for (int i = 0; i + 1 < f.npass; i++) {
                    const int r = f.radix[i], m = n/r;
                    complex_t* w = &f.tw + f.offset[i];
                    for (int p = 0; p < m; p++)
                        for (int k = 1; k < r; k++) *w++ = unit((long long)p*k, n);
                    n = m;
                }
            }

            int ompMaxThreads() noexcept
            {
#ifdef _OPENMP
                return omp_get_max_threads();
#else
                return 1;
#endif
            }
        }

        struct FFT0 : FFT_IF
        {
            int N, log_N;
            int ntiles;
            Child f1, f2;
            simd_array<complex_t> col, base, tile_array;
            Context cx;

            FFT0() noexcept : N(0), log_N(0), ntiles(0), cx() {}

            void setup(int n) override
            {
                int l = 0;
                for (; n > 1; n >>= 1) l++;
                setup2(l);
            }

            void setup2(const int n) override
            {
                if (n < MIN_LOG || n > MAX_LOG)
                    throw std::domain_error("OTFFT TwoPhase (NEON) supports the lengths 2^15 to 2^24 only");
                log_N = n; N = 1 << n;
                const int logm = childLog(n);
                plan(f1, logm);
                plan(f2, n - logm);
                const int M = f1.n, R = f2.n;

                col.setup(M*C);
                for (int k = 0; k < M; k++)
                    for (int c = 0; c < C; c++) col[k*C + c] = unit((long long)c*k, N);
                base.setup(N/C);
                for (int i = 0; i < R/C; i++)
                    for (int k = 0; k < M; k++) base[i*M + k] = unit((long long)i*C*k, N);

                // 17 KB between two tiles, so that they do not start in the same set of the L1 cache
                ntiles = std::min(ompMaxThreads(), maxThreads(n));
                cx.tile_size = std::size_t(std::max(M, R))*C + 1088;
                tile_array.setup(int(2*std::size_t(ntiles)*cx.tile_size) + C);
                cx.tiles = &tile_array;
                while (reinterpret_cast<std::uintptr_t>(cx.tiles) % (C*sizeof(complex_t)) >= sizeof(complex_t)) ++cx.tiles;

                cx.tw1 = &f1.tw;
                cx.tw2 = &f2.tw;
                cx.col = &col;
                cx.base = &base;
            }

            template <bool inverse> void transform(const double scale, const complex_t* in, complex_vector x, complex_vector y) const noexcept
            {
                Context c = cx;
                c.f1 = &f1;
                c.f2 = &f2;
                c.scale = scale;
                // never more threads than tiles (set at plan time) or than the user allows now
                c.nthreads = std::min(ntiles, ompMaxThreads());
                runPhases<inverse>(c, in, x, y);
            }

            double byN() const noexcept { return 1.0/N; }
            double bySqrtN() const noexcept { return 1.0/std::sqrt(double(N)); }

            void fwd(complex_vector x, complex_vector y) const noexcept override { transform<false>(byN(), x, x, y); }
            void fwd0(complex_vector x, complex_vector y) const noexcept override { transform<false>(1.0, x, x, y); }
            void fwdu(complex_vector x, complex_vector y) const noexcept override { transform<false>(bySqrtN(), x, x, y); }
            void fwdn(complex_vector x, complex_vector y) const noexcept override { transform<false>(byN(), x, x, y); }

            void inv(complex_vector x, complex_vector y) const noexcept override { transform<true>(1.0, x, x, y); }
            void inv0(complex_vector x, complex_vector y) const noexcept override { transform<true>(1.0, x, x, y); }
            void invu(complex_vector x, complex_vector y) const noexcept override { transform<true>(bySqrtN(), x, x, y); }
            void invn(complex_vector x, complex_vector y) const noexcept override { transform<true>(byN(), x, x, y); }

            // phase 1 reads in instead of x (D45)
            bool fwd0From(const complex_t* in, complex_vector x, complex_vector y) const noexcept override
            {
                transform<false>(1.0, in, x, y);
                return true;
            }
        };

        std::unique_ptr<FFT_IF> instance() { return std::unique_ptr<FFT_IF>(new FFT0()); }

        // the strip width of a plan of 2^log_n (test hook, as in otfft_algo_twophase.cpp)
        int stripWidth(int log_n) noexcept { (void)log_n; return C; }

        // the number of threads a plan of 2^log_n made now may use (test hook)
        int threadLimit(int log_n) noexcept { return std::min(ompMaxThreads(), maxThreads(log_n)); }
    }
}
