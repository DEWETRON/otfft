// Copyright DEWETRON GmbH 2026
// TwoPhase (powers of two, decision D92) and TwoPhaseMixed (other lengths, decision D93) of the NEON backend: see
// otfft_twophase_neon.h. Built instead of otfft_algo_twophase.cpp and otfft_algo_twophasemixed.cpp.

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
            // exp(-2*pi*j * e/n) for 0 <= e < n; the angle is reduced to -pi/4 .. pi/4 exactly
            complex_t unit(const long long e, const int n)
            {
                const long long q = (8*e + n)/(2LL*n);   // 4*e/n, rounded
                const double a = 2*M_PI*double(4*e - q*n)/(4.0*n);
                const double c = std::cos(a), s = std::sin(a);
                switch (q & 3) {
                case 0:  return complex_t( c, -s);
                case 1:  return complex_t(-s, -c);
                case 2:  return complex_t(-c,  s);
                default: return complex_t( s,  c);
                }
            }

            // radix 8 while possible, then 4 4, 4 or 2 for the rest of the factor 2, then the odd factors
            void plan(Child& f, const int size)
            {
                f.n = size;
                f.npass = 0;
                int rest = size;
                int twos = 0;
                while (rest % 2 == 0) { rest /= 2; twos++; }
                while (twos > 0) {
                    const int bits = (twos == 4 || twos == 2) ? 2 : twos >= 3 ? 3 : 1;
                    f.radix[f.npass++] = 1 << bits;
                    twos -= bits;
                }
                for (int p = 3; rest > 1; p += 2)
                    while (rest % p == 0) { f.radix[f.npass++] = p; rest /= p; }

                f.cs.clear();
                std::size_t count = 0;
                int n = size;
                for (int i = 0; i < f.npass; i++) {
                    const int r = f.radix[i];
                    f.offset[i] = count;
                    f.cs_offset[i] = f.cs.size();
                    if (i + 1 < f.npass) count += std::size_t(n/r)*std::size_t(r - 1);
                    n /= r;
                    if (r > 8) for (int k = 0; k < r; k++) {
                        const complex_t w = unit(k, r);
                        f.cs.push_back(w.Re);
                        f.cs.push_back(-w.Im);
                    }
                }
                f.tw.setup(int(count) + 1);
                n = size;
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

        // the transforms of N = R*M; the classes below choose M
        struct StripFFT : FFT_IF
        {
            int N, ntiles;
            Child f1, f2;
            simd_array<complex_t> col, base, tile_array;
            Context cx;

            StripFFT() noexcept : N(0), ntiles(0), cx() {}

            void setupSplit(const int n, const int M)
            {
                N = n;
                const int R = n/M;
                plan(f1, M);
                plan(f2, R);

                col.setup(M*C);
                for (int k = 0; k < M; k++)
                    for (int c = 0; c < C; c++) col[k*C + c] = unit((long long)c*k % N, N);
                const int strips = (R + C-1)/C;
                base.setup(strips*M);
                for (int i = 0; i < strips; i++)
                    for (int k = 0; k < M; k++) base[i*M + k] = unit((long long)i*C*k, N);

                // 17 KB between two tiles, so that they do not start in the same set of the L1 cache
                ntiles = std::min(ompMaxThreads(), maxThreads(n));
                cx.tile_size = std::size_t(std::max(M, R))*C + 1088;
                int radix = 0;
                for (int i = 0; i < f1.npass; i++) radix = std::max(radix, f1.radix[i]);
                for (int i = 0; i < f2.npass; i++) radix = std::max(radix, f2.radix[i]);
                cx.per_thread = 2*cx.tile_size + std::size_t(2*radix + C)/C*C + C;
                tile_array.setup(int(std::size_t(ntiles)*cx.per_thread) + C);
                cx.tiles = &tile_array;
                while (reinterpret_cast<std::uintptr_t>(cx.tiles) % (C*sizeof(complex_t)) >= sizeof(complex_t)) ++cx.tiles;
                cx.col = &col;
                cx.base = &base;
                cx.f1 = &f1;
                cx.f2 = &f2;
            }

            template <bool inverse> void transform(const double scale, const complex_t* in, complex_vector x, complex_vector y) const noexcept
            {
                Context c = cx;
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

        struct FFT0 : StripFFT
        {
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
                setupSplit(1 << n, 1 << childLog(n));
            }
        };

        std::unique_ptr<FFT_IF> instance() { return std::unique_ptr<FFT_IF>(new FFT0()); }

        // the strip width of a plan of 2^log_n (test hook, as in otfft_algo_twophase.cpp)
        int stripWidth(int log_n) noexcept { (void)log_n; return C; }

        // the number of threads a plan of 2^log_n made now may use (test hook)
        int threadLimit(int log_n) noexcept { return std::min(ompMaxThreads(), maxThreads(1 << log_n)); }
    }

    namespace OTFFT_TwoPhaseMixed
    {
        using OTFFT_TwoPhase::C;

        // the number of threads a plan of n values made now may use (test hook)
        int threadLimit(const int n) noexcept { return std::min(OTFFT_TwoPhase::ompMaxThreads(), OTFFT_TwoPhase::maxThreads(n)); }

        // The factor M of n = R*M: the divisor nearest to 0.7*sqrt(n), where multiples of the strip width 8 for M and R
        // count as nearer (a sweep over 37 lengths, docs/benchmarks.md, "NEON: lengths that are not a power of two
        // (D93)"). 0 if there is no pair with M and R from 8 up and less than a factor of 16 apart (n is short or has
        // a large prime factor).
        int chooseM(const int n) noexcept
        {
            if (n < 64) return 0;
            const double target = 0.7*std::sqrt(static_cast<double>(n));
            int best = 0;
            double best_cost = 0;
            const int most = static_cast<int>(4*std::sqrt(static_cast<double>(n)));
            for (int m = 8; m <= most; m++) {
                if (n % m != 0) continue;
                const int r = n/m;
                if (r < 8 || r > 16*static_cast<long long>(m) || m > 16*static_cast<long long>(r)) continue;
                const double cost = std::fabs(std::log(m/target)) + (m % C != 0 ? 0.4 : 0) + (r % C != 0 ? 0.4 : 0);
                if (best == 0 || cost < best_cost) { best = m; best_cost = cost; }
            }
            return best;
        }

        struct FFT0 : OTFFT_TwoPhase::StripFFT
        {
            void setup(const int n) override
            {
                const int m = chooseM(n);
                if (m == 0) throw std::domain_error("OTFFT TwoPhaseMixed: the length has no useful factor pair");
                setupSplit(n, m);
            }
            void setup2(const int n) override { setup(1 << n); }
        };

        std::unique_ptr<FFT_IF> instance() { return std::unique_ptr<FFT_IF>(new FFT0()); }
    }
}
