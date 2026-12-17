// Copyright DEWETRON GmbH 2026
/******************************************************************************
*  OTFFT TwoPhase of the NEON backend (DEWETRON fork; decision D92)
*
*  The same two parallel phases as otfft_twophase.h (D35), with passes of its own. N = R * M,
*  x[R*m + r] with m < M and r < R, and F_r the FFT of size M of the values x[R*m + r]:
*      X[k + q*M] = sum over r of  W_R^(r*q) * ( W_N^(r*k) * F_r[k] )
*
*  Phase 1: a work item is a strip of C values r. The first pass reads the rows x[R*m + r0 .. + C] where they
*           are, the middle passes work in two tiles of M*C values, and the last pass multiplies by W_N^(r*k)
*           and writes y[(k/C)*C*R + r*C + k%C].
*  Phase 2: a work item is a strip of C values k, the C*R values of y from k0*R on: they are contiguous and
*           already in the order of C interleaved FFTs of size R. The last pass writes the rows
*           X[q*M + k0 .. + C] where they belong.
*  So there is no pass that only copies. C = 8 values are 128 bytes, a cache line of an Apple CPU.
*
*  The passes are Stockham passes of radix 8 and 4 (2 for the last one) that work on one value per loop step: a
*  radix-8 butterfly with its factors fits the 32 registers. The threads take the strips from a counter, so that
*  a slow core (efficiency core) does not hold up the others.
******************************************************************************/

#ifndef otfft_twophase_neon_h
#define otfft_twophase_neon_h

#include "otfft_tuning.h"

#include <atomic>
#include <cstddef>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace OTFFT_NAMESPACE {

namespace OTFFT_TwoPhase { /////////////////////////////////////////////////////

    using namespace OTFFT;
    using namespace OTFFT_MISC;

    constexpr int MIN_LOG = OTFFT::Tuning::twoPhaseMinLog(OTFFT::Tuning::BACKEND_NEON);
    constexpr int MAX_LOG = OTFFT::Tuning::TWOPHASE_MAX_LOG;

    constexpr int C = 8;   // strip width

    // log2 of the child size M, measured on an Apple M4 with 2 to 10 threads (docs/benchmarks.md, "NEON: a two-phase
    // FFT of its own for several threads (D92)")
    inline int childLog(const int log_n) noexcept
    {
        return log_n <= 19 ? 8 : log_n == 20 ? 10 : log_n <= 23 ? 11 : 12;
    }

    // The most threads a transform of 2^log_n uses. Up to 2^16 it is over in less than 0.1 ms, and more than 4
    // threads made it slower on an Apple M4 (4 performance and 6 efficiency cores).
    inline int maxThreads(const int log_n) noexcept { return log_n <= 16 ? 4 : 1 << 30; }

    // a + j*b and a - j*b
    static inline xmm addjpz(const xmm a, const xmm b) noexcept force_inline;
    static inline xmm addjpz(const xmm a, const xmm b) noexcept
    {
#ifdef __ARM_FEATURE_COMPLEX
        return vcaddq_rot90_f64(a, b);
#else
        return addpz(a, jxpz(b));
#endif
    }
    static inline xmm subjpz(const xmm a, const xmm b) noexcept force_inline;
    static inline xmm subjpz(const xmm a, const xmm b) noexcept
    {
#ifdef __ARM_FEATURE_COMPLEX
        return vcaddq_rot270_f64(a, b);
#else
        return subpz(a, jxpz(b));
#endif
    }

    // what depends on the direction: J is j * sign of the exponent; the factor tables are the forward ones
    template <bool inv> struct Dir;
    template <> struct Dir<false>
    {
        static inline xmm addJ(const xmm a, const xmm b) noexcept { return subjpz(a, b); }
        static inline xmm subJ(const xmm a, const xmm b) noexcept { return addjpz(a, b); }
        static inline xmm mulw(const xmm w, const xmm v) noexcept { return mulpz(w, v); }
    };
    template <> struct Dir<true>
    {
        static inline xmm addJ(const xmm a, const xmm b) noexcept { return addjpz(a, b); }
        static inline xmm subJ(const xmm a, const xmm b) noexcept { return subjpz(a, b); }
        static inline xmm mulw(const xmm w, const xmm v) noexcept
        {
#ifdef __ARM_FEATURE_COMPLEX
            return vcmlaq_rot270_f64(vcmlaq_f64(vdupq_n_f64(0.0), w, v), w, v);   // conj(w) * v
#else
            return mulpz(cnjpz(w), v);
#endif
        }
    };

    // DFT of r values in place, unscaled, output in natural order
    template <int r, bool inv> struct Butterfly;

    template <bool inv> struct Butterfly<2, inv>
    {
        static inline void run(xmm* a) noexcept
        {
            const xmm t = a[1];
            a[1] = subpz(a[0], t);
            a[0] = addpz(a[0], t);
        }
    };

    template <bool inv> struct Butterfly<4, inv>
    {
        static inline void run(xmm* a) noexcept
        {
            typedef Dir<inv> D;
            const xmm s02 = addpz(a[0], a[2]), d02 = subpz(a[0], a[2]);
            const xmm s13 = addpz(a[1], a[3]), d13 = subpz(a[1], a[3]);
            a[0] = addpz(s02, s13);
            a[1] = D::addJ(d02, d13);
            a[2] = subpz(s02, s13);
            a[3] = D::subJ(d02, d13);
        }
    };

    template <bool inv> struct Butterfly<8, inv>
    {
        static inline void run(xmm* a) noexcept
        {
            typedef Dir<inv> D;
            const xmm s04 = addpz(a[0], a[4]), d04 = subpz(a[0], a[4]);
            const xmm s26 = addpz(a[2], a[6]), d26 = subpz(a[2], a[6]);
            const xmm s15 = addpz(a[1], a[5]), d15 = subpz(a[1], a[5]);
            const xmm s37 = addpz(a[3], a[7]), d37 = subpz(a[3], a[7]);

            const xmm e0 = addpz(s04, s26), e1 = subpz(s04, s26);
            const xmm o0 = addpz(s15, s37), o1 = subpz(s15, s37);
            a[0] = addpz(e0, o0);
            a[2] = D::addJ(e1, o1);
            a[4] = subpz(e0, o0);
            a[6] = D::subJ(e1, o1);

            // W_8 * v = (v + J*v) / sqrt(2) and W_8^3 * v = -(v - J*v) / sqrt(2)
            const xmm u0 = D::addJ(d04, d26), u1 = D::subJ(d04, d26);
            const xmm v0 = D::addJ(d15, d37), v1 = D::subJ(d15, d37);
            const xmm t1 = D::addJ(v0, v0), t3 = D::subJ(v1, v1);
            a[1] = vfmaq_n_f64(u0, t1, M_SQRT1_2);
            a[3] = vfmsq_n_f64(u1, t3, M_SQRT1_2);
            a[5] = vfmsq_n_f64(u0, t1, M_SQRT1_2);
            a[7] = vfmaq_n_f64(u1, t3, M_SQRT1_2);
        }
    };

    // A pass that is not the last one: n points in s interleaved FFTs. Value q of input row j is in[q + is*j], the
    // output is contiguous. tw: W_n^(i*p) for p = 0 .. n/r-1 and i = 1 .. r-1.
    template <int r, bool inv> inline void corePass(const int n, const int s,
            const complex_t* const in, const std::size_t is, complex_t* const out, const complex_t* tw) noexcept
    {
        const int m = n/r;
        for (int p = 0; p < m; p++, tw += r-1) {
            xmm w[r];
            for (int i = 1; i < r; i++) w[i] = getpz(tw[i-1]);
            const complex_t* const ip = in + is*std::size_t(p);
            complex_t* const op = out + std::size_t(s)*std::size_t(r*p);
            const std::size_t step = is*std::size_t(m);
            for (int q = 0; q < s; q++) {
                xmm a[r];
                for (int i = 0; i < r; i++) a[i] = getpz(ip[std::size_t(q) + step*std::size_t(i)]);
                Butterfly<r, inv>::run(a);
                setpz(op[q], a[0]);
                for (int i = 1; i < r; i++)
                    setpz(op[std::size_t(q) + std::size_t(s)*std::size_t(i)], Dir<inv>::mulw(w[i], a[i]));
            }
        }
    }

    // the passes of C interleaved FFTs of size n = 2^log
    struct Child
    {
        static constexpr int MAX_PASSES = 5;
        int n = 1;
        int npass = 0;
        int radix[MAX_PASSES];
        std::size_t offset[MAX_PASSES];    // of the factors of each pass in tw
        simd_array<complex_t> tw;
    };

    // all passes but the last; a and b are the tiles; returns the one with the result
    template <bool inv> inline const complex_t* corePasses(const Child& f, const complex_t* tw, const complex_t* in,
            std::size_t is, complex_t* a, complex_t* b) noexcept
    {
        int n = f.n, s = C;
        for (int i = 0; i + 1 < f.npass; i++) {
            const int r = f.radix[i];
            if (r == 8) corePass<8, inv>(n, s, in, is, a, tw + f.offset[i]);
            else        corePass<4, inv>(n, s, in, is, a, tw + f.offset[i]);
            in = a;
            complex_t* const t = a; a = b; b = t;
            n /= r; s *= r; is = std::size_t(s);
        }
        return in;
    }

    // The last pass of phase 1. col: W_N^(c*k) for k < M, c < C; base: W_N^(r0*k) for k < M.
    template <int r, bool inv> inline void lastPass1(const int M, const int R, const complex_t* const in,
            complex_t* const out, const complex_t* const col, const complex_t* const base, const double scale) noexcept
    {
        const int J = M/r;
        for (int j = 0; j < J; j++) {
            xmm b[r];
            complex_t* o[r];
            const complex_t* t[r];
            for (int i = 0; i < r; i++) {
                const int k = j + J*i;
                b[i] = vmulq_n_f64(getpz(base[k]), scale);
                o[i] = out + std::size_t(k/C)*std::size_t(C*R) + k%C;
                t[i] = col + std::size_t(k)*C;
            }
            for (int c = 0; c < C; c++) {
                xmm a[r];
                for (int i = 0; i < r; i++) a[i] = getpz(in[C*j + c + C*J*i]);
                Butterfly<r, inv>::run(a);
                for (int i = 0; i < r; i++)
                    setpz(o[i][C*c], Dir<inv>::mulw(mulpz(b[i], getpz(t[i][c])), a[i]));
            }
        }
    }

    // the last pass of phase 2: row q goes to out + M*q
    template <int r, bool inv> inline void lastPass2(const int R, const int M, const complex_t* const in,
            complex_t* const out) noexcept
    {
        const int J = R/r;
        for (int j = 0; j < J; j++) {
            for (int c = 0; c < C; c++) {
                xmm a[r];
                for (int i = 0; i < r; i++) a[i] = getpz(in[C*j + c + C*J*i]);
                Butterfly<r, inv>::run(a);
                for (int i = 0; i < r; i++)
                    setpz(out[std::size_t(M)*std::size_t(j + J*i) + std::size_t(c)], a[i]);
            }
        }
    }

    // everything the passes read; owned by FFT0 in otfft_algo_twophase_neon.cpp
    struct Context
    {
        const Child* f1;
        const Child* f2;
        const complex_t* tw1;
        const complex_t* tw2;
        const complex_t* col;
        const complex_t* base;     // M values per strip of phase 1
        complex_t* tiles;          // two tiles of tile_size values per thread
        std::size_t tile_size;
        int nthreads;
        double scale;
    };

    template <bool inv> inline void strip1(const Context& cx, const int i, const complex_t* in, complex_t* y,
            complex_t* a, complex_t* b) noexcept
    {
        const int M = cx.f1->n, R = cx.f2->n;
        const complex_t* const z = corePasses<inv>(*cx.f1, cx.tw1, in + C*i, std::size_t(R), a, b);
        complex_t* const out = y + std::size_t(C*C)*std::size_t(i);
        const complex_t* const base = cx.base + std::size_t(M)*std::size_t(i);
        switch (cx.f1->radix[cx.f1->npass - 1]) {
        case 8:  lastPass1<8, inv>(M, R, z, out, cx.col, base, cx.scale); break;
        case 4:  lastPass1<4, inv>(M, R, z, out, cx.col, base, cx.scale); break;
        default: lastPass1<2, inv>(M, R, z, out, cx.col, base, cx.scale); break;
        }
    }

    template <bool inv> inline void strip2(const Context& cx, const int i, const complex_t* y, complex_t* x,
            complex_t* a, complex_t* b) noexcept
    {
        const int M = cx.f1->n, R = cx.f2->n;
        const complex_t* const z = corePasses<inv>(*cx.f2, cx.tw2, y + std::size_t(C*R)*std::size_t(i), C, a, b);
        complex_t* const out = x + C*i;
        switch (cx.f2->radix[cx.f2->npass - 1]) {
        case 8:  lastPass2<8, inv>(R, M, z, out); break;
        case 4:  lastPass2<4, inv>(R, M, z, out); break;
        default: lastPass2<2, inv>(R, M, z, out); break;
        }
    }

    // in: the input, read in phase 1 only; it may be x
    template <bool inv> void runPhases(const Context& cx, const complex_t* in, complex_t* x, complex_t* y) noexcept
    {
        const int strips1 = cx.f2->n/C, strips2 = cx.f1->n/C;
        std::atomic<int> next1(0);
        std::atomic<int> next2(0);
#ifdef _OPENMP
#pragma omp parallel num_threads(cx.nthreads)
#endif
        {
#ifdef _OPENMP
            const int t = omp_get_thread_num();
#else
            const int t = 0;
#endif
            complex_t* const a = cx.tiles + 2*std::size_t(t)*cx.tile_size;
            complex_t* const b = a + cx.tile_size;
            for (int i; (i = next1.fetch_add(1, std::memory_order_relaxed)) < strips1; )
                strip1<inv>(cx, i, in, y, a, b);
#ifdef _OPENMP
#pragma omp barrier
#endif
            // y is complete
            for (int i; (i = next2.fetch_add(1, std::memory_order_relaxed)) < strips2; )
                strip2<inv>(cx, i, y, x, a, b);
        }
    }

} /////////////////////////////////////////////////////////////////////////////

}

#endif // otfft_twophase_neon_h
