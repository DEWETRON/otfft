// Copyright DEWETRON GmbH 2026
/******************************************************************************
*  OTFFT TwoPhase and TwoPhaseMixed of the NEON backend (DEWETRON fork; decisions D92 and D93)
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
*  The passes are Stockham passes of radix 8, 4 and 2, and for TwoPhaseMixed also 3, 5, 7 and any other prime factor. They
*  work on one value per loop step: a radix-8 butterfly with its factors fits the 32 registers. If R or M is not a
*  multiple of C the last strip is narrower. The threads take the strips from a counter, so that
*  a slow core (efficiency core) does not hold up the others.
******************************************************************************/

#ifndef otfft_twophase_neon_h
#define otfft_twophase_neon_h

#include "otfft_tuning.h"

#include <atomic>
#include <cstddef>
#include <vector>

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

    // The most threads a transform of n values uses: one below 2^15, as CFFT-11 promises to callers (awake threads would
    // help there, the cost of waking them was not measured: D92, D93). Up to 2^16 it is over in less than 0.1 ms, and more than 4 threads made it slower on an
    // Apple M4 (4 performance and 6 efficiency cores).
    inline int maxThreads(const int n) noexcept { return n < (1 << 15) ? 1 : n <= (1 << 16) ? 4 : 1 << 30; }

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

    // DFT of r values in place, unscaled, output in natural order.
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

    template <bool inv> struct Butterfly<3, inv>
    {
        static inline void run(xmm* a) noexcept
        {
            typedef Dir<inv> D;
            const xmm s = addpz(a[1], a[2]);
            const xmm d = vmulq_n_f64(subpz(a[1], a[2]), 0.86602540378443864676);
            const xmm u = vfmsq_n_f64(a[0], s, 0.5);
            a[0] = addpz(a[0], s);
            a[1] = D::addJ(u, d);
            a[2] = D::subJ(u, d);
        }
    };

    template <bool inv> struct Butterfly<5, inv>
    {
        static inline void run(xmm* a) noexcept
        {
            typedef Dir<inv> D;
            const double c1 = 0.30901699437494742410, c2 = -0.80901699437494742410;
            const double s1 = 0.95105651629515357212, s2 = 0.58778525229247312917;
            const xmm p1 = addpz(a[1], a[4]), m1 = subpz(a[1], a[4]);
            const xmm p2 = addpz(a[2], a[3]), m2 = subpz(a[2], a[3]);
            const xmm u1 = vfmaq_n_f64(vfmaq_n_f64(a[0], p1, c1), p2, c2);
            const xmm u2 = vfmaq_n_f64(vfmaq_n_f64(a[0], p1, c2), p2, c1);
            const xmm v1 = vfmaq_n_f64(vmulq_n_f64(m1, s1), m2, s2);
            const xmm v2 = vfmsq_n_f64(vmulq_n_f64(m1, s2), m2, s1);
            a[0] = addpz(a[0], addpz(p1, p2));
            a[1] = D::addJ(u1, v1);
            a[2] = D::addJ(u2, v2);
            a[3] = D::subJ(u2, v2);
            a[4] = D::subJ(u1, v1);
        }
    };

    template <bool inv> struct Butterfly<7, inv>
    {
        static inline void run(xmm* a) noexcept
        {
            typedef Dir<inv> D;
            const double c1 = 0.62348980185873353053, c2 = -0.22252093395631440429, c3 = -0.90096886790241912624;
            const double s1 = 0.78183148246802980871, s2 = 0.97492791218182360702, s3 = 0.43388373911755812048;
            const xmm p1 = addpz(a[1], a[6]), m1 = subpz(a[1], a[6]);
            const xmm p2 = addpz(a[2], a[5]), m2 = subpz(a[2], a[5]);
            const xmm p3 = addpz(a[3], a[4]), m3 = subpz(a[3], a[4]);
            const xmm u1 = vfmaq_n_f64(vfmaq_n_f64(vfmaq_n_f64(a[0], p1, c1), p2, c2), p3, c3);
            const xmm u2 = vfmaq_n_f64(vfmaq_n_f64(vfmaq_n_f64(a[0], p1, c2), p2, c3), p3, c1);
            const xmm u3 = vfmaq_n_f64(vfmaq_n_f64(vfmaq_n_f64(a[0], p1, c3), p2, c1), p3, c2);
            const xmm v1 = vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(m1, s1), m2, s2), m3, s3);
            const xmm v2 = vfmsq_n_f64(vfmsq_n_f64(vmulq_n_f64(m1, s2), m2, s3), m3, s1);
            const xmm v3 = vfmaq_n_f64(vfmsq_n_f64(vmulq_n_f64(m1, s3), m2, s1), m3, s2);
            a[0] = addpz(addpz(a[0], p1), addpz(p2, p3));
            a[1] = D::addJ(u1, v1);
            a[2] = D::addJ(u2, v2);
            a[3] = D::addJ(u3, v3);
            a[4] = D::subJ(u3, v3);
            a[5] = D::subJ(u2, v2);
            a[6] = D::subJ(u1, v1);
        }
    };

    // the same for any odd radix r, O(r^2): cs holds cos and sin of 2*pi*i/r, t has room for r + 1 values
    template <bool inv> inline void butterflyAny(const int r, const double* const cs, xmm* const a, xmm* const t) noexcept
    {
        typedef Dir<inv> D;
        const int h = r/2;
        xmm* const p = t;
        xmm* const m = t + h + 1;
        const xmm a0 = a[0];
        xmm sum = a0;
        for (int i = 1; i <= h; i++) {
            p[i-1] = addpz(a[i], a[r-i]);
            m[i-1] = subpz(a[i], a[r-i]);
            sum = addpz(sum, p[i-1]);
        }
        a[0] = sum;
        for (int k = 1; k <= h; k++) {
            xmm u = a0, v = vdupq_n_f64(0.0);
            int e = 0;
            for (int i = 0; i < h; i++) {
                e += k;
                if (e >= r) e -= r;
                u = vfmaq_n_f64(u, p[i], cs[2*e]);
                v = vfmaq_n_f64(v, m[i], cs[2*e+1]);
            }
            a[k] = D::addJ(u, v);
            a[r-k] = D::subJ(u, v);
        }
    }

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

    template <bool inv> inline void corePassAny(const int r, const double* const cs, const int n, const int s,
            const complex_t* const in, const std::size_t is, complex_t* const out, const complex_t* tw, xmm* const scratch) noexcept
    {
        const int m = n/r;
        xmm* const a = scratch;
        for (int p = 0; p < m; p++, tw += r-1) {
            for (int q = 0; q < s; q++) {
                for (int i = 0; i < r; i++) a[i] = getpz(in[std::size_t(q) + is*(std::size_t(p) + std::size_t(m)*std::size_t(i))]);
                butterflyAny<inv>(r, cs, a, scratch + r);
                complex_t* const o = out + std::size_t(s)*std::size_t(r*p) + q;
                setpz(o[0], a[0]);
                for (int i = 1; i < r; i++) setpz(o[std::size_t(s)*std::size_t(i)], Dir<inv>::mulw(getpz(tw[i-1]), a[i]));
            }
        }
    }

    // the passes of interleaved FFTs of size n
    struct Child
    {
        static constexpr int MAX_PASSES = 24;
        int n = 1;
        int npass = 0;
        int radix[MAX_PASSES];
        std::size_t offset[MAX_PASSES];    // of the factors of each pass in tw
        std::size_t cs_offset[MAX_PASSES]; // of the table of an odd radix above 7 in cs
        simd_array<complex_t> tw;
        std::vector<double> cs;
    };

    // all passes but the last of c interleaved FFTs; a and b are the tiles; returns the one with the result
    template <bool inv> inline const complex_t* corePasses(const Child& f, const int c, const complex_t* in,
            std::size_t is, complex_t* a, complex_t* b, xmm* scratch) noexcept
    {
        int n = f.n, s = c;
        const complex_t* const table = &f.tw;
        for (int i = 0; i + 1 < f.npass; i++) {
            const int r = f.radix[i];
            const complex_t* const tw = table + f.offset[i];
            switch (r) {
            case 8:  corePass<8, inv>(n, s, in, is, a, tw); break;
            case 4:  corePass<4, inv>(n, s, in, is, a, tw); break;
            case 2:  corePass<2, inv>(n, s, in, is, a, tw); break;
            case 3:  corePass<3, inv>(n, s, in, is, a, tw); break;
            case 5:  corePass<5, inv>(n, s, in, is, a, tw); break;
            case 7:  corePass<7, inv>(n, s, in, is, a, tw); break;
            default: corePassAny<inv>(r, f.cs.data() + f.cs_offset[i], n, s, in, is, a, tw, scratch); break;
            }
            in = a;
            complex_t* const t = a; a = b; b = t;
            n /= r; s *= r; is = std::size_t(s);
        }
        return in;
    }

    // everything the passes read; owned by StripFFT
    struct Context
    {
        const Child* f1;           // size M
        const Child* f2;           // size R
        const complex_t* col;      // W_N^(c*k) for k < M, c < C
        const complex_t* base;     // W_N^(r0*k) for k < M, for each strip r0 of phase 1
        complex_t* tiles;          // per thread two tiles of tile_size values and the scratch area of the general passes
        std::size_t tile_size;
        std::size_t per_thread;
        int nthreads;
        double scale;
    };

    // The last pass of phase 1, for the strip of c values r from r0 on. The values k of a strip of phase 2 (w of
    // them from k0 on) are neighbours: y[k0*R + r*w + k - k0]. CC: the width, 0 for the one in cc. is: the distance of
    // two rows of in. EVEN: w is C everywhere and is = CC = C; as constants they save 1 to 4% of a transform.
    template <int r, int CC, bool EVEN, bool inv> inline void lastPass1(const Context& cx, const int cc, const int r0,
            const complex_t* const in, const std::size_t row, complex_t* const y) noexcept
    {
        const std::size_t is = EVEN ? std::size_t(C) : row;
        const int M = cx.f1->n, R = cx.f2->n;
        const int c = CC ? CC : cc;
        const complex_t* const base = cx.base + std::size_t(M)*std::size_t(r0/C);
        const int J = M/r;
        for (int j = 0; j < J; j++) {
            xmm b[r];
            complex_t* o[r];
            std::size_t w[r];
            const complex_t* t[r];
            for (int i = 0; i < r; i++) {
                const int k = j + J*i, k0 = k - k%C;
                w[i] = std::size_t(EVEN || M - k0 >= C ? C : M - k0);
                b[i] = vmulq_n_f64(getpz(base[k]), cx.scale);
                o[i] = y + std::size_t(k0)*std::size_t(R) + std::size_t(r0)*w[i] + (k - k0);
                t[i] = cx.col + std::size_t(k)*C;
            }
            for (int q = 0; q < c; q++) {
                xmm a[r];
                for (int i = 0; i < r; i++) a[i] = getpz(in[is*std::size_t(j + J*i) + std::size_t(q)]);
                Butterfly<r, inv>::run(a);
                for (int i = 0; i < r; i++)
                    setpz(o[i][(EVEN ? std::size_t(C) : w[i])*std::size_t(q)], Dir<inv>::mulw(mulpz(b[i], getpz(t[i][q])), a[i]));
            }
        }
    }

    // the last pass of phase 2, for c values k: row q goes to out + M*q
    template <int r, int CC, bool inv> inline void lastPass2(const Context& cx, const int cc,
            const complex_t* const in, complex_t* const out) noexcept
    {
        const int M = cx.f1->n, R = cx.f2->n;
        const int c = CC ? CC : cc;
        const int J = R/r;
        for (int j = 0; j < J; j++) {
            for (int q = 0; q < c; q++) {
                xmm a[r];
                for (int i = 0; i < r; i++) a[i] = getpz(in[c*j + q + c*J*i]);
                Butterfly<r, inv>::run(a);
                for (int i = 0; i < r; i++)
                    setpz(out[std::size_t(M)*std::size_t(j + J*i) + std::size_t(q)], a[i]);
            }
        }
    }

    template <bool inv> inline void lastPass1Any(const Context& cx, const int c, const int r0,
            const complex_t* const in, const std::size_t is, complex_t* const y, xmm* const scratch) noexcept
    {
        const int M = cx.f1->n, R = cx.f2->n, last = cx.f1->npass - 1, r = cx.f1->radix[last];
        const double* const cs = cx.f1->cs.data() + cx.f1->cs_offset[last];
        const complex_t* const base = cx.base + std::size_t(M)*std::size_t(r0/C);
        const int J = M/r;
        xmm* const a = scratch;
        for (int j = 0; j < J; j++) {
            for (int q = 0; q < c; q++) {
                for (int i = 0; i < r; i++) a[i] = getpz(in[is*std::size_t(j + J*i) + std::size_t(q)]);
                butterflyAny<inv>(r, cs, a, scratch + r);
                for (int i = 0; i < r; i++) {
                    const int k = j + J*i, k0 = k - k%C;
                    const int w = M - k0 < C ? M - k0 : C;
                    const xmm b = vmulq_n_f64(getpz(base[k]), cx.scale);
                    setpz(y[std::size_t(k0)*std::size_t(R) + std::size_t(r0 + q)*std::size_t(w) + std::size_t(k - k0)],
                          Dir<inv>::mulw(mulpz(b, getpz(cx.col[std::size_t(k)*C + std::size_t(q)])), a[i]));
                }
            }
        }
    }

    template <bool inv> inline void lastPass2Any(const Context& cx, const int c, const complex_t* const in,
            complex_t* const out, xmm* const scratch) noexcept
    {
        const int M = cx.f1->n, R = cx.f2->n, last = cx.f2->npass - 1, r = cx.f2->radix[last];
        const double* const cs = cx.f2->cs.data() + cx.f2->cs_offset[last];
        const int J = R/r;
        xmm* const a = scratch;
        for (int j = 0; j < J; j++) {
            for (int q = 0; q < c; q++) {
                for (int i = 0; i < r; i++) a[i] = getpz(in[std::size_t(c)*std::size_t(j + J*i) + std::size_t(q)]);
                butterflyAny<inv>(r, cs, a, scratch + r);
                for (int i = 0; i < r; i++) setpz(out[std::size_t(M)*std::size_t(j + J*i) + std::size_t(q)], a[i]);
            }
        }
    }

    template <int CC, bool EVEN, bool inv> inline void finish1(const Context& cx, const int c, const int r0,
            const complex_t* z, const std::size_t is, complex_t* y, xmm* scratch) noexcept
    {
        switch (cx.f1->radix[cx.f1->npass - 1]) {
        case 8:  lastPass1<8, CC, EVEN, inv>(cx, c, r0, z, is, y); break;
        case 4:  lastPass1<4, CC, EVEN, inv>(cx, c, r0, z, is, y); break;
        case 2:  lastPass1<2, CC, EVEN, inv>(cx, c, r0, z, is, y); break;
        case 3:  lastPass1<3, CC, EVEN, inv>(cx, c, r0, z, is, y); break;
        case 5:  lastPass1<5, CC, EVEN, inv>(cx, c, r0, z, is, y); break;
        case 7:  lastPass1<7, CC, EVEN, inv>(cx, c, r0, z, is, y); break;
        default: lastPass1Any<inv>(cx, c, r0, z, is, y, scratch); break;
        }
    }

    template <int CC, bool inv> inline void strip1(const Context& cx, const int c, const int r0, const complex_t* in,
            complex_t* y, complex_t* a, complex_t* b, xmm* scratch) noexcept
    {
        const complex_t* const z = corePasses<inv>(*cx.f1, c, in + r0, std::size_t(cx.f2->n), a, b, scratch);
        const std::size_t is = cx.f1->npass > 1 ? std::size_t(c) : std::size_t(cx.f2->n);   // one pass reads in itself
        if (CC == C && cx.f1->n % C == 0 && cx.f1->npass > 1) finish1<CC, CC == C, inv>(cx, c, r0, z, is, y, scratch);
        else                                                  finish1<CC, false, inv>(cx, c, r0, z, is, y, scratch);
    }

    template <int CC, bool inv> inline void strip2(const Context& cx, const int c, const int k0, const complex_t* y,
            complex_t* x, complex_t* a, complex_t* b, xmm* scratch) noexcept
    {
        const complex_t* const z = corePasses<inv>(*cx.f2, c, y + std::size_t(k0)*std::size_t(cx.f2->n), std::size_t(c), a, b, scratch);
        switch (cx.f2->radix[cx.f2->npass - 1]) {
        case 8:  lastPass2<8, CC, inv>(cx, c, z, x + k0); break;
        case 4:  lastPass2<4, CC, inv>(cx, c, z, x + k0); break;
        case 2:  lastPass2<2, CC, inv>(cx, c, z, x + k0); break;
        case 3:  lastPass2<3, CC, inv>(cx, c, z, x + k0); break;
        case 5:  lastPass2<5, CC, inv>(cx, c, z, x + k0); break;
        case 7:  lastPass2<7, CC, inv>(cx, c, z, x + k0); break;
        default: lastPass2Any<inv>(cx, c, z, x + k0, scratch); break;
        }
    }

    // the memory of the thread t: two tiles and the scratch area
    struct ThreadMemory
    {
        complex_t* a;
        complex_t* b;
        xmm* scratch;
        ThreadMemory(const Context& cx, const int t) noexcept :
            a(cx.tiles + std::size_t(t)*cx.per_thread), b(a + cx.tile_size), scratch(reinterpret_cast<xmm*>(b + cx.tile_size)) {}
    };

    // strip i of phase 1 and of phase 2; the last strip is narrower if R or M is not a multiple of C
    template <bool inv> inline void phase1(const Context& cx, const int i, const complex_t* in, complex_t* y, const ThreadMemory& m) noexcept
    {
        const int left = cx.f2->n - i*C;
        if (left >= C) strip1<C, inv>(cx, C, i*C, in, y, m.a, m.b, m.scratch);
        else           strip1<0, inv>(cx, left, i*C, in, y, m.a, m.b, m.scratch);
    }

    template <bool inv> inline void phase2(const Context& cx, const int i, const complex_t* y, complex_t* x, const ThreadMemory& m) noexcept
    {
        const int left = cx.f1->n - i*C;
        if (left >= C) strip2<C, inv>(cx, C, i*C, y, x, m.a, m.b, m.scratch);
        else           strip2<0, inv>(cx, left, i*C, y, x, m.a, m.b, m.scratch);
    }

    // in: the input, read in phase 1 only; it may be x
    template <bool inv> void runPhases(const Context& cx, const complex_t* in, complex_t* x, complex_t* y) noexcept
    {
        const int strips1 = (cx.f2->n + C-1)/C, strips2 = (cx.f1->n + C-1)/C;
#ifdef _OPENMP
        if (cx.nthreads > 1) {
            std::atomic<int> next1(0);
            std::atomic<int> next2(0);
#pragma omp parallel num_threads(cx.nthreads)
            {
                const ThreadMemory m(cx, omp_get_thread_num());
                for (int i; (i = next1.fetch_add(1, std::memory_order_relaxed)) < strips1; ) phase1<inv>(cx, i, in, y, m);
#pragma omp barrier
                // y is complete
                for (int i; (i = next2.fetch_add(1, std::memory_order_relaxed)) < strips2; ) phase2<inv>(cx, i, y, x, m);
            }
            return;
        }
#endif
        // no parallel region: entering one costs about 0.1 us even with one thread, much for a short FFT
        const ThreadMemory m(cx, 0);
        for (int i = 0; i < strips1; i++) phase1<inv>(cx, i, in, y, m);
        for (int i = 0; i < strips2; i++) phase2<inv>(cx, i, y, x, m);
    }

} /////////////////////////////////////////////////////////////////////////////

}

#endif // otfft_twophase_neon_h
