// Copyright DEWETRON GmbH 2026
// RealDIT (decisions D50, D60, D91): the forward real FFT by decimation in time, used with one thread at 2^20 and 2^21
// (AVX2, AVX-512) and with several threads from 48,000 (NEON).
//
// The N real values x are read as h = N/2 complex values z[n] = x[2n] + i*x[2n+1], and h = P*m.
//   1. gather:   B_j[t] = z[j + P*t] for j < P, t < m   (P sequences of length m, one array)
//   2. P complex FFTs of length m (one per thread if there are several); F_j = FFT(B_j), unscaled
//   3. one pass over the columns k1 < m: the FFT of z is
//          Z[k1 + m*k2] = sum over j of W_P^(j*k2) * (W_h^(j*k1) * F_j[k1])
//      (a twiddle and a radix-P DFT per column), and the spectrum of x is the real/complex split
//          X[k] = E + W_N^k * O,  E = (Z[k] + conj Z[h-k]) / 2,  O = (Z[k] - conj Z[h-k]) / (2i).
//      Z[h-k] for k = k1 + m*k2 lies in column m-k1, so the pass takes the columns k1 and m-k1
//      together (one in each half of an AVX register) and writes X[k], X[h-k] and their mirrors
//      X[N-k], X[h+k] (the API's output has all N values). The columns 0 and m/2 pair with
//      themselves and are done separately.
// The structure follows FFTW's rdft2 solvers with a hc2c combining pass (rdft/ct-hc2c.c,
// rdft/ct-hc2c-direct.c in FFTW 3.3.10); this is OTFFT's own code, written from the formulas above.
// Steps 1 to 3 run in one OpenMP parallel region. The P sequences are transformed in place, each
// with its own part of y as the work area (y is written by step 3 only).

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

#include <cmath>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_OPENMP) && (defined(USE_AVX2) || defined(USE_AVX512) || defined(USE_NEON))
#define OTFFT_REALDIT_ENABLED 1
#ifndef USE_NEON
#include <immintrin.h>
#endif
#endif

namespace OTFFT_NAMESPACE
{
    namespace
    {
        // padding between the sequences: P sequences of m values, m a power of two, lie at the same
        // cache sets otherwise (the column pass reads all of them at the same index)
        const int PAD = 4;

        // columns per block in the column pass: the outputs of a block are buffered and written as
        // runs of KB values to each of the 4*P output streams
        const int KB = 32;

#ifdef USE_NEON
        // Whether the column pass buffers its output (D91). The 32 output streams lie n bytes apart: if n is a
        // multiple of 2048 they meet in the same cache sets, and writing them directly took up to 2.1x as
        // long; at other lengths the buffer costs up to 1.4x. The other backends always buffer.
        bool buffered(const int n) noexcept { return n % 2048 == 0; }
#endif

        complex_t unit(const long long e, const long long n)
        {
            const long long r = e % n;
            const long double theta = -2.0L * 3.14159265358979323846264338327950288L * (long double)r / (long double)n;
            return complex_t(double(cosl(theta)), double(sinl(theta)));
        }
    }

    // With the AVX2 and AVX-512 backends and one OpenMP thread, for N = 2^20 and 2^21 (D50, D60). Measured
    // on a Ryzen 9 3900X against the inner complex FFT and the split: 0.77 to 0.88 of the time there, but
    // 1.21 to 1.26 at 2^19, 1.03 to 1.13 at 2^23 and 2^24, and 1.16 to 1.28 at 1,000,000. With several
    // threads it was slower whenever the input had just been written by one thread (perf-loop iteration 21).
    // At 2^22 the inner TwoPhase (with D56 and D58) is now faster: 0.88 to 0.91 of RealDIT's time with
    // scattered pages, 0.68 to 0.73 with contiguous ones (D60).
    //
    // With the NEON backend it is used with several threads instead (D91), measured on an Apple M4 against the
    // inner complex FFT: 0.61 to 0.96 of the time in this range. With one thread it is slower there. Not for powers
    // of two: with the TwoPhase of this backend (D92) the inner FFT and the split take 0.60 to 0.80 of its time.
    bool RealDIT::selected(int n) noexcept
    {
#if defined(OTFFT_REALDIT_ENABLED) && defined(USE_NEON)
        const int threads = omp_get_max_threads();
        if (threads < 2 || n % (4 * P) != 0 || (n & (n - 1)) == 0) return false;
        const int from = threads < 6 ? 48000 : buffered(n) ? 150000 : 90000;
        const int to = threads >= 6 || buffered(n) ? 400000 : threads == 2 ? 2000000 : 1000000;
        return from <= n && n <= to;
#elif defined(OTFFT_REALDIT_ENABLED)
        return omp_get_max_threads() == 1 && (n == (1 << 20) || n == (1 << 21));
#else
        (void)n;
        return false;
#endif
    }

    // Whether a new real FFT plan of length n uses RealDIT now; checked by unit_tests/otfft_realdit_test.cpp.
    bool selectedRealDIT(int n) noexcept
    {
        return RealDIT::selected(n);
    }

    RealDIT::RealDIT(int n) : N(n), h(n / 2), m(n / 2 / P), ms(n / 2 / P + PAD), sub(), blocks(), twiddles(), edge(), nareas(0), areas()
    {
        if (n < 4 * P || n % (4 * P) != 0) throw std::domain_error("OTFFT RealDIT: the length must be a multiple of 32");
        sub.setup(m, false, true);
        blocks.setup(P * ms);
#if defined(USE_NEON) && defined(_OPENMP)
        nareas = omp_get_max_threads() < P ? omp_get_max_threads() : P;
        areas.setup(nareas * workSize(m));
#endif
        // per column k1 in [1, m/2), 16 values: for j = 1..P-1 the pair W_h^(j*k1), W_h^(j*(m-k1)),
        // then the pair W_N^k1, W_N^(m-k1)
        const int nk = m / 2;
        twiddles.setup(16 * nk);
        for (int k1 = 1; k1 < nk; k1++) {
            complex_t* const t = &twiddles + 16 * k1;
            for (int j = 1; j < P; j++) {
                t[2 * (j - 1)]     = unit(static_cast<long long>(j) * k1, h);
                t[2 * (j - 1) + 1] = unit(static_cast<long long>(j) * (m - k1), h);
            }
            t[14] = unit(k1, N);
            t[15] = unit(m - k1, N);
        }
        // the columns 0 and m/2: W_h^(j*k), k = k1 + m*k2, at [c*P*P + k2*P + j]
        edge.setup(2 * P * P);
        for (int c = 0; c < 2; c++) {
            const int k1 = c * (m / 2);
            for (int k2 = 0; k2 < P; k2++)
                for (int j = 0; j < P; j++)
                    (&edge)[c * P * P + k2 * P + j] = unit(static_cast<long long>(j) * (k1 + static_cast<long long>(m) * k2), h);
        }
    }

#ifdef OTFFT_REALDIT_ENABLED
    namespace
    {
#ifdef USE_NEON
        typedef ymm v2;       // two complex values, in two registers
        typedef xmm v1;       // one complex value

        inline v2 load2(const complex_t* a, const complex_t* b) noexcept { return cmplx2(*a, *b); }
        inline v2 cnj2(const v2 a) noexcept { return cnjpz2(a); }
        inline v2 mulmi2(const v2 a) noexcept                              // -i * a
        {
            const v2 r = { vextq_f64(a.lo, a.lo, 1), vextq_f64(a.hi, a.hi, 1) };
            return cnjpz2(r);
        }
        inline v2 mul2(const v2 a, const v2 b) noexcept { return mulpz2(a, b); }
        inline v2 add2(const v2 a, const v2 b) noexcept { return addpz2(a, b); }
        inline v2 sub2(const v2 a, const v2 b) noexcept { return subpz2(a, b); }
        inline v2 scale2(const v2 s, const v2 a) noexcept { return mulpd2(s, a); }
        inline v2 mulw8(const v2 a) noexcept                               // W_8 * a
        {
            return scale2(cmplx2(M_SQRT1_2, M_SQRT1_2, M_SQRT1_2, M_SQRT1_2), add2(a, mulmi2(a)));
        }
        inline v2 set2(const double a, const double b, const double c, const double d) noexcept { return cmplx2(a, b, c, d); }
        inline v2 loadpair(const complex_t* p) noexcept { return getpz2(p); }
        inline v2 dup2(const complex_t* p) noexcept { return duppz3(*p); }
        inline v2 lolo(const v2 a, const v2 b) noexcept { return catlo(a, b); }
        inline v2 hihi(const v2 a, const v2 b) noexcept { return cathi(a, b); }
        inline v1 low(const v2 a) noexcept { return a.lo; }
        inline v1 high(const v2 a) noexcept { return a.hi; }
        inline v1 load1(const complex_t* p) noexcept { return getpz(*p); }
        inline v1 loadu1(const complex_t* p) noexcept { return getpz(*p); }
        inline void store1(complex_t* p, const v1 v) noexcept { setpz(*p, v); }
        inline void storeu1(complex_t* p, const v1 v) noexcept { setpz(*p, v); }
        inline void stream1(complex_t* p, const v1 v) noexcept { setpz(*p, v); }   // no non-temporal store
        inline void fence() noexcept {}
#else
        typedef __m256d v2;   // two complex values

        inline v2 load2(const complex_t* a, const complex_t* b) noexcept
        {
            return _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&a->Re)), _mm_loadu_pd(&b->Re), 1);
        }

        inline v2 cnj2(const v2 a) noexcept
        {
            return _mm256_xor_pd(a, _mm256_set_pd(-0.0, 0.0, -0.0, 0.0));
        }

        // -i * a
        inline v2 mulmi2(const v2 a) noexcept
        {
            return _mm256_xor_pd(_mm256_permute_pd(a, 0x5), _mm256_set_pd(-0.0, 0.0, -0.0, 0.0));
        }

        // a * b
        inline v2 mul2(const v2 a, const v2 b) noexcept
        {
            const v2 br = _mm256_movedup_pd(b);
            const v2 bi = _mm256_permute_pd(b, 0xF);
            const v2 as = _mm256_permute_pd(a, 0x5);
#ifdef __FMA__
            return _mm256_fmaddsub_pd(a, br, _mm256_mul_pd(as, bi));
#else
            return _mm256_addsub_pd(_mm256_mul_pd(a, br), _mm256_mul_pd(as, bi));
#endif
        }

        // W_8 * a = (1 - i)/sqrt(2) * a
        inline v2 mulw8(const v2 a) noexcept
        {
            return _mm256_mul_pd(_mm256_set1_pd(M_SQRT1_2), _mm256_add_pd(a, mulmi2(a)));
        }

        typedef __m128d v1;   // one complex value

        inline v2 add2(const v2 a, const v2 b) noexcept { return _mm256_add_pd(a, b); }
        inline v2 sub2(const v2 a, const v2 b) noexcept { return _mm256_sub_pd(a, b); }
        inline v2 scale2(const v2 s, const v2 a) noexcept { return _mm256_mul_pd(s, a); }
        inline v2 set2(const double a, const double b, const double c, const double d) noexcept { return _mm256_set_pd(d, c, b, a); }
        inline v2 loadpair(const complex_t* p) noexcept { return _mm256_load_pd(&p->Re); }
        inline v2 dup2(const complex_t* p) noexcept { return _mm256_broadcast_pd(reinterpret_cast<const __m128d*>(&p->Re)); }
        inline v2 lolo(const v2 a, const v2 b) noexcept { return _mm256_permute2f128_pd(a, b, 0x20); }
        inline v2 hihi(const v2 a, const v2 b) noexcept { return _mm256_permute2f128_pd(a, b, 0x31); }
        inline v1 low(const v2 a) noexcept { return _mm256_castpd256_pd128(a); }
        inline v1 high(const v2 a) noexcept { return _mm256_extractf128_pd(a, 1); }
        inline v1 load1(const complex_t* p) noexcept { return _mm_load_pd(&p->Re); }
        inline v1 loadu1(const complex_t* p) noexcept { return _mm_loadu_pd(&p->Re); }
        inline void store1(complex_t* p, const v1 v) noexcept { _mm_store_pd(&p->Re, v); }
        inline void storeu1(complex_t* p, const v1 v) noexcept { _mm_storeu_pd(&p->Re, v); }
        inline void stream1(complex_t* p, const v1 v) noexcept { _mm_stream_pd(&p->Re, v); }
        inline void fence() noexcept { _mm_sfence(); }
#endif
    }

    void RealDIT::fwd(const_double_vector x, complex_vector y, double scale) const noexcept
    {
        const complex_t* const z = reinterpret_cast<const complex_t*>(x);
        complex_t* const B = &blocks;
        const complex_t* const TW = &twiddles;
        const complex_t* const EW = &edge;
        const int nk = m / 2;
        const int nblocks = (nk - 1 + KB - 1) / KB;
        const double hs = 0.5 * scale;
        // from 2^20 the N outputs (16 MiB and more) do not fit the L3 of one CCX of the Ryzen 9 3900X
        const bool stream = N >= (1 << 20);
#ifdef USE_NEON
        const bool direct = !buffered(N);
#endif

        #pragma omp parallel
        {
            // 1. gather
            #pragma omp for schedule(static)
            for (int t = 0; t < m; t++) {
                const complex_t* const src = z + static_cast<size_t>(P) * t;
                for (int j = 0; j < P; j++) {
                    storeu1(&B[static_cast<size_t>(j) * ms + t], loadu1(&src[j]));
                }
            }

            // 2. the P sequences; y + j*m is the work area of sequence j (P*m = h <= N values)
#ifdef USE_NEON
            // or an area of the thread, at a good distance from the sequence (D91); more threads than the plan
            // was made for have none
            const int thread = omp_get_thread_num();
            #pragma omp for schedule(static)
            for (int j = 0; j < P; j++) {
                complex_t* const seq = B + static_cast<size_t>(j) * ms;
                sub.fwd0(seq, thread < nareas ? placeWork(&areas + static_cast<size_t>(thread) * workSize(m), seq)
                                              : y + static_cast<size_t>(j) * m);
            }
#else
            #pragma omp for schedule(static)
            for (int j = 0; j < P; j++) {
                sub.fwd0(B + static_cast<size_t>(j) * ms, y + static_cast<size_t>(j) * m);
            }
#endif

            // 3a. the columns 0 and m/2 (they pair with themselves)
            #pragma omp single nowait
            {
                for (int c = 0; c < 2; c++) {
                    const int k1 = c * nk;
                    complex_t Z[P];
                    for (int k2 = 0; k2 < P; k2++) {
                        double re = 0, im = 0;
                        for (int j = 0; j < P; j++) {
                            const complex_t a = B[static_cast<size_t>(j) * ms + k1];
                            const complex_t w = EW[c * P * P + k2 * P + j];
                            re += a.Re * w.Re - a.Im * w.Im;
                            im += a.Re * w.Im + a.Im * w.Re;
                        }
                        Z[k2] = complex_t(re, im);
                    }
                    for (int k2 = 0; k2 < P; k2++) {
                        const int k = k1 + m * k2;
                        // Z[h-k]: in column k1 too, at k2' = (h - k - k1) / m (mod P)
                        const int kr = (h - k) % h;
                        const complex_t a = Z[k2];
                        const complex_t b = Z[((kr - k1) / m) % P];
                        // E = (a + conj b)/2, O = (a - conj b)/(2i)
                        const double er = 0.5 * (a.Re + b.Re), ei = 0.5 * (a.Im - b.Im);
                        const double dr = 0.5 * (a.Re - b.Re), di = 0.5 * (a.Im + b.Im);
                        const double orr = di, oi = -dr;
                        if (k == 0) {
                            // X[0] = E + O, X[h] = E - O (W_N^0 = 1, W_N^h = -1)
                            y[0] = complex_t(scale * (er + orr), scale * (ei + oi));
                            y[h] = complex_t(scale * (er - orr), scale * (ei - oi));
                            continue;
                        }
                        const complex_t w = unit(k, N);
                        const double xr = er + w.Re * orr - w.Im * oi;
                        const double xi = ei + w.Re * oi + w.Im * orr;
                        y[k]     = complex_t(scale * xr,  scale * xi);
                        y[N - k] = complex_t(scale * xr, -scale * xi);
                    }
                }
            }

            // 3b. the column pairs k1, m-k1 for k1 in [1, m/2), in blocks of KB columns
            const v2 half = set2(hs, hs, hs, hs);
            // W_16^k2 in the low half and W_16^(7-k2) in the high half, k2 < 4
            v2 w16[4];
            for (int k2 = 0; k2 < 4; k2++) {
                const double a0 = -2 * M_PI * k2 / 16, a1 = -2 * M_PI * (7 - k2) / 16;
                w16[k2] = set2(std::cos(a0), std::sin(a0), std::cos(a1), std::sin(a1));
            }
            alignas(32) complex_t bufX[P][KB], bufXc[P][KB], bufYc[P][KB], bufY[P][KB];

            #pragma omp for schedule(static)
            for (int b = 0; b < nblocks; b++) {
                const int k1s = 1 + b * KB;
                const int cnt = (nk - k1s) < KB ? (nk - k1s) : KB;
                for (int i = 0; i < cnt; i++) {
                    const int k1 = k1s + i;
                    const int k1b = m - k1;
                    const complex_t* const t = TW + 16 * static_cast<size_t>(k1);
                    v2 u[P];
                    u[0] = load2(B + k1, B + k1b);
                    for (int j = 1; j < P; j++) {
                        const complex_t* const s = B + static_cast<size_t>(j) * ms;
                        u[j] = mul2(load2(s + k1, s + k1b), loadpair(t + 2 * (j - 1)));
                    }
                    // radix-8 DFT of u: Z[k2] for k2 < 8, low half column k1, high half column m-k1
                    const v2 s04 = add2(u[0], u[4]), d04 = sub2(u[0], u[4]);
                    const v2 s26 = add2(u[2], u[6]), d26 = mulmi2(sub2(u[2], u[6]));
                    const v2 s15 = add2(u[1], u[5]), d15 = sub2(u[1], u[5]);
                    const v2 s37 = add2(u[3], u[7]), d37 = mulmi2(sub2(u[3], u[7]));
                    const v2 E0 = add2(s04, s26), E2 = sub2(s04, s26);
                    const v2 E1 = add2(d04, d26), E3 = sub2(d04, d26);
                    const v2 O0 = add2(s15, s37), O2 = mulmi2(sub2(s15, s37));
                    const v2 O1 = mulw8(add2(d15, d37));
                    const v2 O3 = mulmi2(mulw8(sub2(d15, d37)));
                    v2 Z[P];
                    Z[0] = add2(E0, O0); Z[4] = sub2(E0, O0);
                    Z[1] = add2(E1, O1); Z[5] = sub2(E1, O1);
                    Z[2] = add2(E2, O2); Z[6] = sub2(E2, O2);
                    Z[3] = add2(E3, O3); Z[7] = sub2(E3, O3);
                    // the split: Z[k1 + m*k2] (low half of Z[k2]) pairs with Z[(m-k1) + m*(7-k2)]
                    // (high half of Z[7-k2]); the low half below is k = k1 + m*k2, the high half
                    // k = k1 + m*(7-k2)
                    const v2 wn = dup2(t + 14);   // W_N^k1
                    const int r = cnt - 1 - i;
                    for (int k2 = 0; k2 < 4; k2++) {
                        const v2 A  = lolo(Z[k2], Z[7 - k2]);
                        const v2 Bc = cnj2(hihi(Z[7 - k2], Z[k2]));
                        const v2 E  = scale2(half, add2(A, Bc));
                        const v2 O  = mulmi2(scale2(half, sub2(A, Bc)));
                        const v2 WO = mul2(mul2(wn, w16[k2]), O);
                        const v2 X  = add2(E, WO);   // X[k]
                        const v2 Y  = sub2(E, WO);   // conj X[h-k] = X[h+k]
                        const v2 Xc = cnj2(X), Yc = cnj2(Y);
                        const int qa = k2, qb = 7 - k2;
#ifdef USE_NEON
                        if (direct) {
                            complex_t* const ya = y + (k1 + static_cast<size_t>(m) * qa);
                            complex_t* const yb = y + (k1 + static_cast<size_t>(m) * qb);
                            complex_t* const ra = y + (h - k1 - static_cast<size_t>(m) * qa);
                            complex_t* const rb = y + (h - k1 - static_cast<size_t>(m) * qb);
                            storeu1(ya, low(X));       storeu1(yb, high(X));
                            storeu1(ya + h, low(Y));   storeu1(yb + h, high(Y));
                            storeu1(ra + h, low(Xc));  storeu1(rb + h, high(Xc));
                            storeu1(ra, low(Yc));      storeu1(rb, high(Yc));
                            continue;
                        }
#endif
                        store1(&bufX[qa][i],  low(X));
                        store1(&bufX[qb][i],  high(X));
                        store1(&bufY[qa][i],  low(Y));
                        store1(&bufY[qb][i],  high(Y));
                        store1(&bufXc[qa][r], low(Xc));
                        store1(&bufXc[qb][r], high(Xc));
                        store1(&bufYc[qa][r], low(Yc));
                        store1(&bufYc[qb][r], high(Yc));
                    }
                }
#ifdef USE_NEON
                if (direct) continue;
#endif
                // write the block: k = k1 + m*q for k1 in [k1s, k1s+cnt) to y[k] and y[h+k] (rising),
                // and to y[N-k] and y[h-k] (falling, buffered in reverse)
                for (int q = 0; q < P; q++) {
                    const int k = k1s + m * q;
                    complex_t* const d0 = y + k;
                    complex_t* const d1 = y + h + k;
                    complex_t* const d2 = y + (N - k - (cnt - 1));
                    complex_t* const d3 = y + (h - k - (cnt - 1));
                    if (stream) {
                        // the output is larger than the cache: write past it (no read for ownership)
                        for (int c = 0; c < cnt; c++) {
                            stream1(&d0[c], load1(&bufX[q][c]));
                            stream1(&d1[c], load1(&bufY[q][c]));
                            stream1(&d2[c], load1(&bufXc[q][c]));
                            stream1(&d3[c], load1(&bufYc[q][c]));
                        }
                        continue;
                    }
                    for (int c = 0; c < cnt; c++) {
                        storeu1(d0 + c, load1(&bufX[q][c]));
                        storeu1(d1 + c, load1(&bufY[q][c]));
                        storeu1(d2 + c, load1(&bufXc[q][c]));
                        storeu1(d3 + c, load1(&bufYc[q][c]));
                    }
                }
            }
            if (stream) fence();
        }
    }
#else
    void RealDIT::fwd(const_double_vector, complex_vector, double) const noexcept {}
#endif
}
