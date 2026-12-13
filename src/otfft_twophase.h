/******************************************************************************
*  OTFFT TwoPhase (DEWETRON fork; decision D35)
*
*  A threaded complex FFT in two parallel phases, built from the Stockham kernels of the
*  radix-8 class (otfft_avxdif8.h). The plans that FFTW prints for several threads have this
*  shape; it moves the data through memory about twice instead of once per pass.
*
*  N = R * M, x[n] with n = R*m + r (m < M, r < R). With F_r the FFT of size M of x[R*m + r]:
*      X[k + q*M] = sum over r of  W_R^(r*q) * ( W_N^(r*k) * F_r[k] )
*
*  Phase 1: the R child FFTs of size M. A work item is a strip of C children: it is gathered
*           into a tile of M*C values that stays in the L2 cache, transformed completely there
*           (the Stockham kernel with n = M and s = C does C interleaved FFTs), and stored to
*           y[k*R + r].
*  Phase 2: a work item is a strip of C columns k (C = B): the values y[k*R + r] are multiplied
*           by W_N^(r*k) while they are gathered into a tile (r*C values), the kernel with
*           n = R and s = C does the R-point FFTs of the C columns, and the result goes to
*           x[k + q*M].
*  Both phases run in one OpenMP parallel region (one barrier between them). x is input and
*  output, y is the work array of N values. The scale factor of the six transform functions is
*  folded into the table of the factors W_N^(r*k), so the kernels always run unscaled.
******************************************************************************/

#ifndef otfft_twophase_h
#define otfft_twophase_h

#include "otfft_avxdif8.h"
#include "otfft_tuning.h"

#include <cstdint>
#include <cstring>
#include <vector>
#include <emmintrin.h>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace OTFFT_NAMESPACE {

namespace OTFFT_TwoPhase { /////////////////////////////////////////////////////

    using namespace OTFFT;
    using namespace OTFFT_MISC;
    namespace K = OTFFT_AVXDIF8;

    // Lengths 2^MIN_LOG to 2^MAX_LOG are supported; they are the ones that were measured.
    constexpr int MIN_LOG = OTFFT::Tuning::TWOPHASE_MIN_LOG;
    constexpr int MAX_LOG = OTFFT::Tuning::TWOPHASE_MAX_LOG;

    // log2 of the child size M and the strip width C for each length. Chosen with the sweep of
    // docs/benchmarks.md ("Two-phase FFT"): the tile of M*C values and the tile of R*C values
    // both stay at or below 2^13 values (128 KB), so they fit in the L2 cache with the weights.
    // 2^16: (8, 4) since D39 (was (9, 16), whose phase 1 had only 8 strips: with 8 to 16 threads
    // on a Ryzen 9 3900X (8, 4) needs 0.54 to 0.65 of the time with a resident input).
    template <int LOGN> struct Shape;
    template <> struct Shape<16> { static constexpr int logm =  8, c =  4; };
    template <> struct Shape<17> { static constexpr int logm =  9, c =  4; };
    template <> struct Shape<18> { static constexpr int logm =  9, c =  4; };
    template <> struct Shape<19> { static constexpr int logm = 10, c =  4; };
    template <> struct Shape<20> { static constexpr int logm = 10, c =  8; };
    template <> struct Shape<21> { static constexpr int logm = 10, c =  4; };
    template <> struct Shape<22> { static constexpr int logm = 11, c =  4; };
    // 2^23 and 2^24 (D46): tiles of 2^13 and 2^14 values; M = 2^11 or 2^12 gave the same speed within 0.02
    // at 2^23, M = 2^12 was 0.06 faster at 2^24 with one thread (Ryzen 9 3900X)
    template <> struct Shape<23> { static constexpr int logm = 11, c =  4; };
    template <> struct Shape<24> { static constexpr int logm = 12, c =  4; };

    // A plan made with one OpenMP thread uses wider strips at 2^21 and 2^22 (D56): C = 16 columns, 256 bytes in a
    // row of each strided access instead of 64. The strided rows are a power of two apart; when the physical pages
    // are contiguous, or half of the page colours are missing, their accesses meet in a few L2 sets (D53). With one
    // thread (Ryzen 9 3900X, 20 processes per variant) C = 16 needed 0.87 to 0.90 of the time of C = 4 with pages in
    // random order and 0.40 to 0.66 with contiguous pages. With 12 threads it was 1.0 to 1.06 in a prototype (larger
    // tiles fill the L3), so several threads keep Shape. The tiles are M*16 values (0.5 to 1 MiB), above the L2.
    // 2^23 and 2^24 keep Shape: one thread gets FourStep there (D63; DIF16 from D52 before it), and TwoPhase with
    // C = 16 was 1.5 to 2.2 times slower than DIF16 with pages in random order.
    constexpr int SERIAL_WIDE_MIN_LOG = 21;
    constexpr int SERIAL_WIDE_MAX_LOG = 22;
    template <int LOGN> struct SerialShape { static constexpr int logm = Shape<LOGN>::logm, c = 16; };

    // everything the passes read; owned by FFT0 in otfft_algo_twophase.cpp
    struct Context
    {
        complex_t* W1;            // weights of the child FFTs: table for n*s = M*C
        complex_t* W2;            // weights of the column FFTs: table for n*s = R*C
        const complex_t* lo;      // W_N^e for e < M          (forward sign; inverse uses the conjugate)
        const complex_t* hi;      // scale * W_N^(M*j), j < R (forward sign; the inverse conjugates the product)
        complex_t* tiles;         // two tiles of tile_size values per thread
        bool stream;              // strided rows with non-temporal stores (D58, D59)
        size_t tile_size;
        int ntiles;
    };

    inline complex_t cmul(const complex_t a, const complex_t b) noexcept
    {
        return complex_t(a.Re*b.Re - a.Im*b.Im, a.Re*b.Im + a.Im*b.Re);
    }
    inline complex_t cconj(const complex_t a) noexcept { return complex_t(a.Re, -a.Im); }

    // Plans of 2^20 or more made with one OpenMP thread, and of 2^21 or more made with several, write their strided
    // rows (y in phase 1, x in phase 2) with non-temporal stores (D58, D59): each row of a strip is C*16 bytes, whole
    // 64-byte lines, that are not read again in this phase. Plain stores read every line first and keep it in the L2,
    // where the power-of-two stride puts the lines into a few sets (D53) and evicts the tile. Ryzen 9 3900X, pages in
    // random order: one thread 0.85 to 0.89 of the time at 2^20 to 2^22; 12 threads 0.71 to 0.94 at 2^21 to 2^24, but
    // 1.17 to 1.74 at 2^20, whose arrays fit in the L3 of 12 threads, where the next pass finds them. Only when the
    // array is 64-byte aligned (else plain stores).
    constexpr int STREAM_MIN_LOG = 20;
    constexpr int STREAM_MIN_LOG_THREADED = 21;
    inline bool streams(const int threads, const int log_n) noexcept
    {
        return log_n >= (threads == 1 ? STREAM_MIN_LOG : STREAM_MIN_LOG_THREADED);
    }

    template <int C> inline void storeRow(complex_t* dst, const complex_t* src, bool nt) noexcept
    {
        if (nt) {
            for (int c = 0; c < C; c++)
                _mm_stream_pd(reinterpret_cast<double*>(dst + c), _mm_loadu_pd(reinterpret_cast<const double*>(src + c)));
        }
        else std::memcpy(dst, src, C*sizeof(complex_t));
    }

    template <int n, int s, bool inv> struct Kernel;
    template <int n, int s> struct Kernel<n, s, false>
    {
        static void run(complex_vector x, complex_vector y, const_complex_vector W) noexcept
        {
            K::fwdfft<n,s,false,scale_1>()(x, y, W);
        }
    };
    template <int n, int s> struct Kernel<n, s, true>
    {
        static void run(complex_vector x, complex_vector y, const_complex_vector W) noexcept
        {
            K::invfft<n,s,false,scale_1>()(x, y, W);
        }
    };

    template <int LOGN, int LOGM, int CC, bool inv> struct Pass
    {
        static constexpr int logm = LOGM;
        static constexpr int C = CC;
        static constexpr int M = 1 << logm;
        static constexpr int N = 1 << LOGN;
        static constexpr int R = N / M;

        // in: the input, read in phase 1 only; nullptr for a transform in place, which reads x (D45)
        static void run(const Context& cx, const complex_t* in, complex_vector x, complex_vector y) noexcept
        {
            const complex_t* const src = in ? in : x;
            const bool full = (C*sizeof(complex_t)) % 64 == 0;
            const bool nty = cx.stream && full && (reinterpret_cast<std::uintptr_t>(y) & 63) == 0;
            const bool ntx = cx.stream && full && (reinterpret_cast<std::uintptr_t>(x) & 63) == 0;
#ifdef _OPENMP
            // never more threads than tiles (set at plan time) or than the user allows now
            const int nthreads = cx.ntiles < omp_get_max_threads() ? cx.ntiles : omp_get_max_threads();
#pragma omp parallel num_threads(nthreads)
#endif
            {
#ifdef _OPENMP
                const int t = omp_get_thread_num();
#else
                const int t = 0;
#endif
                complex_t* const t1 = cx.tiles + 2*size_t(t)*cx.tile_size;
                complex_t* const t2 = t1 + cx.tile_size;

#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                for (int r0 = 0; r0 < R; r0 += C) {
                    for (int m = 0; m < M; m++)
                        std::memcpy(t1 + size_t(m)*C, src + size_t(R)*m + r0, C*sizeof(complex_t));
                    Kernel<M,C,inv>::run(t1, t2, cx.W1);
                    for (int k = 0; k < M; k++)
                        storeRow<C>(y + size_t(k)*R + r0, t1 + size_t(k)*C, nty);
                }
                // non-temporal stores are weakly ordered: the fence makes them visible before the barrier,
                // after which other threads read y
                if (nty) _mm_sfence();
#ifdef _OPENMP
#pragma omp barrier
#endif
                // y is complete

#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                for (int k0 = 0; k0 < M; k0 += C) {
                    for (int b = 0; b < C; b++) {
                        const complex_t* const row = y + size_t(k0 + b)*R;
                        const long long k = k0 + b;
                        for (int r = 0; r < R; r++) {
                            const long long e = (static_cast<long long>(r) * k) & (N - 1);
                            complex_t w = cmul(cx.hi[e >> logm], cx.lo[e & (M - 1)]);
                            if (inv) w = cconj(w);
                            t1[b + size_t(C)*r] = cmul(row[r], w);
                        }
                    }
                    Kernel<R,C,inv>::run(t1, t2, cx.W2);
                    for (int q = 0; q < R; q++)
                        storeRow<C>(x + size_t(k0) + size_t(q)*M, t1 + size_t(q)*C, ntx);
                }
                if (ntx) _mm_sfence();   // before the barrier at the end of the parallel region
            }
        }
    };

} /////////////////////////////////////////////////////////////////////////////

}

#endif // otfft_twophase_h
