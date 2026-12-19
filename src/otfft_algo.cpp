// Copyright DEWETRON GmbH 2017
// based on OK-Ojisan Template FFT

#include "otfft_types.h"
#include "otfft_misc.h"
#include "otfft.h"
#include "otfft_platform.h"
#include "otfft_tuning.h"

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

#include <cassert>
#include <stdint.h>
#include <iostream>
#ifdef _OPENMP
#include <omp.h>
#include <cstdint>
#include <cstdlib>
#endif

namespace OTFFT_NAMESPACE
{
    // How this backend was compiled; checked by unit_tests/otfft_backend_test.cpp (D21).
    bool compiledWithAvx()
    {
#ifdef __AVX__
        return true;
#else
        return false;
#endif
    }

    bool compiledWithAvx2()
    {
#ifdef __AVX2__
        return true;
#else
        return false;
#endif
    }

    bool compiledWithAvx512()
    {
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
        return true;
#else
        return false;
#endif
    }

    bool compiledWithFma()
    {
#ifdef __FMA__
        return true;
#else
        return false;
#endif
    }

#ifdef USE_NEON
    // with the complex multiply-add instructions of ARMv8.3 (D82)
    bool compiledWithFcma()
    {
#ifdef __ARM_FEATURE_COMPLEX
        return true;
#else
        return false;
#endif
    }
#endif

    namespace OTFFT_AVXDIF4 { extern std::unique_ptr<FFT_IF> instance(); }
    namespace OTFFT_AVXDIT4 { extern std::unique_ptr<FFT_IF> instance(); }
    namespace OTFFT_AVXDIF8 { extern std::unique_ptr<FFT_IF> instance(); }
    namespace OTFFT_AVXDIT8 { extern std::unique_ptr<FFT_IF> instance(); }
    namespace OTFFT_SixStep { extern std::unique_ptr<FFT_IF> instance(); }
    namespace OTFFT_TwoPhase { extern std::unique_ptr<FFT_IF> instance(); }
    namespace OTFFT_FourStep { extern std::unique_ptr<FFT_IF> instance(); }
    namespace OTFFT_AVXDIF16 { extern std::unique_ptr<FFT_IF> instance(); }
    namespace OTFFT_AVXDIT16 { extern std::unique_ptr<FFT_IF> instance(); }
    namespace OTFFT_MixedRadix { extern std::unique_ptr<FFT_IF> instance(); }
    namespace OTFFT_TwoPhaseMixed { extern std::unique_ptr<FFT_IF> instance(); int chooseM(int n) noexcept; }

    // see upstream otfft.cpp
    namespace FFT1 = OTFFT_AVXDIF4;
    namespace FFT2 = OTFFT_AVXDIT4;
    namespace FFT3 = OTFFT_AVXDIF8;
    namespace FFT4 = OTFFT_AVXDIT8;
    namespace FFT5 = OTFFT_AVXDIF16;
    namespace FFT6 = OTFFT_AVXDIT16;
    namespace FFT7 = OTFFT_SixStep;
    namespace FFT8 = OTFFT_MixedRadix;
    namespace FFT_TWOPHASE = OTFFT_TwoPhase;
    namespace FFT_FOURSTEP = OTFFT_FourStep;

    namespace
    {
        // Algorithm per length 2^log_N (index log_N, 1 to 24), numbered as FFT1 to FFT7 above:
        // 1 DIF4, 2 DIT4, 3 DIF8, 4 DIT8, 5 DIF16, 6 DIT16, 7 SixStep, 8 TwoPhase (only for the
        // lengths 2^16 to 2^24, threaded; D35, D46), 9 FourStep (2^23 and 2^24 with one thread; D63).
        //
#ifndef USE_NEON
        // Used when more than one OpenMP thread is configured and the length is at least
        // THREADED_MIN_LOG: the upstream table (see upstream otfft_gen_*.h), except 2^16 and
        // 2^17 (D25). From 2^18 it is SixStep, the algorithm that scales with threads (12
        // threads on the Ryzen: SixStep is fastest at most lengths from 2^18, see
        // docs/benchmarks.md). At 2^16 and 2^17 DIF4 was fastest with 4 to 24 threads on the
        // Ryzen 9 3900X; the upstream picks (SixStep, DIT8) were 1.7x and 2.5x slower.
        const int ALGORITHM_THREADED[25] = {0,
            2, 1, 4, 1, 4, 3, 5, 3, 3, 1, 5, 4, 3, 4, 4, 1, 1, 7, 7, 7, 7, 7, 7, 7};

        // Used with one thread. Measured with tools/ffttune on an Intel Core Ultra 7 268V
        // (MSVC) and an AMD Ryzen 9 9950X (GCC), see docs/benchmarks.md ("Algorithm
        // selection baseline"): for each length from 2^14 the algorithm whose slowdown against
        // the fastest is smallest on the worse of the two machines (at most 1.26x). Lengths up
        // to 2^13 are unchanged: the algorithms are within noise or 1.1x apart there.
        const int ALGORITHM_SERIAL[25] = {0,
            2, 1, 4, 1, 4, 3, 5, 3, 3, 1, 5, 4, 3, 3, 3, 1, 3, 3, 3, 3, 3, 5, 5, 3};

#else
        // The NEON backend has its own tables (D83), measured on an Apple M4 (4 performance and 6 efficiency
        // cores), see docs/benchmarks.md ("Algorithm tables of the NEON backend"). With one thread the radix-4
        // classes are the fastest, or within 2% of it, from 2^8 to 2^24.
        const int ALGORITHM_NEON_SERIAL[25] = {0,
            1, 1, 3, 6, 3, 2, 6, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2};

        // Several threads, used from THREADED_MIN_LOG: the backend's own TwoPhase (D92) was the fastest at every
        // length from 2^15 to 2^24 with 2 to 10 threads.
        const int NEON_THREADED = 8;
        // "many" threads in the rule for TwoPhaseMixed (useTwoPhaseMixed, D83)
        const int NEON_MANY_THREADS = 6;
#endif

        // Below this length (log2) the best algorithm with several threads is slower than the
        // best one with a single thread: 1.5x at 2^13 and 1.2x at 2^14 with 12 threads on a
        // Ryzen 9 9950X; on a Core Ultra 7 268V with 2 to 8 threads threading helps from about
        // 2^14 to 2^15 (docs/benchmarks.md, "Thread break-even", decision D17). From 2^15 up
        // ALGORITHM_THREADED is used; below it ALGORITHM_SERIAL, and the algorithm classes
        // do not use threads there (their OMP_THRESHOLD is above these lengths).
        const int THREADED_MIN_LOG = 15;

        // From SERIAL_TWOPHASE_MIN_LOG to SERIAL_TWOPHASE_MAX_LOG (log2) the AVX2 and AVX-512 backends use
        // TwoPhase with one thread as well (D43); above it FourStep (D63; DIF16 from D52 before it).
        const int SERIAL_TWOPHASE_MIN_LOG = 20;
        const int SERIAL_TWOPHASE_MAX_LOG = 22;

        // The table is chosen when the plan is made, from the OpenMP thread count at that time.
        // realInner: the plan is the complex FFT of length N/2 inside the real FFT (RFFT), whose
        // input was just written by one thread (the copy in RFFT::fwd0).
        // oneThread: the plan runs on one thread inside a parallel region (RealDIT, D50).
        int selectAlgorithm(int log_N, bool realInner = false, bool oneThread = false) noexcept
        {
#ifdef _OPENMP
            const bool threaded = !oneThread && omp_get_max_threads() > 1 && log_N >= THREADED_MIN_LOG;
#else
            const bool threaded = false;
#endif
#if defined(USE_AVX512)
            const Tuning::Backend backend = Tuning::BACKEND_AVX512;
#elif defined(USE_AVX2)
            const Tuning::Backend backend = Tuning::BACKEND_AVX2;
#elif defined(USE_AVX)
            const Tuning::Backend backend = Tuning::BACKEND_AVX;
#elif defined(USE_NEON)
            const Tuning::Backend backend = Tuning::BACKEND_NEON;
#else
            const Tuning::Backend backend = Tuning::BACKEND_SSE2;
#endif
            // a loaded tuning file (loadTuningFile, D22) wins over the built-in tables
            int tuned = Tuning::lookup(backend, threaded, log_N);
#if defined(USE_AVX512)
            // the AVX-512 backend runs the code of the AVX2 backend (D32): for a length without an avx512 entry
            // an avx2 entry applies, so a file tuned for AVX2 keeps working when AUTO picks AVX-512 (D93)
            if (tuned == 0) tuned = Tuning::lookup(Tuning::BACKEND_AVX2, threaded, log_N);
#endif
            // TwoPhase exists for some lengths only (the tuning file loader refuses it elsewhere)
            if (tuned == 8 && (log_N < Tuning::twoPhaseMinLog(backend) || log_N > Tuning::TWOPHASE_MAX_LOG)) tuned = 0;
            if (tuned != 0) return tuned;
#if defined(_OPENMP) && (defined(USE_AVX2) || defined(USE_AVX512))
            // TwoPhase (D35) with the AVX2 and AVX-512 backends, from 2^18 with any number of threads
            // and for 2^16 and 2^17 from 8 threads: measured on a Ryzen 9 9950X (AVX2 backend, 2 to 16
            // threads) it needs 0.55 to 0.95 of the time of the table below there (1.02 at 2^19 with
            // 6 threads); below 2^18 with fewer than 8 threads it is slower (1.1 to 1.3 with 2 or 4).
            // The complex FFT inside the real FFT gets TwoPhase from 2^18 only (D38): at 2^16 and
            // 2^17 with 12 threads on a Ryzen 9 3900X the real FFT of 2^17 and 2^18 took 1.4x to 1.9x
            // the time it takes with the table below (DIF4).
            // At 2^23 and 2^24 (D46, Ryzen 9 3900X) 0.37 to 0.68 of the time of SixStep with 2 to 12 threads.
            if (threaded && log_N >= Tuning::TWOPHASE_MIN_LOG && log_N <= Tuning::TWOPHASE_MAX_LOG &&
                (log_N >= 18 || (!realInner && omp_get_max_threads() >= 8)))
                return 8;
            // At 2^15 with several threads DIF8 (D72), which runs on one thread there (its OMP_THRESHOLD is 2^16):
            // on a Ryzen 9 3900X (AVX2 backend) the table's DIT8 took 160 to 168 us with 2 to 24 threads and
            // 165 us with one, DIF8 80 to 89 us (DIF4 91 to 101, SixStep 128 to 169).
            if (threaded && log_N == 15)
                return 3;
            // and with one thread from 2^20 to 2^22 (D43): on a Ryzen 9 3900X (AVX2 backend) it needs
            // 0.79-0.83 of the time of DIF8 at 2^20 and 2^21 and 0.61-0.63 of DIF16 at 2^22: each phase
            // works on child FFTs that fit in the cache, where the table's radix 8 and 16 make one pass
            // over the whole array per step. From 2^17 to 2^19 it is 1.15-1.9 times slower than DIF8.
            if (!threaded && log_N >= SERIAL_TWOPHASE_MIN_LOG && log_N <= SERIAL_TWOPHASE_MAX_LOG)
                return 8;
            // At 2^23 and 2^24 with one thread FourStep (D63, Ryzen 9 3900X): its strided pass does FFTs of 2^10
            // values in a tile of 256 KB and its long FFTs run on contiguous rows in the L2 cache. TwoPhase's
            // strided accesses meet in a few L2 sets on contiguous pages (1.5 to 3.8 times DIF16's time there, D52,
            // D53), and DIF16 (D52) passes over the whole array six times.
            if (!threaded && log_N > SERIAL_TWOPHASE_MAX_LOG && log_N <= Tuning::TWOPHASE_MAX_LOG)
                return 9;
#endif
#ifdef USE_NEON
            (void)realInner;
            return threaded ? NEON_THREADED : ALGORITHM_NEON_SERIAL[log_N];
#else
            return threaded ? ALGORITHM_THREADED[log_N] : ALGORITHM_SERIAL[log_N];
#endif
        }
    }

    namespace
    {
        // Lengths that are not a power of two: TwoPhaseMixed (D40) instead of the mixed radix class
        // with the AVX2 and AVX-512 backends, from 100,000 with 8 or more threads (D49), from 250,000
        // with 4 or more and from 500,000 with 2 or more, if the length splits into two useful factors
        // (OTFFT_TwoPhaseMixed::chooseM). Measured on a Ryzen 9 3900X: below these lengths it was slower
        // than the mixed radix class, which runs on one thread there (D30).
        // With one thread from 2^19 to 2,500,000 (D61): above 2^19 the mixed radix class's array and work
        // array (32 N bytes) no longer fit in a 16 MiB L3, and TwoPhaseMixed, whose factor plans work in
        // the cache, took 0.62 to 0.91 of its time there; 1.15 to 1.8 below, 1.03 to 1.16 from 2,880,000.
        bool useTwoPhaseMixed(int n) noexcept
        {
#if defined(_OPENMP) && (defined(USE_AVX2) || defined(USE_AVX512))
            const int threads = omp_get_max_threads();
            const bool large = (threads >= 8 && n >= 100000) || (threads >= 4 && n >= 250000) || (threads >= 2 && n >= 500000) ||
                               (threads == 1 && n > (1 << 19) && n <= 2500000);
            return large && OTFFT_TwoPhaseMixed::chooseM(n) != 0;
#elif defined(_OPENMP) && defined(USE_NEON)
            // Apple M4 (D83): the mixed radix class runs on one thread below 2^19 (its OMP_THRESHOLD, D30). From there
            // it is as fast as TwoPhaseMixed or faster with 2 threads, and with 3 and 4 threads up to 1,000,000.
            // With one thread TwoPhaseMixed takes 1.2 to 2.1 times as long at every length.
            const int threads = omp_get_max_threads();
            const bool large = threads >= NEON_MANY_THREADS ? n >= 49152
                             : threads >= 3 ? (n >= 30000 && (n < (1 << 19) || n >= 1000000))
                             : threads == 2 && n >= 60000 && n < (1 << 19);
            return large && OTFFT_TwoPhaseMixed::chooseM(n) != 0;
#else
            (void)n;
            return false;
#endif
        }
    }

    // Whether a new plan of the length n (not a power of two) gets TwoPhaseMixed now (D40).
    bool selectedTwoPhaseMixed(int n) noexcept
    {
        return useTwoPhaseMixed(n);
    }

    // The algorithm number (see ALGORITHM_THREADED) that a new plan of length 2^log_N gets now, with the
    // current thread count and tuning; checked by unit_tests/otfft_twophase_test.cpp (D35).
    int selectedAlgorithm(int log_N) noexcept
    {
        return selectAlgorithm(log_N);
    }

    // The same for the complex FFT of length 2^log_N inside a real FFT (RFFT, D38).
    int selectedRealInnerAlgorithm(int log_N) noexcept
    {
        return selectAlgorithm(log_N, true);
    }

    /******************************************************************************
    *  Complex FFT
    ******************************************************************************/

    FFT0::FFT0() noexcept : obj(), N(0), log_N(0) {}

    FFT0::FFT0(int n) : obj(), N(n), log_N(0)
    {
        setup(n);
    }

    FFT0::~FFT0() noexcept
    {
        obj.reset();
    }

    void FFT0::setup(int n, bool realInner, bool oneThread)
    {
        obj.reset();
        for (N = n, log_N = 0; n > 1; n >>= 1) log_N++;
        if (N != (1 << log_N)) log_N = -1;
        try
        {
            // see upstream otfft_gen_setup.h
            if (log_N >= 1 && log_N <= 24)
            {
                switch (selectAlgorithm(log_N, realInner, oneThread))
                {
                case 1: obj = FFT1::instance(); break;
                case 2: obj = FFT2::instance(); break;
                case 3: obj = FFT3::instance(); break;
                case 4: obj = FFT4::instance(); break;
                case 5: obj = FFT5::instance(); break;
                case 6: obj = FFT6::instance(); break;
                case 8: obj = FFT_TWOPHASE::instance(); break;
                case 9: obj = FFT_FOURSTEP::instance(); break;
                default: obj = FFT7::instance(); break;
                }
                obj->setup2(log_N);
            }
            else if (log_N != 0)
            {
                obj = (!oneThread && useTwoPhaseMixed(N)) ? OTFFT_TwoPhaseMixed::instance() : FFT8::instance();
                obj->setup(N);
            }
        }
        catch (...)
        {
            obj.reset();
            throw;
        }
    }

    void FFT0::fwd(complex_vector x, complex_vector y) const noexcept
    {
        if (!obj) return;   // N = 1 (or 0): the DFT of one value is that value
        obj->fwd(x, y);
    }

    void FFT0::fwd0(complex_vector x, complex_vector y) const noexcept
    {
        if (!obj) return;
        obj->fwd0(x, y);
    }

    void FFT0::fwd0From(const complex_t* in, complex_vector x, complex_vector y) const noexcept
    {
        if (!obj) { for (int p = 0; p < N; p++) x[p] = in[p]; return; }
        if (obj->fwd0From(in, x, y)) return;
        // not memcpy: glibc's copies this large bypass the cache, and fwd0 reads x right after
        for (int p = 0; p < N; p++) setpz(x[p], getpz(in[p]));
        obj->fwd0(x, y);
    }

    void FFT0::fwdu(complex_vector x, complex_vector y) const noexcept
    {
        if (!obj) return;
        obj->fwdu(x, y);
    }

    void FFT0::fwdn(complex_vector x, complex_vector y) const noexcept
    {
        fwd(x, y);
    }

    void FFT0::inv(complex_vector x, complex_vector y) const noexcept
    {
        if (!obj) return;
        obj->inv(x, y);
    }

    void FFT0::inv0(complex_vector x, complex_vector y) const noexcept
    {
        inv(x, y);
    }

    void FFT0::invu(complex_vector x, complex_vector y) const noexcept
    {
        if (!obj) return;
        obj->invu(x, y);
    }

    void FFT0::invn(complex_vector x, complex_vector y) const noexcept
    {
        if (!obj) return;
        obj->invn(x, y);
    }

    namespace
    {
        // The mixed radix FFT has butterflies for the factors 2, 3, 4, 5 and 8; any other
        // prime factor k costs O(k) operations per point. Measured on one Intel CPU
        // (docs/benchmarks.md), Bluestein's algorithm is faster from about k = 53 to 79
        // and 2x to 17x faster from k = 127. Lengths with a prime factor above this
        // limit use Bluestein (decision D13).
        const int MAX_DIRECT_PRIME = 100;

        bool hasLargePrimeFactor(int n) noexcept
        {
            if (n < 2) return false;
            for (int d = 2; d <= MAX_DIRECT_PRIME; d++)
            {
                while (n % d == 0) n /= d;
            }
            return n > 1;
        }
    }

    namespace
    {
        // Distance of the work buffer from x, modulo PAGE_BYTES (decision D31). The speed of the
        // transforms depends on it: the same transform takes up to 3.4x longer at the worst distance
        // (0 is among the worst) than at the best; 1728 bytes was within 1.07x of the best for 151
        // lengths on a Ryzen 9 3900X (docs/benchmarks.md).
#ifdef USE_NEON
        // Apple CPUs have pages of 16 KB, and the distance counts modulo 16 KB there (D83): on an Apple M4 1728 took
        // up to 1.34x the time of the best distance, 9920 (8192 + 1728) at most 1.07x.
        constexpr std::uintptr_t WORK_OFFSET_BYTES = 9920;
        constexpr std::uintptr_t PAGE_BYTES = 16384;
#else
        constexpr std::uintptr_t WORK_OFFSET_BYTES = 1728;
        constexpr std::uintptr_t PAGE_BYTES = 4096;
#endif
    }

    // The place in buffer whose distance to x is WORK_OFFSET_BYTES modulo PAGE_BYTES
    int workSize(int n) noexcept { return n + static_cast<int>(PAGE_BYTES / sizeof(complex_t)); }

    complex_t* placeWork(complex_t* buffer, const complex_t* x) noexcept
    {
        const std::uintptr_t want = (reinterpret_cast<std::uintptr_t>(x) + WORK_OFFSET_BYTES) & (PAGE_BYTES - 1);
        const std::uintptr_t have = reinterpret_cast<std::uintptr_t>(buffer) & (PAGE_BYTES - 1);
        // a multiple of 32 bytes keeps the alignment of the work buffer; at most PAGE_BYTES - 32
        const std::uintptr_t shift = ((want - have) & (PAGE_BYTES - 1)) & ~static_cast<std::uintptr_t>(31);
        return reinterpret_cast<complex_t*>(reinterpret_cast<char*>(buffer) + shift);
    }

    complex_t* FFT::workFor(complex_vector x) const noexcept { return placeWork(y, x); }

    FFT::FFT() noexcept : fft(), work(), y(0), bluestein() {}

    FFT::FFT(int n) : fft(), work(), y(0), bluestein()
    {
        setup(n);
    }

    FFT::~FFT()
    {
        work.destroy();
    }

    void FFT::setup(int n)
    {
        if (hasLargePrimeFactor(n))
        {
            bluestein.reset(new Bluestein(n));
            return;
        }
        bluestein.reset();
        fft.setup(n);
        work.setup(workSize(n));   // room to move the buffer, see workFor
        y = &work;
    }

    void FFT::fwd(complex_vector  x) const noexcept
    {
        if (bluestein) return bluestein->fwd(x);
        fft.fwd(x, workFor(x));
    }

    void FFT::fwd0(complex_vector x) const noexcept
    {
        if (bluestein) return bluestein->fwd0(x);
        fft.fwd0(x, workFor(x));
    }

    void FFT::fwdu(complex_vector x) const noexcept
    {
        if (bluestein) return bluestein->fwdu(x);
        fft.fwdu(x, workFor(x));
    }

    void FFT::fwdn(complex_vector x) const noexcept
    {
        if (bluestein) return bluestein->fwdn(x);
        fft.fwdn(x, workFor(x));
    }

    void FFT::inv(complex_vector  x) const noexcept
    {
        if (bluestein) return bluestein->inv(x);
        fft.inv(x, workFor(x));
    }

    void FFT::inv0(complex_vector x) const noexcept
    {
        if (bluestein) return bluestein->inv0(x);
        fft.inv0(x, workFor(x));
    }

    void FFT::invu(complex_vector x) const noexcept
    {
        if (bluestein) return bluestein->invu(x);
        fft.invu(x, workFor(x));
    }

    void FFT::invn(complex_vector x) const noexcept
    {
        if (bluestein) return bluestein->invn(x);
        fft.invn(x, workFor(x));
    }

    /******************************************************************************
    *  Real FFT
    ******************************************************************************/

    RFFT::RFFT() noexcept : N(0), parallelSplit(false), fft(), weight(), U(0), work(), ownWork(false) {}

    RFFT::RFFT(int n) : N(0), parallelSplit(false), fft(), weight(), U(0), work(), ownWork(false)
    {
        setup(n);
    }

    RFFT::~RFFT()
    {
        weight.destroy();
        work.destroy();
    }

    namespace
    {
        // Unaligned two-value load and store, and the swap of the two values, for the serial split of
        // the forward real FFT (D66): the mirrored addresses N/2 - k have the other parity than k.
#ifdef __AVX__
        static inline ymm loadu2(const_complex_vector z) noexcept { return _mm256_loadu_pd(&z->Re); }
        static inline void storeu2(complex_vector z, const ymm v) noexcept { _mm256_storeu_pd(&z->Re, v); }
        static inline ymm swap2(const ymm v) noexcept { return _mm256_permute2f128_pd(v, v, 0x01); }
#else
        static inline ymm loadu2(const_complex_vector z) noexcept { ymm v; v.lo = getpz(z[0]); v.hi = getpz(z[1]); return v; }
        static inline void storeu2(complex_vector z, const ymm v) noexcept { setpz(z[0], v.lo); setpz(z[1], v.hi); }
        static inline ymm swap2(const ymm v) noexcept { ymm r; r.lo = v.hi; r.hi = v.lo; return r; }
#endif

        // The serial split of the forward real FFT (D44): z = y + N/2 holds the inner FFT, k = 1 to N/4 makes
        // y[k], y[N/2-k] and their mirrors y[N-k], y[N/2+k]. Pairs k, k+1 up to N/4 - 1 in 256-bit registers
        // (D66); the rest, where the pair would meet its mirror, one at a time. With SCALE the values are
        // multiplied by scale (exact for the order of the scalar code).
        constexpr int SPLIT_PAIRS_MIN = 64;

        // k = k0 to N/4 of the split, one at a time (the scalar code of D44)
        template <bool SCALE>
        static inline void splitScalar(const int k0, const int N, complex_vector y, const_complex_vector U, const double scale) noexcept
        {
            const int Nh = N/2;
            const int Nq = N/4;
            complex_vector z = y + Nh;
            const xmm rs = cmplx(scale, scale);
            for (int k = k0; k <= Nq; k++) {
                const xmm a = getpz(z[k]);
                const xmm b = cnjpz(getpz(z[Nh-k]));
                const xmm c = mulpz(getpz(U[k]), subpz(a, b));
                xmm lo =       subpz(a, c);
                xmm hi = cnjpz(addpz(b, c));
                if (SCALE) { lo = mulpd(rs, lo); hi = mulpd(rs, hi); }
                setpz(y[k],    lo);
                setpz(y[Nh-k], hi);
                setpz(y[N-k],  cnjpz(lo));
                setpz(y[Nh+k], cnjpz(hi));
            }
        }

        // one pair k, k+1 of the split below
        template <bool SCALE>
        static inline void splitPair(const int k, const int N, complex_vector y, const_complex_vector U, const ymm sc) noexcept
        {
            const int Nh = N/2;
            complex_vector z = y + Nh;
            const ymm a = loadu2(z + k);
            const ymm b = cnjpz2(swap2(loadu2(z + (Nh - k - 1))));
            const ymm c = mulpz2(loadu2(U + k), subpz2(a, b));
            ymm lo =       subpz2(a, c);
            ymm hi = cnjpz2(addpz2(b, c));
            if (SCALE) { lo = mulpd2(sc, lo); hi = mulpd2(sc, hi); }
            storeu2(y + k,            lo);
            storeu2(y + (Nh - k - 1), swap2(hi));
            storeu2(y + (N - k - 1),  cnjpz2(swap2(lo)));
            storeu2(y + (Nh + k),     cnjpz2(hi));
        }

        // Out of line: inlined into the forward functions it made N = 2 to 16 about 2 ns slower (the
        // 256-bit code changed their frame even when the scalar path runs).
#if defined(_MSC_VER)
#define OTFFT_NOINLINE __declspec(noinline)
#else
#define OTFFT_NOINLINE __attribute__((noinline))
#endif
        template <bool SCALE, bool PARALLEL>
        OTFFT_NOINLINE void splitForward(const int N, complex_vector y, const_complex_vector U, const double scale) noexcept
        {
            const int Nh = N/2;
            const int Nq = N/4;
            complex_vector z = y + Nh;
            const int pairs = Nq >= 2 ? (Nq - 1)/2 : 0;
            const ymm sc = cmplx2(scale, scale, scale, scale);
            if (PARALLEL) {
                // the vector is made inside the loop: cl.exe of MSVC (VS 2022 17.x) dies with a stack overflow
                // when a 256-bit variable of the function is used in the OpenMP region (D70)
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < pairs; i++) splitPair<SCALE>(1 + 2*i, N, y, U, cmplx2(scale, scale, scale, scale));
            }
            else {
                for (int i = 0; i < pairs; i++) splitPair<SCALE>(1 + 2*i, N, y, U, sc);
            }
            splitScalar<SCALE>(1 + 2*pairs, N, y, U, scale);
        }

        // The pre-split of the inverse real FFT: z[k] = x[N/2 + k] for k = 0 to N/2 - 1 from x[k] and x[N/2 - k].
        // Pairs k, k+1 in 256-bit registers (D71), the odd one at the end alone. Pair k reads x[N/2-k-1] and
        // x[N/2-k] and writes x[N/2+k] and x[N/2+k+1], so the only value read that is also written is
        // x[N/2] = z[0], by the pair k = 0, which reads it first; the pairs are independent. With SCALE the
        // values are multiplied by scale, as in the scalar code.
        template <bool SCALE>
        static inline void invSplitScalar(const int k0, const int N, complex_vector x, const_complex_vector U, const xmm sc) noexcept
        {
            const int Nh = N/2;
            complex_vector z = x + Nh;
            for (int k = k0; k < Nh; k++) {
                const xmm a = cnjpz(getpz(x[k]));
                const xmm b = subpz(a, getpz(x[Nh-k]));
                const xmm c = mulpz(getpz(U[k]), b);
                xmm r = cnjpz(subpz(a, c));
                if (SCALE) r = mulpd(sc, r);
                setpz(z[k], r);
            }
        }

        template <bool SCALE>
        static inline void invSplitPair(const int k, const int N, complex_vector x, const_complex_vector U, const ymm sc) noexcept
        {
            const int Nh = N/2;
            complex_vector z = x + Nh;
            const ymm a = cnjpz2(loadu2(x + k));
            const ymm b = subpz2(a, swap2(loadu2(x + (Nh - k - 1))));
            const ymm c = mulpz2(loadu2(U + k), b);
            ymm r = cnjpz2(subpz2(a, c));
            if (SCALE) r = mulpd2(sc, r);
            storeu2(z + k, r);
        }

        template <bool SCALE, bool PARALLEL>
        OTFFT_NOINLINE void splitInverse(const int N, complex_vector x, const_complex_vector U, const double scale) noexcept
        {
            const int pairs = N/4;
            const ymm sc = cmplx2(scale, scale, scale, scale);
            if (PARALLEL) {
                // the vector is made inside the loop, as in splitForward: cl.exe of MSVC dies with a stack overflow
                // when a 256-bit variable of the function is used in the OpenMP region (D70)
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < pairs; i++) invSplitPair<SCALE>(2*i, N, x, U, cmplx2(scale, scale, scale, scale));
            }
            else {
                for (int i = 0; i < pairs; i++) invSplitPair<SCALE>(2*i, N, x, U, sc);
            }
            invSplitScalar<SCALE>(2*pairs, N, x, U, cmplx(scale, scale));
        }

        // The result of the inner FFT, z[p] for p = 0 to N/2 - 1, into y as 2p, 2p+1; two values at once (D71)
        template <bool PARALLEL>
        OTFFT_NOINLINE void copyOutput(const int Nh, const_complex_vector z, double_vector y) noexcept
        {
            const int pairs = Nh/2;
            if (PARALLEL) {
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < pairs; i++) storeu2(reinterpret_cast<complex_t*>(y + 4*i), loadu2(z + 2*i));
            }
            else {
                for (int i = 0; i < pairs; i++) storeu2(reinterpret_cast<complex_t*>(y + 4*i), loadu2(z + 2*i));
            }
            if (Nh & 1) setpz(y + 2*(Nh-1), getpz(z[Nh-1]));
        }
    }

    // Whether a real FFT plan of length n made now gives its inner complex FFT a work buffer of its own (D90);
    // checked by unit_tests/otfft_placement_test.cpp. Without one, data and work area are the two halves of
    // the spectrum array, 8n bytes apart: if that is a multiple of PAGE_BYTES it is the slow distance 0 of
    // D83. Below 2^14 the old layout wins (less memory in the L1 cache), and at 2^20 with more than 2 threads
    // (measured with 4, 8 and 10). For a power of two with several threads the inner FFT is the TwoPhase of D92,
    // which is as fast or faster without it (0.87 to 1.01 of the time with 2, 4 and 10 threads).
    bool realOwnWork(int n) noexcept
    {
#ifdef USE_NEON
        if (n < (1 << 14) || n % static_cast<int>(PAGE_BYTES / 8) != 0) return false;
#ifdef _OPENMP
        const int threads = omp_get_max_threads();
        if (threads > 1 && n >= (2 << THREADED_MIN_LOG) && (n & (n - 1)) == 0) return false;
        if (n >= (1 << 20) && threads > 2) return false;
#endif
        return true;
#else
        (void)n;
        return false;
#endif
    }

    complex_t* RFFT::innerWork(complex_vector s) const noexcept
    {
        return ownWork ? placeWork(&work, s + N/2) : static_cast<complex_t*>(s);
    }

    void RFFT::setup(int n)
    {
        assert(n <= 1 || (n & 1) == 0);
        int log_N;
        N = n;
        for (log_N = 0; n > 1; n >>= 1) log_N++;
        fft.setup(N/2, true);
        ownWork = realOwnWork(N);
        if (ownWork) work.setup(workSize(N/2));
        else work.destroy();
        // The forward functions use the decimation in time with one thread at 2^20 to 2^22 (D50); the
        // inverse ones keep the inner FFT and the split below.
        dit.reset();
        if (RealDIT::selected(N)) dit.reset(new RealDIT(N));
        // The split of the forward functions runs on all threads from OMP_THRESHOLD, and below it when
        // the inner FFT is TwoPhase on several threads (D44): its output and work buffer are then
        // spread over the caches of all cores, and one thread fetching them was 1.15-1.4x slower.
        parallelSplit = N >= OMP_THRESHOLD;
#ifdef _OPENMP
        if (!parallelSplit && N == (1 << log_N) && log_N >= 2 && log_N <= 25 &&
            omp_get_max_threads() > 1 && selectAlgorithm(log_N - 1, true) == 8)
            parallelSplit = true;
        // the same for the other lengths when the inner FFT is TwoPhaseMixed (D40, D47)
        if (!parallelSplit && N != (1 << log_N) && N >= 4 && omp_get_max_threads() > 1 && useTwoPhaseMixed(N/2))
            parallelSplit = true;
#endif
        weight.setup(N+1); U = &weight;
        const double theta0 = 2*M_PI/N;
        const int Nh = N/2;
        const int Nq = N/4;
        const int Ne = N/8;
        const int Nd = N - Nq;
        if (N < 1) {}
        else if (N != (1 << log_N)) for (int p = 0; p <= Nh; p++) {
            const double theta = p * theta0;
            const double c =  cos(theta);
            const double s = -sin(theta);
            U[p]    = complex_t(1 - s,  c)/2;
            U[N-p]  = complex_t(1 + s,  c)/2;
        }
        else if (N == 1) { U[0] = U[1] = complex_t(1, 1)/2; }
        else if (N == 2) {
            U[0] = U[2] = complex_t(1,  1)/2;
            U[1]        = complex_t(1, -1)/2;
        }
        else if (N == 4) {
            U[0] = complex_t(1 + 0,  1)/2;
            U[1] = complex_t(1 + 1,  0)/2;
            U[2] = complex_t(1 + 0, -1)/2;
            U[3] = complex_t(1 - 1,  0)/2;
            U[4] = complex_t(1 + 0,  1)/2;
        }
        else if (N < OMP_THRESHOLD_W) for (int p = 0; p <= Ne; p++) {
            const double theta = p * theta0;
            const double c =  cos(theta);
            const double s = -sin(theta);
            U[p]    = complex_t(1 - s,  c)/2;
            U[Nq-p] = complex_t(1 + c, -s)/2;
            U[Nq+p] = complex_t(1 + c,  s)/2;
            U[Nh-p] = complex_t(1 - s, -c)/2;
            U[Nh+p] = complex_t(1 + s, -c)/2;
            U[Nd-p] = complex_t(1 - c,  s)/2;
            U[Nd+p] = complex_t(1 - c, -s)/2;
            U[N-p]  = complex_t(1 + s,  c)/2;
        }
        else
        #pragma omp parallel for schedule(static)
            for (int p = 0; p <= Ne; p++) {
                const double theta = p * theta0;
                const double c =  cos(theta);
                const double s = -sin(theta);
                U[p]    = complex_t(1 - s,  c)/2;
                U[Nq-p] = complex_t(1 + c, -s)/2;
                U[Nq+p] = complex_t(1 + c,  s)/2;
                U[Nh-p] = complex_t(1 - s, -c)/2;
                U[Nh+p] = complex_t(1 + s, -c)/2;
                U[Nd-p] = complex_t(1 - c,  s)/2;
                U[Nd+p] = complex_t(1 - c, -s)/2;
                U[N-p]  = complex_t(1 + s,  c)/2;
            }
    }

    constexpr int RFFT_FROM_MIN = 32;

    // z = FFT of x read as N/2 complex values; y is the work buffer. The inner FFT reads x itself if it
    // can, which saves the copy into z: TwoPhase and TwoPhaseMixed from OMP_THRESHOLD or with a threaded
    // split (D45, D48), FourStep (D63), and the serial DIF4, DIF8, DIF16 and mixed radix classes below
    // FWD0_FROM_MAX (D67). Otherwise fwd0From copies x into z and runs fwd0.
    // x read as Nh complex values into z. Out of line and without interprocedural analysis (GCC's noipa):
    // where the compiler knows that Nh is below 16 it turns the loop into rep movsq, whose start costs more
    // than the whole real FFT of N = 2 to 16 (10 ns against 6 ns at N = 2); here it calls memcpy.
#if defined(__GNUC__) && !defined(__clang__)
#define OTFFT_NOIPA __attribute__((noipa))
#else
#define OTFFT_NOIPA OTFFT_NOINLINE
#endif
    OTFFT_NOIPA static void copyInput(const_double_vector x, complex_vector z, int Nh) noexcept
    {
        for (int p = 0; p < Nh; p++) setpz(z[p], getpz(x + 2*p));
    }

    // The same for the result of the inverse below 64 (D71): with N < 64 known at the call, GCC made the copy
    // an inline rep movsq, 3 to 6 ns slower at N = 2 to 32 than the memcpy call it makes here.
    OTFFT_NOIPA static void copyOutputSmall(const_complex_vector z, double_vector y, int Nh) noexcept
    {
        for (int p = 0; p < Nh; p++) setpz(y + 2*p, getpz(z[p]));
    }

    void RFFT::inner(const_double_vector x, complex_vector z, complex_vector y) const noexcept
    {
        // below 32 no class reads x itself except DIF4 at 16, and the call into fwd0From costs more than the
        // copy saves (A/B: real 8 1.12-1.14x, DCT 16 1.21x)
        if (N >= RFFT_FROM_MIN) {
            fft.fwd0From(reinterpret_cast<const complex_t*>(x), z, y);
            return;
        }
        copyInput(x, z, N/2);
        fft.fwd0(z, y);
    }

    void RFFT::fwd(const_double_vector x, complex_vector y) const noexcept
    {
        if (N < 1) return;
        else if (N == 1) { y[0] = x[0]; return; }
        if (dit) { dit->fwd(x, y, 1.0/N); return; }
        const xmm rN = cmplx(1.0/N, 1.0/N);
        const int Nh = N/2;
        const int Nq = N/4;
        complex_vector z = y + Nh;
        inner(x, z, innerWork(y));
        y[0] = (z[0].Re + z[0].Im) / N;
        z[0] = (z[0].Re - z[0].Im) / N;
        // The split writes the mirrored half too (D44): y[N-k] and y[Nh+k] are z[Nh-k] and z[k], which this
        // step has just read and no other step reads, so there is no separate pass over y.
        if (!parallelSplit) {
            // below 64 the call into the 256-bit split costs more than it saves (N = 4 to 32: 1.1x to 1.25x)
            if (N < SPLIT_PAIRS_MIN) splitScalar<true>(1, N, y, U, 1.0/N);
            else splitForward<true, false>(N, y, U, 1.0/N);
        }
        else {
            splitForward<true, true>(N, y, U, 1.0/N);
        }
    }

    void RFFT::fwd0(const_double_vector x, complex_vector y) const noexcept
    {
        if (N < 1) return;
        else if (N == 1) { y[0] = x[0]; return; }
        if (dit) { dit->fwd(x, y, 1.0); return; }
        const int Nh = N/2;
        const int Nq = N/4;
        complex_vector z = y + Nh;
        inner(x, z, innerWork(y));
        y[0] = z[0].Re + z[0].Im;
        z[0] = z[0].Re - z[0].Im;
        // The split writes the mirrored half too (D44): y[N-k] and y[Nh+k] are z[Nh-k] and z[k], which this
        // step has just read and no other step reads, so there is no separate pass over y.
        if (!parallelSplit) {
            // below 64 the call into the 256-bit split costs more than it saves (N = 4 to 32: 1.1x to 1.25x)
            if (N < SPLIT_PAIRS_MIN) splitScalar<false>(1, N, y, U, 1.0);
            else splitForward<false, false>(N, y, U, 1.0);
        }
        else {
            splitForward<false, true>(N, y, U, 1.0);
        }
    }

    void RFFT::fwdu(const_double_vector x, complex_vector y) const noexcept
    {
        if (N < 1) return;
        else if (N == 1) { y[0] = x[0]; return; }
        if (dit) { dit->fwd(x, y, 1.0/sqrt(double(N))); return; }
        const double sN = sqrt(double(N));
        const xmm rsN = cmplx(1.0/sN, 1.0/sN);
        const int Nh = N/2;
        const int Nq = N/4;
        complex_vector z = y + Nh;
        inner(x, z, innerWork(y));
        y[0] = (z[0].Re + z[0].Im) / sN;
        z[0] = (z[0].Re - z[0].Im) / sN;
        // The split writes the mirrored half too (D44): y[N-k] and y[Nh+k] are z[Nh-k] and z[k], which this
        // step has just read and no other step reads, so there is no separate pass over y.
        if (!parallelSplit) {
            // below 64 the call into the 256-bit split costs more than it saves (N = 4 to 32: 1.1x to 1.25x)
            if (N < SPLIT_PAIRS_MIN) splitScalar<true>(1, N, y, U, 1.0/sN);
            else splitForward<true, false>(N, y, U, 1.0/sN);
        }
        else {
            splitForward<true, true>(N, y, U, 1.0/sN);
        }
    }

    void RFFT::fwdn(const_double_vector x, complex_vector y) const noexcept
    {
        fwd(x, y);
    }

    void RFFT::inv(complex_vector x, double_vector y) const noexcept
    {
        if (N < 1) return;
        else if (N == 1) { y[0] = x[0].Re; return; }
        const int Nh = N/2;
        complex_vector z = x + Nh;
        if (N < OMP_THRESHOLD) {
            // below 64 the scalar code, as in the forward split (D66, D71)
            if (N < SPLIT_PAIRS_MIN) {
                invSplitScalar<true>(0, N, x, U, cmplx(2.0, 2.0));
                fft.inv0(z, innerWork(x));
                copyOutputSmall(z, y, Nh);
            }
            else {
                splitInverse<true, false>(N, x, U, 2.0);
                fft.inv0(z, innerWork(x));
                copyOutput<false>(Nh, z, y);
            }
        }
        else {
            splitInverse<true, true>(N, x, U, 2.0);
            fft.inv0(z, innerWork(x));
            copyOutput<true>(Nh, z, y);
        }
    }

    void RFFT::inv0(complex_vector x, double_vector y) const noexcept
    {
        inv(x, y);
    }

    void RFFT::invu(complex_vector x, double_vector y) const noexcept
    {
        if (N < 1) return;
        else if (N == 1) { y[0] = x[0].Re; return; }
        const double s2dsN = 2.0/sqrt(N);
        const int Nh = N/2;
        complex_vector z = x + Nh;
        if (N < OMP_THRESHOLD) {
            // below 64 the scalar code, as in the forward split (D66, D71)
            if (N < SPLIT_PAIRS_MIN) {
                invSplitScalar<true>(0, N, x, U, cmplx(s2dsN, s2dsN));
                fft.inv0(z, innerWork(x));
                copyOutputSmall(z, y, Nh);
            }
            else {
                splitInverse<true, false>(N, x, U, s2dsN);
                fft.inv0(z, innerWork(x));
                copyOutput<false>(Nh, z, y);
            }
        }
        else {
            splitInverse<true, true>(N, x, U, s2dsN);
            fft.inv0(z, innerWork(x));
            copyOutput<true>(Nh, z, y);
        }
    }

    void RFFT::invn(complex_vector x, double_vector y) const noexcept
    {
        if (N < 1) return;
        else if (N == 1) { y[0] = x[0].Re; return; }
        const int Nh = N/2;
        complex_vector z = x + Nh;
        if (N < OMP_THRESHOLD) {
            // below 64 the scalar code, as in the forward split (D66, D71)
            if (N < SPLIT_PAIRS_MIN) {
                invSplitScalar<false>(0, N, x, U, cmplx(1.0, 1.0));
                fft.invn(z, innerWork(x));
                copyOutputSmall(z, y, Nh);
            }
            else {
                splitInverse<false, false>(N, x, U, 1.0);
                fft.invn(z, innerWork(x));
                copyOutput<false>(Nh, z, y);
            }
        }
        else {
            splitInverse<false, true>(N, x, U, 1.0);
            fft.invn(z, innerWork(x));
            copyOutput<true>(Nh, z, y);
        }
    }

    /******************************************************************************
    *  DCT-II
    ******************************************************************************/

    DCT0::DCT0() noexcept : N(0), rfft(), weight(), V(0) {}

    DCT0::DCT0(int n) : N(0), rfft(), weight(), V(0)
    {
        setup(n);
    }

    DCT0::~DCT0()
    {
        weight.destroy();
    }

    void DCT0::setup(int n)
    {
        assert(n <= 1 || (n & 1) == 0);
        N = n;
        rfft.setup(N);
        weight.setup(N+1); V = &weight;
        const double theta0 = M_PI/(2*N);
        const int Nh = N/2;
        if (N < 2) {}
        else if (N < OMP_THRESHOLD_W) for (int p = 0; p <= Nh; p++) {
            const double theta = p * theta0;
            const double c = cos(theta);
            const double s = sin(theta);
            V[p]    = complex_t(c, s);
            V[N-p]  = complex_t(s, c);
        }
        else
        #pragma omp parallel for schedule(static)
        for (int p = 0; p <= Nh; p++) {
            const double theta = p * theta0;
            const double c = cos(theta);
            const double s = sin(theta);
            V[p]    = complex_t(c, s);
            V[N-p]  = complex_t(s, c);
        }
    }

    void DCT0::fwd(double_vector x, double_vector y, complex_vector z) const noexcept
    {
        if (N < 2) return;
        const int Nh = N/2;
        if (N < OMP_THRESHOLD) {
            for (int p = 0; p < Nh; p++) {
                y[p]     = x[2*p+0];
                y[N-p-1] = x[2*p+1];
            }
        }
        else {
            #pragma omp parallel for schedule(static)
            for (int p = 0; p < Nh; p++) {
                y[p]     = x[2*p+0];
                y[N-p-1] = x[2*p+1];
            }
        }
        rfft.fwd(y, z);
        if (N < OMP_THRESHOLD) {
            //for (int k = 0; k < N; k++)
            //    x[k] = V[k].Re*z[k].Re + V[k].Im*z[k].Im;
            for (int k = 0; k < N; k += 2) {
                const xmm a = mulpd(getpz(V[k+0]), getpz(z[k+0]));
                const xmm b = mulpd(getpz(V[k+1]), getpz(z[k+1]));
                setpz(x+k, haddpz(a, b));
            }
        }
        else {
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < N; k += 2) {
                const xmm a = mulpd(getpz(V[k+0]), getpz(z[k+0]));
                const xmm b = mulpd(getpz(V[k+1]), getpz(z[k+1]));
                setpz(x+k, haddpz(a, b));
            }
        }
    }

    void DCT0::fwd0(double_vector x, double_vector y, complex_vector z) const noexcept
    {
        if (N < 2) return;
        const int Nh = N/2;
        if (N < OMP_THRESHOLD) {
            for (int p = 0; p < Nh; p++) {
                y[p]     = x[2*p+0];
                y[N-p-1] = x[2*p+1];
            }
        }
        else {
            #pragma omp parallel for schedule(static)
            for (int p = 0; p < Nh; p++) {
                y[p]     = x[2*p+0];
                y[N-p-1] = x[2*p+1];
            }
        }
        rfft.fwd0(y, z);
        if (N < OMP_THRESHOLD) {
            for (int k = 0; k < N; k += 2) {
                const xmm a = mulpd(getpz(V[k+0]), getpz(z[k+0]));
                const xmm b = mulpd(getpz(V[k+1]), getpz(z[k+1]));
                setpz(x+k, haddpz(a, b));
            }
        }
        else {
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < N; k += 2) {
                const xmm a = mulpd(getpz(V[k+0]), getpz(z[k+0]));
                const xmm b = mulpd(getpz(V[k+1]), getpz(z[k+1]));
                setpz(x+k, haddpz(a, b));
            }
        }
    }

    void DCT0::fwdn(double_vector x, double_vector y, complex_vector z) const noexcept
    {
        fwd(x, y, z);
    }

    void DCT0::inv(double_vector x, double_vector y, complex_vector z) const noexcept
    {
        if (N < 2) return;
        const int Nh = N/2;
        z[0] = x[0];
        if (N < OMP_THRESHOLD) {
            for (int k = 1; k < N; k++) z[k] = V[k]*complex_t(x[k], -x[N-k]);
        }
        else {
            #pragma omp parallel for schedule(static)
            for (int k = 1; k < N; k++) z[k] = V[k]*complex_t(x[k], -x[N-k]);
        }
        rfft.inv(z, y);
        if (N < OMP_THRESHOLD) {
            for (int p = 0; p < Nh; p++) {
                x[2*p+0] = y[p];
                x[2*p+1] = y[N-p-1];
            }
        }
        else {
            #pragma omp parallel for schedule(static)
            for (int p = 0; p < Nh; p++) {
                x[2*p+0] = y[p];
                x[2*p+1] = y[N-p-1];
            }
        }
    }

    void DCT0::inv0(double_vector x, double_vector y, complex_vector z) const noexcept
    {
        inv(x, y, z);
    }

    void DCT0::invn(double_vector x, double_vector y, complex_vector z) const noexcept
    {
        if (N < 2) return;
        const int Nh = N/2;
        z[0] = x[0];
        if (N < OMP_THRESHOLD) {
            for (int k = 1; k < N; k++) z[k] = V[k]*complex_t(x[k], -x[N-k]);
        }
        else {
            #pragma omp parallel for schedule(static)
            for (int k = 1; k < N; k++) z[k] = V[k]*complex_t(x[k], -x[N-k]);
        }
        rfft.invn(z, y);
        if (N < OMP_THRESHOLD) {
            for (int p = 0; p < Nh; p++) {
                x[2*p+0] = y[p];
                x[2*p+1] = y[N-p-1];
            }
        }
        else {
            #pragma omp parallel for schedule(static)
            for (int p = 0; p < Nh; p++) {
                x[2*p+0] = y[p];
                x[2*p+1] = y[N-p-1];
            }
        }
    }

    DCT::DCT() noexcept : N(0), dct(), work1(), work2(), y(0), z(0) {}

    DCT::DCT(int n) : N(0), dct(), work1(), work2(), y(0), z(0)
    {
        setup(n);
    }

    DCT::~DCT()
    {
        work1.destroy();
        work2.destroy();
    }

    void DCT::setup(int n)
    {
        N = n;
        dct.setup(N);
        work1.setup(N); y = &work1;
        work2.setup(N); z = &work2;
    }

    void DCT::fwd(double_vector  x) const noexcept
    {
        dct.fwd(x, y, z);
    }

    void DCT::fwd0(double_vector x) const noexcept
    {
        dct.fwd0(x, y, z);
    }

    void DCT::fwdn(double_vector x) const noexcept
    {
        dct.fwdn(x, y, z);
    }

    void DCT::inv(double_vector  x) const noexcept
    {
        dct.inv(x, y, z);
    }

    void DCT::inv0(double_vector x) const noexcept
    {
        dct.inv0(x, y, z);
    }

    void DCT::invn(double_vector x) const noexcept
    {
        dct.invn(x, y, z);
    }

    /******************************************************************************
    *  Bluestein's FFT
    ******************************************************************************/

    Bluestein::Bluestein() noexcept : N(0), L(0), fft(), work1(), kernel(), chirp(), a(0), B(0), c(0) {}

    Bluestein::Bluestein(int n) : N(0), L(0), fft(), work1(), kernel(), chirp(), a(0), B(0), c(0)
    {
        setup(n);
    }

    Bluestein::~Bluestein()
    {
        work1.destroy();
        kernel.destroy();
        chirp.destroy();
    }

    // The length L >= m of the convolution (D42). Candidates: the next power of two, and the smallest
    // 2^a 3^b 5^c >= m with b <= 3 and c <= 2 (the mixed radix code takes 3.0 to 3.8 ns per value for
    // these on a Ryzen 9 3900X, about as much as the power-of-two code with one thread, which is
    // slower per value from 2^18). The power-of-two code uses threads from about 2^15 and the mixed
    // radix code only from 2^19 (D30), so with 4 or more threads the power of two is kept from 2^19,
    // and at 2^18 unless the other candidate is at most 3/4 of it.
    int Bluestein::paddedLength(const int m) noexcept
    {
        int pow2 = 1;
        while (pow2 < m) pow2 *= 2;
        long long best = pow2;
        for (int b = 0, f3 = 1; b <= 3; b++, f3 *= 3)
            for (int c = 0, f5 = 1; c <= 2; c++, f5 *= 5) {
                long long v = static_cast<long long>(f3) * f5;
                while (v < m) v *= 2;
                if (v < best) best = v;
            }
        int threads = 1;
#ifdef _OPENMP
        threads = omp_get_max_threads();
#endif
        if (threads >= 4 && (pow2 >= (1 << 19) || (pow2 == (1 << 18) && 4 * best > 3LL * pow2))) return pow2;
        return static_cast<int>(best);
    }

    // for unit_tests/otfft_bluestein_test.cpp (D42)
    int bluesteinPaddedLength(int m) noexcept
    {
        return Bluestein::paddedLength(m);
    }

    // X[k] = conj(c[k]) * sum_p (x[p] c[p]) conj(c[k-p]) with c[p] = W_2N^(p^2) for the forward
    // transform (conjugates swapped for the inverse): a convolution of length L >= 2N-1. The kernel
    // conj(c[|p|]) does not depend on x, so its spectrum is made once here, scaled by 1/L; each call
    // does two FFTs of length L instead of three (D41).
    void Bluestein::setup(int n)
    {
        if (n < 1) return;
        N = n;
        const int N2 = 2*N;
        L = paddedLength(N2 - 1);
        fft.setup(L);
        work1.setup(L); a = &work1;
        kernel.setup(L); B = &kernel;
        chirp.setup(N); c = &chirp;
        const double theta0 = M_PI/N;
        // the same values as W_2N^pp = (cos(pp*pi/N), -sin(pp*pi/N)) of the table before D41
        if (N < OMP_THRESHOLD_W) for (int p = 0; p < N; p++) {
            const int pp = static_cast<int>(static_cast<int64_t>(p)*p % N2);
            c[p] = complex_t(cos(pp*theta0), -sin(pp*theta0));
        }
        else
        #pragma omp parallel for schedule(static)
        for (int p = 0; p < N; p++) {
            const int pp = static_cast<int>(static_cast<int64_t>(p)*p % N2);
            c[p] = complex_t(cos(pp*theta0), -sin(pp*theta0));
        }
        const double rL = 1.0/L;
        for (int p = 0; p < L; p++) B[p] = 0;
        for (int p = 0; p < N; p++) {
            const complex_t v(c[p].Re*rL, -c[p].Im*rL);
            B[p] = v;
            if (p > 0) B[L-p] = v;
        }
        fft.fwd0(B);
    }

    void Bluestein::transform(complex_vector x, const bool inverse, const double scale) const noexcept
    {
        if (N < 2) return;
        const xmm s = cmplx(scale, scale);
        if (N < OMP_THRESHOLD) {
            if (inverse) for (int p = 0; p < N; p++) setpz(a[p], mulpz(getpz(x[p]), cnjpz(getpz(c[p]))));
            else         for (int p = 0; p < N; p++) setpz(a[p], mulpz(getpz(x[p]), getpz(c[p])));
            for (int p = N; p < L; p++) a[p] = 0;
            fft.fwd0(a);
            if (inverse) for (int k = 0; k < L; k++) setpz(a[k], mulpz(getpz(a[k]), cnjpz(getpz(B[k == 0 ? 0 : L-k]))));
            else         for (int k = 0; k < L; k++) setpz(a[k], mulpz(getpz(a[k]), getpz(B[k])));
            fft.inv0(a);
            if (inverse) for (int p = 0; p < N; p++) setpz(x[p], mulpd(s, mulpz(getpz(a[p]), cnjpz(getpz(c[p])))));
            else         for (int p = 0; p < N; p++) setpz(x[p], mulpd(s, mulpz(getpz(a[p]), getpz(c[p]))));
        }
        else {
            #pragma omp parallel
            {
                #pragma omp for schedule(static)
                for (int p = 0; p < N; p++)
                    setpz(a[p], mulpz(getpz(x[p]), inverse ? cnjpz(getpz(c[p])) : getpz(c[p])));
                #pragma omp for schedule(static)
                for (int p = N; p < L; p++) a[p] = 0;
            }
            fft.fwd0(a);
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < L; k++)
                setpz(a[k], mulpz(getpz(a[k]), inverse ? cnjpz(getpz(B[k == 0 ? 0 : L-k])) : getpz(B[k])));
            fft.inv0(a);
            #pragma omp parallel for schedule(static)
            for (int p = 0; p < N; p++)
                setpz(x[p], mulpd(s, mulpz(getpz(a[p]), inverse ? cnjpz(getpz(c[p])) : getpz(c[p]))));
        }
    }

    void Bluestein::fwd(complex_vector x) const noexcept  { transform(x, false, 1.0/N); }
    void Bluestein::fwd0(complex_vector x) const noexcept { transform(x, false, 1.0); }
    void Bluestein::fwdu(complex_vector x) const noexcept { transform(x, false, sqrt(1.0/N)); }
    void Bluestein::fwdn(complex_vector x) const noexcept { fwd(x); }
    void Bluestein::inv(complex_vector x) const noexcept  { transform(x, true, 1.0); }
    void Bluestein::inv0(complex_vector x) const noexcept { inv(x); }
    void Bluestein::invu(complex_vector x) const noexcept { transform(x, true, sqrt(1.0/N)); }
    void Bluestein::invn(complex_vector x) const noexcept { transform(x, true, 1.0/N); }

    void unique_ptr_deleter(ComplexFFT *raw_pointer)
    {
        delete raw_pointer;
    }

    void unique_ptr_deleter(RealFFT *raw_pointer)
    {
        delete raw_pointer;
    }

    void unique_ptr_deleter(RealDCT *raw_pointer)
    {
        delete raw_pointer;
    }

    namespace Factory
    {
        ComplexFFT* createComplexFFT(int n)
        {
            return new FFT(n);
        }

        RealFFT* createRealFFT(int n)
        {
            return new RFFT(n);
        }

        RealDCT* createDCT(int n)
        {
            return new DCT(n);
        }

        ComplexFFT* createBluesteinFFT(int n)
        {
            return new Bluestein(n);
        }
    }
}
