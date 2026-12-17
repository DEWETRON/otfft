// The TwoPhase algorithm (roadmap R1.x, decision D35, spec CPX-20 to CPX-22): a threaded complex
// FFT in two parallel phases for the lengths 2^16 to 2^22, built from the kernels of the DIF8
// class. The table of createComplexFFT does not select it unless a tuning file or the built-in
// table says so, so these tests call the class of each backend directly. The strips of each phase
// are split over the threads with a static schedule, so 3 and 8 threads give an uneven split.
#include "otfft_class_check.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>

// the algorithm a new plan of length 2^log_N gets with the current thread count (src/otfft_algo.cpp)
#ifdef OTFFT_WITH_SSE2
namespace OTFFT_SSE2 { int selectedAlgorithm(int log_N) noexcept; }
#endif
#ifdef OTFFT_WITH_NEON
namespace OTFFT_NEON { int selectedAlgorithm(int log_N) noexcept; int selectedRealInnerAlgorithm(int log_N) noexcept; }
#endif
#ifdef OTFFT_WITH_AVX
namespace OTFFT_AVX { int selectedAlgorithm(int log_N) noexcept; }
#endif
#ifdef OTFFT_WITH_AVX2
namespace OTFFT_AVX2 { int selectedAlgorithm(int log_N) noexcept; int selectedRealInnerAlgorithm(int log_N) noexcept; }
#endif

// the strip width C a TwoPhase plan of 2^log_n made now gets (src/otfft_algo_twophase.cpp, D56)
#ifdef OTFFT_WITH_SSE2
namespace OTFFT_SSE2 { namespace OTFFT_TwoPhase { int stripWidth(int log_n) noexcept; bool streamsStores(int log_n) noexcept; } }
#endif
#ifdef OTFFT_WITH_NEON
// its own class (src/otfft_algo_twophase_neon.cpp, D92): threadLimit is the most threads a plan made now uses
namespace OTFFT_NEON { namespace OTFFT_TwoPhase { int stripWidth(int log_n) noexcept; int threadLimit(int log_n) noexcept; } }
#endif
#ifdef OTFFT_WITH_AVX
namespace OTFFT_AVX { namespace OTFFT_TwoPhase { int stripWidth(int log_n) noexcept; bool streamsStores(int log_n) noexcept; } }
#endif
#ifdef OTFFT_WITH_AVX2
namespace OTFFT_AVX2 { namespace OTFFT_TwoPhase { int stripWidth(int log_n) noexcept; bool streamsStores(int log_n) noexcept; } }
#endif
#ifdef OTFFT_WITH_AVX512
namespace OTFFT_AVX512 { namespace OTFFT_TwoPhase { int stripWidth(int log_n) noexcept; bool streamsStores(int log_n) noexcept; } }
#endif

#ifdef OTFFT_WITH_AVX512
namespace OTFFT_AVX512
{
    int selectedAlgorithm(int log_N) noexcept;
    int selectedRealInnerAlgorithm(int log_N) noexcept;
#include "otfft_if.h"
    namespace OTFFT_AVXDIF8  { extern std::unique_ptr<FFT_IF> instance(); }
    namespace OTFFT_TwoPhase { extern std::unique_ptr<FFT_IF> instance(); }
    namespace OTFFT_FourStep { extern std::unique_ptr<FFT_IF> instance(); }
}
#endif

namespace
{
    using OTFFT::complex_t;
    using OTFFT::complex_vector;
    using OTFFT::simd_array;
    using OTFFT::test::checkClassLengths;
    using OTFFT::test::ClassTestThreads;

    // three bins against the direct sum, all six functions (otfft_class_check.h)
    void checkBinsAllBackends(int min_log, int max_log)
    {
#ifdef OTFFT_WITH_SSE2
        checkClassLengths("OTFFT_SSE2 TwoPhase", OTFFT_SSE2::OTFFT_TwoPhase::instance, min_log, max_log);
#endif
#ifdef OTFFT_WITH_NEON
        checkClassLengths("OTFFT_NEON TwoPhase", OTFFT_NEON::OTFFT_TwoPhase::instance, min_log, max_log);
#endif
#ifdef OTFFT_WITH_AVX
        checkClassLengths("OTFFT_AVX TwoPhase", OTFFT_AVX::OTFFT_TwoPhase::instance, min_log, max_log);
#endif
#ifdef OTFFT_WITH_AVX2
        checkClassLengths("OTFFT_AVX2 TwoPhase", OTFFT_AVX2::OTFFT_TwoPhase::instance, min_log, max_log);
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512())
        {
            checkClassLengths("OTFFT_AVX512 TwoPhase", OTFFT_AVX512::OTFFT_TwoPhase::instance, min_log, max_log);
        }
#endif
    }

    std::vector<complex_t> randomSignal(int n)
    {
        std::mt19937_64 rng(1234 + n);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        std::vector<complex_t> v(static_cast<std::size_t>(n));
        for (auto& c : v)
        {
            c = complex_t(dist(rng), dist(rng));
        }
        return v;
    }

    // Every value of the output of the TwoPhase class against the DIF8 class (the table of the
    // library uses it, and the bins check above ties it to the direct sum): the relative error
    // in the 2-norm of the whole array.
    template <class Make2, class Make8>
    void compareWholeArrays(const char* name, Make2 makeTwoPhase, Make8 makeDif8, int log_n)
    {
        CAPTURE(name);
        CAPTURE(log_n);
        const int n = 1 << log_n;
        auto two = makeTwoPhase();
        auto ref = makeDif8();
        two->setup(n);
        ref->setup(n);
        const std::vector<complex_t> in = randomSignal(n);

        typedef typename decltype(two)::element_type F;
        typedef void (F::*Function)(complex_vector, complex_vector) const;
        const Function funcs[6] = {&F::fwd, &F::fwd0, &F::fwdu, &F::inv, &F::invu, &F::invn};
        const char* const names[6] = {"fwd", "fwd0", "fwdu", "inv", "invu", "invn"};
        for (int f = 0; f < 6; ++f)
        {
            CAPTURE(names[f]);
            std::vector<complex_t> a = in;
            std::vector<complex_t> b = in;
            simd_array<complex_t> w1(n);
            simd_array<complex_t> w2(n);
            ((*two).*funcs[f])(complex_vector{a.data()}, complex_vector{&w1});
            ((*ref).*funcs[f])(complex_vector{b.data()}, complex_vector{&w2});
            double num = 0;
            double den = 0;
            for (int i = 0; i < n; ++i)
            {
                const double dr = a[static_cast<std::size_t>(i)].Re - b[static_cast<std::size_t>(i)].Re;
                const double di = a[static_cast<std::size_t>(i)].Im - b[static_cast<std::size_t>(i)].Im;
                num += dr * dr + di * di;
                den += b[static_cast<std::size_t>(i)].Re * b[static_cast<std::size_t>(i)].Re +
                       b[static_cast<std::size_t>(i)].Im * b[static_cast<std::size_t>(i)].Im;
            }
            CHECK_SMALL(std::sqrt(num / den), 1e-13);
        }
    }

    // 64-byte aligned arrays (the non-temporal stores of D58 need them; std::vector gives 16 bytes)
    struct Aligned64
    {
        complex_t* p;
        explicit Aligned64(int n) : p(static_cast<complex_t*>(OTFFT::test::aligned64Malloc(static_cast<std::size_t>(n) * sizeof(complex_t))))
        {
            if (!p) throw std::bad_alloc();
        }
        ~Aligned64() { OTFFT::test::aligned64Free(p); }
        Aligned64(const Aligned64&) = delete;
        Aligned64& operator=(const Aligned64&) = delete;
    };

    // as compareWholeArrays, but the TwoPhase class gets 64-byte aligned input and work arrays, so a plan made with
    // one thread from 2^20 takes the path with non-temporal stores (D58); fwd0From is checked against fwd0 too
    template <class Make2, class Make8>
    void compareWholeArraysAligned(const char* name, Make2 makeTwoPhase, Make8 makeDif8, int log_n)
    {
        CAPTURE(name);
        CAPTURE(log_n);
        const int n = 1 << log_n;
        auto two = makeTwoPhase();
        auto ref = makeDif8();
        two->setup(n);
        ref->setup(n);
        const std::vector<complex_t> in = randomSignal(n);

        typedef typename decltype(two)::element_type F;
        typedef void (F::*Function)(complex_vector, complex_vector) const;
        const Function funcs[6] = {&F::fwd, &F::fwd0, &F::fwdu, &F::inv, &F::invu, &F::invn};
        const char* const names[6] = {"fwd", "fwd0", "fwdu", "inv", "invu", "invn"};
        Aligned64 a(n);
        Aligned64 w1(n);
        REQUIRE((reinterpret_cast<std::uintptr_t>(a.p) & 63) == 0);
        REQUIRE((reinterpret_cast<std::uintptr_t>(w1.p) & 63) == 0);
        for (int f = 0; f < 6; ++f)
        {
            CAPTURE(names[f]);
            std::copy(in.begin(), in.end(), a.p);
            std::vector<complex_t> b = in;
            simd_array<complex_t> w2(n);
            ((*two).*funcs[f])(complex_vector{a.p}, complex_vector{w1.p});
            ((*ref).*funcs[f])(complex_vector{b.data()}, complex_vector{&w2});
            double num = 0;
            double den = 0;
            for (int i = 0; i < n; ++i)
            {
                const double dr = a.p[i].Re - b[static_cast<std::size_t>(i)].Re;
                const double di = a.p[i].Im - b[static_cast<std::size_t>(i)].Im;
                num += dr * dr + di * di;
                den += b[static_cast<std::size_t>(i)].Re * b[static_cast<std::size_t>(i)].Re +
                       b[static_cast<std::size_t>(i)].Im * b[static_cast<std::size_t>(i)].Im;
            }
            CHECK_SMALL(std::sqrt(num / den), 1e-13);
        }
        // fwd0From from a separate input into the aligned arrays: the same values as fwd0, bit for bit
        Aligned64 c(n);
        std::copy(in.begin(), in.end(), a.p);
        two->fwd0(complex_vector{a.p}, complex_vector{w1.p});
        REQUIRE(two->fwd0From(in.data(), complex_vector{c.p}, complex_vector{w1.p}));
        bool same = true;
        for (int i = 0; i < n; ++i)
        {
            same = same && a.p[i].Re == c.p[i].Re && a.p[i].Im == c.p[i].Im;
        }
        CHECK(same);
    }

    // fwd0From (D45) reads its input from a separate array, leaves it unchanged, and gives the same
    // values as fwd0 of a copy, bit for bit (the same passes on the same values); the DIF8 class
    // does not offer it and returns false without writing anything.
    template <class Make2, class Make8>
    void checkFwd0From(const char* name, Make2 makeTwoPhase, Make8 makeDif8, int log_n)
    {
        CAPTURE(name);
        CAPTURE(log_n);
        const int n = 1 << log_n;
        auto two = makeTwoPhase();
        auto dif8 = makeDif8();
        two->setup(n);
        dif8->setup(n);
        const std::vector<complex_t> in = randomSignal(n);
        std::vector<complex_t> source = in;
        std::vector<complex_t> a(static_cast<std::size_t>(n), complex_t(7, 7));
        std::vector<complex_t> b = in;
        simd_array<complex_t> w1(n);
        simd_array<complex_t> w2(n);
        REQUIRE(two->fwd0From(source.data(), complex_vector{a.data()}, complex_vector{&w1}));
        two->fwd0(complex_vector{b.data()}, complex_vector{&w2});
        bool same = true;
        bool untouched = true;
        for (std::size_t i = 0; i < in.size(); ++i)
        {
            same = same && a[i].Re == b[i].Re && a[i].Im == b[i].Im;
            untouched = untouched && source[i].Re == in[i].Re && source[i].Im == in[i].Im;
        }
        CHECK(same);
        CHECK(untouched);
        std::vector<complex_t> c(static_cast<std::size_t>(n), complex_t(7, 7));
        CHECK_FALSE(dif8->fwd0From(source.data(), complex_vector{c.data()}, complex_vector{&w2}));
        CHECK((c[0].Re == 7 && c[static_cast<std::size_t>(n) - 1].Im == 7));
    }

    // A plan keeps working when the thread count changes after setup: made with `planThreads`, run with
    // `runThreads` (more threads than the plan has tiles must not overrun them, fewer must be honoured).
    template <class Make2, class Make8>
    void planThenChangeThreads(const char* name, Make2 makeTwoPhase, Make8 makeDif8, int log_n, int planThreads, int runThreads)
    {
        CAPTURE(name);
        CAPTURE(planThreads);
        CAPTURE(runThreads);
        const int n = 1 << log_n;
        auto two = makeTwoPhase();
        auto ref = makeDif8();
        {
            ClassTestThreads threads(planThreads);
            two->setup(n);
        }
        ref->setup(n);
        const std::vector<complex_t> in = randomSignal(n);
        std::vector<complex_t> a = in;
        std::vector<complex_t> b = in;
        simd_array<complex_t> w1(n);
        simd_array<complex_t> w2(n);
        {
            ClassTestThreads threads(runThreads);
            two->fwd0(complex_vector{a.data()}, complex_vector{&w1});
            two->invn(complex_vector{a.data()}, complex_vector{&w1});   // back to the input
        }
        ref->fwd0(complex_vector{b.data()}, complex_vector{&w2});
        ref->invn(complex_vector{b.data()}, complex_vector{&w2});
        double num = 0;
        double den = 0;
        for (int i = 0; i < n; ++i)
        {
            const double dr = a[static_cast<std::size_t>(i)].Re - in[static_cast<std::size_t>(i)].Re;
            const double di = a[static_cast<std::size_t>(i)].Im - in[static_cast<std::size_t>(i)].Im;
            num += dr * dr + di * di;
            den += in[static_cast<std::size_t>(i)].Re * in[static_cast<std::size_t>(i)].Re +
                   in[static_cast<std::size_t>(i)].Im * in[static_cast<std::size_t>(i)].Im;
        }
        CHECK_SMALL(std::sqrt(num / den), 1e-13);
    }

    void compareAllBackends(int log_n)
    {
#ifdef OTFFT_WITH_SSE2
        compareWholeArrays("OTFFT_SSE2", OTFFT_SSE2::OTFFT_TwoPhase::instance, OTFFT_SSE2::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_NEON
        compareWholeArrays("OTFFT_NEON", OTFFT_NEON::OTFFT_TwoPhase::instance, OTFFT_NEON::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_AVX
        compareWholeArrays("OTFFT_AVX", OTFFT_AVX::OTFFT_TwoPhase::instance, OTFFT_AVX::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_AVX2
        compareWholeArrays("OTFFT_AVX2", OTFFT_AVX2::OTFFT_TwoPhase::instance, OTFFT_AVX2::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512())
        {
            compareWholeArrays("OTFFT_AVX512", OTFFT_AVX512::OTFFT_TwoPhase::instance, OTFFT_AVX512::OTFFT_AVXDIF8::instance, log_n);
        }
#endif
    }

    void compareAllBackendsAligned(int log_n)
    {
#ifdef OTFFT_WITH_SSE2
        compareWholeArraysAligned("OTFFT_SSE2", OTFFT_SSE2::OTFFT_TwoPhase::instance, OTFFT_SSE2::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_NEON
        compareWholeArraysAligned("OTFFT_NEON", OTFFT_NEON::OTFFT_TwoPhase::instance, OTFFT_NEON::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_AVX
        compareWholeArraysAligned("OTFFT_AVX", OTFFT_AVX::OTFFT_TwoPhase::instance, OTFFT_AVX::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_AVX2
        compareWholeArraysAligned("OTFFT_AVX2", OTFFT_AVX2::OTFFT_TwoPhase::instance, OTFFT_AVX2::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512())
        {
            compareWholeArraysAligned("OTFFT_AVX512", OTFFT_AVX512::OTFFT_TwoPhase::instance, OTFFT_AVX512::OTFFT_AVXDIF8::instance, log_n);
        }
#endif
    }

    // the FourStep class (D63) of every backend against DIF8: aligned arrays take the path with non-temporal stores,
    // others the plain one
    void compareFourStepAllBackends(int log_n, bool aligned)
    {
#ifdef OTFFT_WITH_SSE2
        if (aligned) compareWholeArraysAligned("OTFFT_SSE2 FourStep", OTFFT_SSE2::OTFFT_FourStep::instance, OTFFT_SSE2::OTFFT_AVXDIF8::instance, log_n);
        else compareWholeArrays("OTFFT_SSE2 FourStep", OTFFT_SSE2::OTFFT_FourStep::instance, OTFFT_SSE2::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_NEON
        if (aligned) compareWholeArraysAligned("OTFFT_NEON FourStep", OTFFT_NEON::OTFFT_FourStep::instance, OTFFT_NEON::OTFFT_AVXDIF8::instance, log_n);
        else compareWholeArrays("OTFFT_NEON FourStep", OTFFT_NEON::OTFFT_FourStep::instance, OTFFT_NEON::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_AVX
        if (aligned) compareWholeArraysAligned("OTFFT_AVX FourStep", OTFFT_AVX::OTFFT_FourStep::instance, OTFFT_AVX::OTFFT_AVXDIF8::instance, log_n);
        else compareWholeArrays("OTFFT_AVX FourStep", OTFFT_AVX::OTFFT_FourStep::instance, OTFFT_AVX::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_AVX2
        if (aligned) compareWholeArraysAligned("OTFFT_AVX2 FourStep", OTFFT_AVX2::OTFFT_FourStep::instance, OTFFT_AVX2::OTFFT_AVXDIF8::instance, log_n);
        else compareWholeArrays("OTFFT_AVX2 FourStep", OTFFT_AVX2::OTFFT_FourStep::instance, OTFFT_AVX2::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512())
        {
            if (aligned) compareWholeArraysAligned("OTFFT_AVX512 FourStep", OTFFT_AVX512::OTFFT_FourStep::instance, OTFFT_AVX512::OTFFT_AVXDIF8::instance, log_n);
            else compareWholeArrays("OTFFT_AVX512 FourStep", OTFFT_AVX512::OTFFT_FourStep::instance, OTFFT_AVX512::OTFFT_AVXDIF8::instance, log_n);
        }
#endif
    }

    const char* const kFile = "otfft_twophase_test_file.txt";

    struct TuningGuard
    {
        TuningGuard() { OTFFT::resetTuning(); }
        ~TuningGuard()
        {
            OTFFT::resetTuning();
            std::remove(kFile);
        }
    };

    bool loadTuning(const std::string& text, std::string& error)
    {
        {
            std::ofstream out(kFile);
            out << text;
        }
        return OTFFT::loadTuningFile(kFile, error);
    }

    // a tuning file that gives TwoPhase to all its lengths in the threaded table of the backend
    std::string twoPhaseTuning(const char* backend)
    {
        std::string text = "otfft-tuning 1\n";
        for (int log_n = 16; log_n <= 22; ++log_n)
        {
            text += std::string(backend) + " threaded " + std::to_string(log_n) + " TwoPhase\n";
        }
        return text;
    }

    // The complex plan, the real plan and the DCT plan of createComplexFFT, createRealFFT and
    // createDCT with TwoPhase selected by a tuning file, against the plans of the built-in tables.
    // The buffers are SIMD-aligned (spec FAC-7); the spectrum of the real FFT gets room for n + 2 values.
    struct Buffers
    {
        simd_array<complex_t> complexData;
        simd_array<double> realIn;
        simd_array<complex_t> spectrum;
        simd_array<double> dct;
        explicit Buffers(int n, const std::vector<complex_t>& in) : complexData(n), realIn(n), spectrum(n + 2), dct(n)
        {
            for (int i = 0; i < n; ++i)
            {
                complexData[i] = in[static_cast<std::size_t>(i)];
                realIn[i] = in[static_cast<std::size_t>(i)].Re;
                dct[i] = in[static_cast<std::size_t>(i)].Re;
            }
        }
        void run(int n, OTFFT::OptimizationType type)
        {
            OTFFT::Factory::createComplexFFT(n, type)->fwd0(complex_vector{&complexData});
            OTFFT::Factory::createRealFFT(n, type)->fwd0(OTFFT::const_double_vector{&realIn}, complex_vector{&spectrum});
            OTFFT::Factory::createDCT(n, type)->fwd0(OTFFT::double_vector{&dct});
        }
    };

    double relativeError(const simd_array<complex_t>& a, const simd_array<complex_t>& b, int n)
    {
        double num = 0;
        double den = 0;
        for (int i = 0; i < n; ++i)
        {
            const double dr = a[i].Re - b[i].Re;
            const double di = a[i].Im - b[i].Im;
            num += dr * dr + di * di;
            den += b[i].Re * b[i].Re + b[i].Im * b[i].Im;
        }
        return std::sqrt(num / den);
    }

    void compareFactory(OTFFT::OptimizationType type, const char* backend)
    {
        CAPTURE(backend);
        TuningGuard guard;
        ClassTestThreads threads(4);
        const int n = 1 << 18;
        const std::vector<complex_t> in = randomSignal(n);

        Buffers ref(n, in);
        ref.run(n, type);

        std::string error;
        REQUIRE_MESSAGE(loadTuning(twoPhaseTuning(backend), error), error);
        Buffers got(n, in);
        got.run(n, type);

        CHECK_SMALL(relativeError(got.complexData, ref.complexData, n), 1e-13);
        CHECK_SMALL(relativeError(got.spectrum, ref.spectrum, n / 2 + 1), 1e-13);
        double num = 0;
        double den = 0;
        for (int i = 0; i < n; ++i)
        {
            num += (got.dct[i] - ref.dct[i]) * (got.dct[i] - ref.dct[i]);
            den += ref.dct[i] * ref.dct[i];
        }
        CHECK_SMALL(std::sqrt(num / den), 1e-13);
    }
}

TEST_SUITE("otfft_twophase_test")
{

TEST_CASE("TestTwoPhaseBinsOneThread")
{
    // with one thread 2^21 and 2^22 have strips of 16 (D56)
    ClassTestThreads threads(1);
    checkBinsAllBackends(16, 22);
}

TEST_CASE("TestTwoPhaseStripWidth")
{
    // a plan made with one thread gets strips of 16 columns at 2^21 and 2^22 (D56); with several threads, and at
    // the other lengths (2^23 and 2^24 only through a tuning file with one thread, D52), the shapes of D35, D39
    // and D46 stay (2^20: 8, else 4)
    struct Case { int threads; int log_n; int c; };
    const Case cases[] = {
        {1, 16, 4}, {1, 19, 4}, {1, 20, 8}, {1, 21, 16}, {1, 22, 16}, {1, 23, 4}, {1, 24, 4},
        {2, 20, 8}, {2, 21, 4}, {2, 22, 4}, {2, 24, 4}, {12, 21, 4}, {12, 22, 4}, {12, 24, 4}};
#ifdef _OPENMP
    for (const Case& c : cases)
    {
        ClassTestThreads threads(c.threads);
        CAPTURE(c.threads);
        CAPTURE(c.log_n);
#ifdef OTFFT_WITH_SSE2
        CHECK(OTFFT_SSE2::OTFFT_TwoPhase::stripWidth(c.log_n) == c.c);
#endif
#ifdef OTFFT_WITH_NEON
        CHECK(OTFFT_NEON::OTFFT_TwoPhase::stripWidth(c.log_n) == 8);   // at every length (D92)
#endif
#ifdef OTFFT_WITH_AVX
        CHECK(OTFFT_AVX::OTFFT_TwoPhase::stripWidth(c.log_n) == c.c);
#endif
#ifdef OTFFT_WITH_AVX2
        CHECK(OTFFT_AVX2::OTFFT_TwoPhase::stripWidth(c.log_n) == c.c);
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512()) CHECK(OTFFT_AVX512::OTFFT_TwoPhase::stripWidth(c.log_n) == c.c);
#endif
    }
#endif
}

TEST_CASE("TestTwoPhaseStreamedStores")
{
    // a plan made with one thread from 2^20 (D58), or with several threads from 2^21 (D59), writes its strided rows
    // with non-temporal stores; shorter plans do not
    struct Case { int threads; int log_n; bool stream; };
    const Case cases[] = {
        {1, 16, false}, {1, 19, false}, {1, 20, true}, {1, 22, true}, {1, 24, true},
        {2, 16, false}, {2, 20, false}, {2, 21, true}, {2, 24, true},
        {12, 19, false}, {12, 20, false}, {12, 21, true}, {12, 24, true}};
#ifdef _OPENMP
    for (const Case& c : cases)
    {
        ClassTestThreads threads(c.threads);
        CAPTURE(c.threads);
        CAPTURE(c.log_n);
#ifdef OTFFT_WITH_SSE2
        CHECK(OTFFT_SSE2::OTFFT_TwoPhase::streamsStores(c.log_n) == c.stream);
#endif
#ifdef OTFFT_WITH_AVX
        CHECK(OTFFT_AVX::OTFFT_TwoPhase::streamsStores(c.log_n) == c.stream);
#endif
#ifdef OTFFT_WITH_AVX2
        CHECK(OTFFT_AVX2::OTFFT_TwoPhase::streamsStores(c.log_n) == c.stream);
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512()) CHECK(OTFFT_AVX512::OTFFT_TwoPhase::streamsStores(c.log_n) == c.stream);
#endif
    }
#endif
}

TEST_CASE("TestTwoPhaseStreamedStoresWholeArrayOneThread")
{
    // with 64-byte aligned arrays a plan made with one thread takes the path with non-temporal stores (D58) from
    // 2^20: strips of 8 (2^20), 16 (2^21, 2^22, D56) and 4 (2^23); every value against DIF8, all six functions, and
    // fwd0From against fwd0
    ClassTestThreads threads(1);
    compareAllBackendsAligned(20);
    compareAllBackendsAligned(21);
    compareAllBackendsAligned(22);
    compareAllBackendsAligned(23);
}

TEST_CASE("TestTwoPhaseStreamedStoresOffWithThreeThreads")
{
    // the same aligned arrays with a plan of 2^20 made with three threads: plain stores, the same values
    ClassTestThreads threads(3);
    compareAllBackendsAligned(20);
}

TEST_CASE("TestTwoPhaseStreamedStoresThreeThreads")
{
    // a plan of 2^21 or more made with three threads streams (D59): the strips split unevenly over the threads, and
    // the fence before the barrier between the phases must make every thread's rows visible to the others
    ClassTestThreads threads(3);
    compareAllBackendsAligned(21);
    compareAllBackendsAligned(22);
}

TEST_CASE("TestTwoPhaseBinsThreeThreads")
{
    ClassTestThreads threads(3);
    checkBinsAllBackends(16, 22);
}

TEST_CASE("TestTwoPhaseBinsEightThreads")
{
    ClassTestThreads threads(8);
    checkBinsAllBackends(16, 24);
}

TEST_CASE("TestTwoPhaseWholeArraySmallLengthsFiveThreads")
{
    ClassTestThreads threads(5);
    compareAllBackends(16);
    compareAllBackends(17);
    compareAllBackends(19);
}

TEST_CASE("TestTwoPhaseWholeArrayTwoToTheSixteenTwelveThreads")
{
    // 2^16 has the shape (log2 M, C) = (8, 4) (D39): 64 strips in each phase, split unevenly over 12 threads
    ClassTestThreads threads(12);
    compareAllBackends(16);
}

TEST_CASE("TestTwoPhaseWholeArrayLargestLengthEightThreads")
{
    ClassTestThreads threads(8);
    compareAllBackends(22);
}

TEST_CASE("TestTwoPhaseWholeArrayOneThread")
{
    // the lengths the default table gives TwoPhase with one thread (D43)
    // (strips of 16 at 2^21 and 2^22, D56)
    ClassTestThreads threads(1);
    compareAllBackends(20);
    compareAllBackends(21);
    compareAllBackends(22);
}

TEST_CASE("TestOneThreadTwoToTheTwentyThreeThroughTheFactory")
{
    // 2^23 with one thread gets FourStep since D63 (DIF16 since D52, TwoPhase before); its spectrum equals the one
    // of the plan made with 4 threads (TwoPhase), for every backend the factory offers
    TuningGuard guard;
    const int n = 1 << 23;
    std::vector<OTFFT::complex_t> input(static_cast<std::size_t>(n));
    std::mt19937_64 rng(23);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (auto& v : input) v = OTFFT::complex_t(dist(rng), dist(rng));
    std::vector<OTFFT::OptimizationType> types;
#ifdef OTFFT_WITH_AVX2
    types.push_back(OTFFT::OptimizationType::OPTIMIZED_FFT_AVX2);
#endif
#ifdef OTFFT_WITH_AVX512
    // the factory throws for a backend the CPU cannot run
    if (OTFFT::test::runsAvx512()) types.push_back(OTFFT::OptimizationType::OPTIMIZED_FFT_AVX512);
#endif
    for (OTFFT::OptimizationType type : types)
    {
        OTFFT::ComplexFFTPtr serial, threaded;
        {
            ClassTestThreads threads(1);
            serial = OTFFT::Factory::createComplexFFT(n, type);
        }
        {
            ClassTestThreads threads(4);
            threaded = OTFFT::Factory::createComplexFFT(n, type);
        }
        if (!serial || !threaded) continue;   // backend not built or not supported by this CPU
        std::vector<OTFFT::complex_t> a(input), b(input);
        {
            ClassTestThreads threads(1);
            serial->fwd0(OTFFT::complex_vector{a.data()});
        }
        {
            ClassTestThreads threads(4);
            threaded->fwd0(OTFFT::complex_vector{b.data()});
        }
        double worst = 0, largest = 0;
        for (std::size_t k = 0; k < a.size(); ++k)
        {
            largest = std::max(largest, std::max(std::fabs(b[k].Re), std::fabs(b[k].Im)));
            worst = std::max(worst, std::max(std::fabs(a[k].Re - b[k].Re), std::fabs(a[k].Im - b[k].Im)));
        }
        CAPTURE(static_cast<int>(type));
        CHECK(worst / largest < 1e-13);
    }
}

TEST_CASE("TestTwoPhaseFwd0FromSeparateInput")
{
    for (int threads : {1, 5})
    {
        ClassTestThreads count(threads);
        CAPTURE(threads);
        for (int log_n : {16, 19})
        {
#ifdef OTFFT_WITH_SSE2
            checkFwd0From("OTFFT_SSE2", OTFFT_SSE2::OTFFT_TwoPhase::instance, OTFFT_SSE2::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_NEON
            checkFwd0From("OTFFT_NEON", OTFFT_NEON::OTFFT_TwoPhase::instance, OTFFT_NEON::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_AVX
            checkFwd0From("OTFFT_AVX", OTFFT_AVX::OTFFT_TwoPhase::instance, OTFFT_AVX::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_AVX2
            checkFwd0From("OTFFT_AVX2", OTFFT_AVX2::OTFFT_TwoPhase::instance, OTFFT_AVX2::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_AVX512
            if (OTFFT::test::runsAvx512())
            {
                checkFwd0From("OTFFT_AVX512", OTFFT_AVX512::OTFFT_TwoPhase::instance, OTFFT_AVX512::OTFFT_AVXDIF8::instance, log_n);
            }
#endif
        }
    }
}

TEST_CASE("TestTwoPhaseWholeArrayTwoToTheTwentyThreeEightThreads")
{
    // the lengths added in D46 (2^24 only in the bins test: five arrays of 2^24 values would need 1.3 GB)
    ClassTestThreads threads(8);
    compareAllBackends(23);
}

TEST_CASE("TestTwoPhasePlanSurvivesThreadCountChange")
{
    // made with 8 threads and run with 1 and 3; made with 2 and run with 16 (more than the tiles)
#ifdef OTFFT_WITH_AVX2
    planThenChangeThreads("OTFFT_AVX2", OTFFT_AVX2::OTFFT_TwoPhase::instance, OTFFT_AVX2::OTFFT_AVXDIF8::instance, 18, 8, 1);
    planThenChangeThreads("OTFFT_AVX2", OTFFT_AVX2::OTFFT_TwoPhase::instance, OTFFT_AVX2::OTFFT_AVXDIF8::instance, 18, 8, 3);
    planThenChangeThreads("OTFFT_AVX2", OTFFT_AVX2::OTFFT_TwoPhase::instance, OTFFT_AVX2::OTFFT_AVXDIF8::instance, 18, 2, 16);
#endif
#ifdef OTFFT_WITH_SSE2
    planThenChangeThreads("OTFFT_SSE2", OTFFT_SSE2::OTFFT_TwoPhase::instance, OTFFT_SSE2::OTFFT_AVXDIF8::instance, 17, 8, 1);
    planThenChangeThreads("OTFFT_SSE2", OTFFT_SSE2::OTFFT_TwoPhase::instance, OTFFT_SSE2::OTFFT_AVXDIF8::instance, 17, 2, 16);
#endif
#ifdef OTFFT_WITH_NEON
    planThenChangeThreads("OTFFT_NEON", OTFFT_NEON::OTFFT_TwoPhase::instance, OTFFT_NEON::OTFFT_AVXDIF8::instance, 17, 8, 1);
    planThenChangeThreads("OTFFT_NEON", OTFFT_NEON::OTFFT_TwoPhase::instance, OTFFT_NEON::OTFFT_AVXDIF8::instance, 17, 2, 16);
#endif
}

TEST_CASE("TestTwoPhaseDefaultTable")
{
    // The built-in table (no tuning file) gives TwoPhase (number 8) to the AVX2 and AVX-512 backends:
    // from 2^18 to 2^24 with 2 or more threads (2^23 and 2^24 since D46), 2^16 and 2^17 from 8 threads, 2^20 to
    // 2^22 with one thread (D43; 2^23 and 2^24 got DIF16 in D52 and get FourStep, number 9, since D63); never outside
    // 2^16 to 2^24, and never to the SSE2 and AVX backends (neither TwoPhase nor FourStep). The NEON backend has
    // its own tables (TestNeonDefaultTables).
    TuningGuard guard;
    struct Case { int threads; int log_n; bool twoPhase; };
    const Case cases[] = {
        {16, 16, true},  {16, 17, true},  {16, 20, true},  {16, 22, true},  {16, 15, false}, {16, 23, true},  {16, 24, true},
        {8, 16, true},   {8, 17, true},   {8, 18, true},
        {4, 16, false},  {4, 17, false},  {4, 18, true},   {4, 22, true},
        {2, 16, false},  {2, 17, false},  {2, 18, true},   {2, 21, true},   {2, 24, true},
        {1, 16, false},  {1, 18, false},  {1, 19, false},  {1, 20, true},   {1, 21, true},   {1, 22, true},
        {1, 23, false},  {1, 24, false}};
#ifdef _OPENMP
    for (const Case& c : cases)
    {
        ClassTestThreads threads(c.threads);
        CAPTURE(c.threads);
        CAPTURE(c.log_n);
#ifdef OTFFT_WITH_AVX2
        CHECK((OTFFT_AVX2::selectedAlgorithm(c.log_n) == 8) == c.twoPhase);
        CHECK((OTFFT_AVX2::selectedAlgorithm(c.log_n) == 9) == (c.threads == 1 && c.log_n >= 23));   // FourStep (D63)
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512()) CHECK((OTFFT_AVX512::selectedAlgorithm(c.log_n) == 8) == c.twoPhase);
        if (OTFFT::test::runsAvx512()) CHECK((OTFFT_AVX512::selectedAlgorithm(c.log_n) == 9) == (c.threads == 1 && c.log_n >= 23));
#endif
#ifdef OTFFT_WITH_AVX
        CHECK(OTFFT_AVX::selectedAlgorithm(c.log_n) != 8);
        CHECK(OTFFT_AVX::selectedAlgorithm(c.log_n) != 9);
#endif
#ifdef OTFFT_WITH_SSE2
        CHECK(OTFFT_SSE2::selectedAlgorithm(c.log_n) != 8);
        CHECK(OTFFT_SSE2::selectedAlgorithm(c.log_n) != 9);
#endif
    }
#endif
}

#ifdef OTFFT_WITH_NEON
TEST_CASE("TestNeonDefaultTables")
{
    // The NEON backend has its own built-in tables: one for one thread (D83); with more threads TwoPhase from 2^15
    // (D92), and below it the one-thread algorithm.
    TuningGuard guard;
    const int DIF4 = 1, DIT4 = 2, TWOPHASE = 8;
    struct Case { int log_n; int one; int several; };
    const Case cases[] = {
        {8, DIF4, DIF4},      {12, DIF4, DIF4},     {14, DIF4, DIF4},     {15, DIF4, TWOPHASE}, {16, DIF4, TWOPHASE},
        {17, DIF4, TWOPHASE}, {18, DIF4, TWOPHASE}, {19, DIF4, TWOPHASE}, {20, DIF4, TWOPHASE}, {21, DIF4, TWOPHASE},
        {22, DIT4, TWOPHASE}, {23, DIT4, TWOPHASE}, {24, DIT4, TWOPHASE}};
    for (const Case& c : cases)
    {
        CAPTURE(c.log_n);
#ifdef _OPENMP
        for (int t : {1, 2, 4, 5, 6, 8, 10, 16})
        {
            ClassTestThreads threads(t);
            CAPTURE(t);
            const int expected = t == 1 ? c.one : c.several;
            CHECK(OTFFT_NEON::selectedAlgorithm(c.log_n) == expected);
            CHECK(OTFFT_NEON::selectedRealInnerAlgorithm(c.log_n) == expected);
        }
#else
        CHECK(OTFFT_NEON::selectedAlgorithm(c.log_n) == c.one);
#endif
    }
#ifdef _OPENMP
    // a tuning file still wins
    ClassTestThreads threads(8);
    std::string error;
    REQUIRE_MESSAGE(loadTuning("otfft-tuning 1\nneon threaded 20 DIF8\n", error), error);
    CHECK(OTFFT_NEON::selectedAlgorithm(20) == 3);
    CHECK(OTFFT_NEON::selectedAlgorithm(21) == TWOPHASE);
#endif
}

TEST_CASE("TestNeonTwoPhaseTwoToTheFifteen")
{
    // the TwoPhase of the NEON backend starts at 2^15 (D92): the bins, every value against DIF8 with all six
    // functions, and fwd0From, with fewer, as many and more threads than it uses there
    for (int t : {1, 2, 3, 4, 8})
    {
        ClassTestThreads threads(t);
        CAPTURE(t);
        checkClassLengths("OTFFT_NEON TwoPhase", OTFFT_NEON::OTFFT_TwoPhase::instance, 15, 15);
        compareWholeArrays("OTFFT_NEON", OTFFT_NEON::OTFFT_TwoPhase::instance, OTFFT_NEON::OTFFT_AVXDIF8::instance, 15);
        checkFwd0From("OTFFT_NEON", OTFFT_NEON::OTFFT_TwoPhase::instance, OTFFT_NEON::OTFFT_AVXDIF8::instance, 15);
    }
}

TEST_CASE("TestNeonTwoPhaseEveryShape")
{
    // every length has its own pair of factors (2^18 and 2^20 are in no other whole-array test with several threads)
    ClassTestThreads threads(4);
    for (int log_n = 15; log_n <= 21; ++log_n)
    {
        compareWholeArrays("OTFFT_NEON", OTFFT_NEON::OTFFT_TwoPhase::instance, OTFFT_NEON::OTFFT_AVXDIF8::instance, log_n);
    }
}

TEST_CASE("TestNeonTwoPhaseThreadLimit")
{
    // at most 4 threads up to 2^16, all that OpenMP allows above (D92)
#ifdef _OPENMP
    for (int t : {1, 3, 4, 6, 10})
    {
        ClassTestThreads threads(t);
        CAPTURE(t);
        CHECK(OTFFT_NEON::OTFFT_TwoPhase::threadLimit(15) == std::min(t, 4));
        CHECK(OTFFT_NEON::OTFFT_TwoPhase::threadLimit(16) == std::min(t, 4));
        CHECK(OTFFT_NEON::OTFFT_TwoPhase::threadLimit(17) == t);
        CHECK(OTFFT_NEON::OTFFT_TwoPhase::threadLimit(24) == t);
    }
#else
    CHECK(OTFFT_NEON::OTFFT_TwoPhase::threadLimit(17) == 1);
#endif
}
#endif

TEST_CASE("TestThreadedTwoToTheFifteenIsDif8")
{
    // With several threads the AVX2 and AVX-512 backends give 2^15 DIF8 (number 3; D72), also for the complex FFT
    // inside the real FFT of 2^16. With one thread the serial table (DIF8 too). A tuning file still wins.
    TuningGuard guard;
#ifdef _OPENMP
    for (int t : {1, 2, 4, 8, 12, 16})
    {
        ClassTestThreads threads(t);
        CAPTURE(t);
#ifdef OTFFT_WITH_AVX2
        CHECK(OTFFT_AVX2::selectedAlgorithm(15) == 3);
        CHECK(OTFFT_AVX2::selectedRealInnerAlgorithm(15) == 3);
        CHECK(OTFFT_AVX2::selectedAlgorithm(14) != 8);
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512()) CHECK(OTFFT_AVX512::selectedAlgorithm(15) == 3);
#endif
    }
#ifdef OTFFT_WITH_AVX2
    ClassTestThreads threads(12);
    std::string error;
    REQUIRE_MESSAGE(loadTuning("otfft-tuning 1\navx2 threaded 15 DIT8\n", error), error);
    CHECK(OTFFT_AVX2::selectedAlgorithm(15) == 4);
#endif
#endif
}

TEST_CASE("TestTwoPhaseRealInnerFromTwoToTheEighteen")
{
    // The complex FFT of length N/2 inside the real FFT gets TwoPhase from 2^18 only (D38): 2^16 and
    // 2^17 keep the threaded table also with 8 or more threads. Other lengths follow the default table.
    TuningGuard guard;
    struct Case { int threads; int log_n; bool twoPhase; };
    const Case cases[] = {
        {16, 16, false}, {16, 17, false}, {16, 18, true}, {16, 22, true}, {16, 23, true},  // 2^23 since D46
        {12, 16, false}, {12, 17, false}, {12, 18, true},
        {8, 16, false},  {8, 17, false},  {8, 18, true},
        {2, 17, false},  {2, 18, true},   {1, 18, false},
        {1, 22, true},   {1, 23, false}};   // the real FFT of 2^24 with one thread: inner FourStep (D63)
#ifdef _OPENMP
    for (const Case& c : cases)
    {
        ClassTestThreads threads(c.threads);
        CAPTURE(c.threads);
        CAPTURE(c.log_n);
#ifdef OTFFT_WITH_AVX2
        CHECK((OTFFT_AVX2::selectedRealInnerAlgorithm(c.log_n) == 8) == c.twoPhase);
        if (c.log_n < 18 && c.threads > 1) CHECK(OTFFT_AVX2::selectedRealInnerAlgorithm(c.log_n) == 1);   // DIF4
        if (c.log_n == 23 && c.threads == 1) CHECK(OTFFT_AVX2::selectedRealInnerAlgorithm(c.log_n) == 9);   // FourStep
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512()) CHECK((OTFFT_AVX512::selectedRealInnerAlgorithm(c.log_n) == 8) == c.twoPhase);
#endif
    }
    // a tuning file still wins
#ifdef OTFFT_WITH_AVX2
    ClassTestThreads threads(12);
    std::string error;
    REQUIRE_MESSAGE(loadTuning("otfft-tuning 1\navx2 threaded 17 TwoPhase\n", error), error);
    CHECK(OTFFT_AVX2::selectedRealInnerAlgorithm(17) == 8);
#endif
#endif
}

TEST_CASE("TestTwoPhaseTuningFileWinsOverDefaultTable")
{
#if defined(OTFFT_WITH_AVX2) && defined(_OPENMP)
    TuningGuard guard;
    ClassTestThreads threads(16);
    std::string error;
    REQUIRE_MESSAGE(loadTuning("otfft-tuning 1\navx2 threaded 20 DIF8\n", error), error);
    CHECK(OTFFT_AVX2::selectedAlgorithm(20) == 3);   // DIF8 from the file
    CHECK(OTFFT_AVX2::selectedAlgorithm(19) == 8);   // the default table
#endif
}

TEST_CASE("TestTwoPhaseOtherLengthsAreRefused")
{
    // the class exists for 2^16 to 2^24 only (2^23 and 2^24 since D46), with the NEON backend from 2^15 (D92); the tuning file loader and the table
    // refuse the rest (the loader refuses lengths above 2^24 for every algorithm)
#ifdef OTFFT_WITH_AVX2
    for (int log_n : {1, 12, 15})
    {
        CAPTURE(log_n);
        auto f = OTFFT_AVX2::OTFFT_TwoPhase::instance();
        CHECK_THROWS_AS(f->setup(1 << log_n), std::domain_error);
    }
#endif
#ifdef OTFFT_WITH_NEON
    for (int log_n : {1, 12, 14})
    {
        CAPTURE(log_n);
        auto f = OTFFT_NEON::OTFFT_TwoPhase::instance();
        CHECK_THROWS_AS(f->setup(1 << log_n), std::domain_error);
    }
#endif
    TuningGuard guard;
    std::string error;
    CHECK_FALSE(loadTuning("otfft-tuning 1\navx2 threaded 12 TwoPhase\n", error));
    CHECK(error.find("TwoPhase") != std::string::npos);
    CHECK_FALSE(loadTuning("otfft-tuning 1\navx2 serial 15 TwoPhase\n", error));
    CHECK_FALSE(loadTuning("otfft-tuning 1\nneon threaded 14 TwoPhase\n", error));
    CHECK(loadTuning("otfft-tuning 1\nneon threaded 15 TwoPhase\n", error));
    CHECK(loadTuning("otfft-tuning 1\navx2 threaded 16 TwoPhase\navx2 serial 22 TwoPhase\navx2 serial 24 TwoPhase\n", error));
}

#ifdef OTFFT_WITH_SSE2
TEST_CASE("TestTwoPhaseSelectedByTuningFileSse2")
{
    compareFactory(OTFFT::OptimizationType::OPTIMIZED_FFT_SSE2, "sse2");
}
#endif
#ifdef OTFFT_WITH_NEON
TEST_CASE("TestTwoPhaseSelectedByTuningFileNeon")
{
    compareFactory(OTFFT::OptimizationType::OPTIMIZED_FFT_NEON, "neon");
}
#endif
#ifdef OTFFT_WITH_AVX
TEST_CASE("TestTwoPhaseSelectedByTuningFileAvx")
{
    compareFactory(OTFFT::OptimizationType::OPTIMIZED_FFT_AVX, "avx");
}
#endif
#ifdef OTFFT_WITH_AVX2
TEST_CASE("TestTwoPhaseSelectedByTuningFileAvx2")
{
    compareFactory(OTFFT::OptimizationType::OPTIMIZED_FFT_AVX2, "avx2");
}
#endif

}

TEST_CASE("TestFourStepBins")
{
    // FourStep (D63): three bins against the direct sum, all six functions, every backend; M = 2^(n/2) below 2^20
    // and 2^10 from 2^20
    ClassTestThreads threads(1);
#ifdef OTFFT_WITH_SSE2
    checkClassLengths("OTFFT_SSE2 FourStep", OTFFT_SSE2::OTFFT_FourStep::instance, 16, 20);
#endif
#ifdef OTFFT_WITH_NEON
    checkClassLengths("OTFFT_NEON FourStep", OTFFT_NEON::OTFFT_FourStep::instance, 16, 20);
#endif
#ifdef OTFFT_WITH_AVX
    checkClassLengths("OTFFT_AVX FourStep", OTFFT_AVX::OTFFT_FourStep::instance, 16, 20);
#endif
#ifdef OTFFT_WITH_AVX2
    checkClassLengths("OTFFT_AVX2 FourStep", OTFFT_AVX2::OTFFT_FourStep::instance, 16, 20);
#endif
#ifdef OTFFT_WITH_AVX512
    if (OTFFT::test::runsAvx512())
    {
        checkClassLengths("OTFFT_AVX512 FourStep", OTFFT_AVX512::OTFFT_FourStep::instance, 16, 20);
    }
#endif
}

TEST_CASE("TestFourStepWholeArray")
{
    // every value against DIF8, all six functions: plain stores (16-byte aligned arrays) and non-temporal stores
    // (64-byte aligned, with fwd0From against fwd0 bit for bit), at the lengths the default table gives it (2^23)
    // and shorter ones with other shapes
    ClassTestThreads threads(1);
    compareFourStepAllBackends(16, false);
    compareFourStepAllBackends(17, false);
    compareFourStepAllBackends(20, false);
    compareFourStepAllBackends(16, true);
    compareFourStepAllBackends(21, true);
    compareFourStepAllBackends(23, true);
}

TEST_CASE("TestFourStepFwd0FromSeparateInput")
{
    // fwd0From reads a separate input, leaves it unchanged and gives fwd0's values bit for bit (D45)
    ClassTestThreads threads(1);
    for (int log_n : {16, 19})
    {
#ifdef OTFFT_WITH_SSE2
        checkFwd0From("OTFFT_SSE2 FourStep", OTFFT_SSE2::OTFFT_FourStep::instance, OTFFT_SSE2::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_NEON
        checkFwd0From("OTFFT_NEON FourStep", OTFFT_NEON::OTFFT_FourStep::instance, OTFFT_NEON::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_AVX2
        checkFwd0From("OTFFT_AVX2 FourStep", OTFFT_AVX2::OTFFT_FourStep::instance, OTFFT_AVX2::OTFFT_AVXDIF8::instance, log_n);
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512())
        {
            checkFwd0From("OTFFT_AVX512 FourStep", OTFFT_AVX512::OTFFT_FourStep::instance, OTFFT_AVX512::OTFFT_AVXDIF8::instance, log_n);
        }
#endif
    }
}

TEST_CASE("TestFourStepRunWithMoreThreads")
{
    // a plan made with one thread and run with 6: the class does not use threads, its factor plans were made for
    // one thread, the values stay the same
    ClassTestThreads threads(1);
#ifdef OTFFT_WITH_AVX2
    planThenChangeThreads("OTFFT_AVX2 FourStep", OTFFT_AVX2::OTFFT_FourStep::instance, OTFFT_AVX2::OTFFT_AVXDIF8::instance, 20, 1, 6);
#endif
}

TEST_CASE("TestFourStepRefusesOtherLengths")
{
#ifdef OTFFT_WITH_AVX2
    auto f = OTFFT_AVX2::OTFFT_FourStep::instance();
    CHECK_THROWS_AS(f->setup2(15), std::domain_error);
    CHECK_THROWS_AS(f->setup2(25), std::domain_error);
#endif
}
