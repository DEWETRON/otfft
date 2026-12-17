// The TwoPhaseMixed algorithm (decision D40, spec CFFT-20 to CFFT-22): a threaded complex FFT in
// two parallel phases for lengths that are not a power of two, N = R * M, built from the plans of
// the two factors. The class is compared with the mixed radix class of the same backend over the
// whole array, for all six transform functions, with a 64-byte aligned work array (with several threads
// phase 1 streams into it, D62) and a shifted one; the default rule and the public API are checked too.
#include "otfft_class_check.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#define OTFFT_DECLARE_MIXED_CLASSES                                                   \
    namespace OTFFT_MixedRadix    { extern std::unique_ptr<FFT_IF> instance(); }     \
    namespace OTFFT_TwoPhaseMixed { extern std::unique_ptr<FFT_IF> instance(); int chooseM(int n) noexcept; bool streamsWorkAt(int n) noexcept; } \
    bool selectedTwoPhaseMixed(int n) noexcept;

#ifdef OTFFT_WITH_SSE2
namespace OTFFT_SSE2 { OTFFT_DECLARE_MIXED_CLASSES }
#endif
#ifdef OTFFT_WITH_NEON
namespace OTFFT_NEON { OTFFT_DECLARE_MIXED_CLASSES namespace OTFFT_TwoPhaseMixed { int threadLimit(int n) noexcept; } }
#endif
#ifdef OTFFT_WITH_AVX
namespace OTFFT_AVX { OTFFT_DECLARE_MIXED_CLASSES }
#endif
#ifdef OTFFT_WITH_AVX2
namespace OTFFT_AVX2 { OTFFT_DECLARE_MIXED_CLASSES }
#endif
#ifdef OTFFT_WITH_AVX512
namespace OTFFT_AVX512
{
#include "otfft_if.h"
    OTFFT_DECLARE_MIXED_CLASSES
}
#endif

namespace
{
    using OTFFT::complex_t;
    using OTFFT::complex_vector;
    using OTFFT::simd_array;
    using OTFFT::test::ClassTestThreads;

    // the lengths of the class checks: smooth, with odd factors (R and M not multiples of the strip
    // width 4), with factors 11 and 13, the 1,000,000 of the benchmark, two prime factors, one with every radix of the
    // NEON passes up to 7, and one with a prime factor above 100 (the real FFT passes such lengths on, RFFT-6)
    const int kLengths[] = {3000, 10080, 19683, 30030, 100000, 1000000, 37 * 41, 60 * 49, 4 * 3 * 97 * 199};

    std::vector<complex_t> makeInput(int n)
    {
        std::vector<complex_t> x(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) x[static_cast<std::size_t>(i)] = complex_t(std::sin(0.001 * i) + ((i * 7) % 11) - 5.0, ((i * 5) % 13) - 6.0);
        return x;
    }

    // relative error in the 2-norm of the whole array
    double relError(const std::vector<complex_t>& got, const std::vector<complex_t>& ref)
    {
        double num = 0, den = 0;
        for (std::size_t i = 0; i < ref.size(); ++i)
        {
            const double dr = got[i].Re - ref[i].Re, di = got[i].Im - ref[i].Im;
            num += dr * dr + di * di;
            den += ref[i].Re * ref[i].Re + ref[i].Im * ref[i].Im;
        }
        return std::sqrt(num / den);
    }

    // a work array of n values whose start is 64-byte aligned (shift 0) or 16 bytes past it (shift 1):
    // with several threads phase 1 streams its rows only into an aligned one (D62)
    struct AlignedWork
    {
        complex_t* base;
        complex_t* p;
        AlignedWork(int n, int shift)
            : base(static_cast<complex_t*>(OTFFT::test::aligned64Malloc(sizeof(complex_t) * static_cast<std::size_t>(n + 4)))), p(base + shift) {}
        ~AlignedWork() { OTFFT::test::aligned64Free(base); }
        AlignedWork(const AlignedWork&) = delete;
        AlignedWork& operator=(const AlignedWork&) = delete;
    };

    // all six transform functions of TwoPhaseMixed against the mixed radix class, with an aligned and
    // a shifted work array
    template <class Make>
    void compareWithMixedRadix(const char* backend, Make makeTwoPhase, Make makeMixed)
    {
        CAPTURE(backend);
        for (int n : kLengths)
        {
            CAPTURE(n);
            auto a = makeTwoPhase();
            auto b = makeMixed();
            a->setup(n);
            b->setup(n);
            typedef typename decltype(a)::element_type F;
            void (F::*fns[6])(complex_vector, complex_vector) const = {&F::fwd, &F::fwd0, &F::fwdu, &F::inv, &F::invu, &F::invn};
            for (int shift = 0; shift < 2; ++shift)
            for (int f = 0; f < 6; ++f)
            {
                CAPTURE(shift);
                CAPTURE(f);
                auto x = makeInput(n);
                auto ref = x;
                AlignedWork work(n, shift);
                ((*a).*fns[f])(complex_vector{x.data()}, complex_vector{work.p});
                ((*b).*fns[f])(complex_vector{ref.data()}, complex_vector{work.p});
                CHECK(relError(x, ref) < 1e-13);
            }
        }
    }

#ifdef OTFFT_WITH_SSE2
    // all six transform functions of one backend's mixed radix class against the SSE2 backend's, whose
    // radix 3, 5 and 7 passes are scalar
    template <class Make, std::size_t L>
    void compareMixedWithScalar(const char* backend, Make makeMixed, const int (&lengths)[L])
    {
        CAPTURE(backend);
        for (int n : lengths)
        {
            CAPTURE(n);
            auto a = makeMixed();
            auto b = OTFFT_SSE2::OTFFT_MixedRadix::instance();
            a->setup(n);
            b->setup(n);
            typedef typename decltype(a)::element_type FA;
            typedef typename decltype(b)::element_type FB;
            void (FA::*fa[6])(complex_vector, complex_vector) const = {&FA::fwd, &FA::fwd0, &FA::fwdu, &FA::inv, &FA::invu, &FA::invn};
            void (FB::*fb[6])(complex_vector, complex_vector) const = {&FB::fwd, &FB::fwd0, &FB::fwdu, &FB::inv, &FB::invu, &FB::invn};
            simd_array<complex_t> work(n);
            for (int f = 0; f < 6; ++f)
            {
                CAPTURE(f);
                auto x = makeInput(n);
                auto ref = x;
                ((*a).*fa[f])(complex_vector{x.data()}, complex_vector{&work});
                ((*b).*fb[f])(complex_vector{ref.data()}, complex_vector{&work});
                CHECK(relError(x, ref) < 1e-13);
            }
        }
    }
#endif

#define OTFFT_COMPARE_BACKEND(NS) \
    compareWithMixedRadix(#NS, NS::OTFFT_TwoPhaseMixed::instance, NS::OTFFT_MixedRadix::instance)

    void compareAllBackends()
    {
#ifdef OTFFT_WITH_SSE2
        OTFFT_COMPARE_BACKEND(OTFFT_SSE2);
#endif
#ifdef OTFFT_WITH_NEON
        OTFFT_COMPARE_BACKEND(OTFFT_NEON);
#endif
#ifdef OTFFT_WITH_AVX
        OTFFT_COMPARE_BACKEND(OTFFT_AVX);
#endif
#ifdef OTFFT_WITH_AVX2
        OTFFT_COMPARE_BACKEND(OTFFT_AVX2);
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512())
        {
            OTFFT_COMPARE_BACKEND(OTFFT_AVX512);
        }
#endif
    }

    // fwd0From (D48) reads its input from a separate array, leaves it unchanged, and gives the same
    // values as fwd0 of a copy, bit for bit (the same passes on the same values)
    template <class Make>
    void checkFwd0From(const char* backend, Make makeTwoPhase)
    {
        CAPTURE(backend);
        for (int n : kLengths)
        {
            CAPTURE(n);
            auto a = makeTwoPhase();
            a->setup(n);
            const auto in = makeInput(n);
            auto source = in;
            std::vector<complex_t> got(static_cast<std::size_t>(n), complex_t(7, 7));
            auto ref = in;
            simd_array<complex_t> w1(n);
            simd_array<complex_t> w2(n);
            REQUIRE(a->fwd0From(source.data(), complex_vector{got.data()}, complex_vector{&w1}));
            a->fwd0(complex_vector{ref.data()}, complex_vector{&w2});
            bool same = true;
            bool untouched = true;
            for (std::size_t i = 0; i < in.size(); ++i)
            {
                same = same && got[i].Re == ref[i].Re && got[i].Im == ref[i].Im;
                untouched = untouched && source[i].Re == in[i].Re && source[i].Im == in[i].Im;
            }
            CHECK(same);
            CHECK(untouched);
        }
    }

    void checkFwd0FromAllBackends()
    {
#ifdef OTFFT_WITH_SSE2
        checkFwd0From("OTFFT_SSE2", OTFFT_SSE2::OTFFT_TwoPhaseMixed::instance);
#endif
#ifdef OTFFT_WITH_NEON
        checkFwd0From("OTFFT_NEON", OTFFT_NEON::OTFFT_TwoPhaseMixed::instance);
#endif
#ifdef OTFFT_WITH_AVX
        checkFwd0From("OTFFT_AVX", OTFFT_AVX::OTFFT_TwoPhaseMixed::instance);
#endif
#ifdef OTFFT_WITH_AVX2
        checkFwd0From("OTFFT_AVX2", OTFFT_AVX2::OTFFT_TwoPhaseMixed::instance);
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512())
        {
            checkFwd0From("OTFFT_AVX512", OTFFT_AVX512::OTFFT_TwoPhaseMixed::instance);
        }
#endif
    }
}

TEST_SUITE("otfft_twophasemixed_test")
{

TEST_CASE("TestTwoPhaseMixedMatchesMixedRadixOneThread")
{
    ClassTestThreads threads(1);
    compareAllBackends();
}

TEST_CASE("TestTwoPhaseMixedMatchesMixedRadixThreeThreads")
{
    ClassTestThreads threads(3);
    compareAllBackends();
}

TEST_CASE("TestTwoPhaseMixedMatchesMixedRadixTwelveThreads")
{
    ClassTestThreads threads(12);
    compareAllBackends();
}

TEST_CASE("TestTwoPhaseMixedFwd0FromSeparateInput")
{
    {
        ClassTestThreads threads(1);
        checkFwd0FromAllBackends();
    }
    {
        ClassTestThreads threads(12);
        checkFwd0FromAllBackends();
    }
}

TEST_CASE("TestTwoPhaseMixedPlanSurvivesThreadCountChange")
{
    // made with 12 threads and run with 1 and 5; made with 2 and run with 16 (more than its buffers)
#ifdef OTFFT_WITH_AVX2
    const int n = 1000000;
    const auto input = makeInput(n);
    auto ref = input;
    auto mixed = OTFFT_AVX2::OTFFT_MixedRadix::instance();
    mixed->setup(n);
    simd_array<complex_t> work(n);
    mixed->fwd0(complex_vector{ref.data()}, complex_vector{&work});
    const int cases[][2] = {{12, 1}, {12, 5}, {2, 16}};
    for (const auto& c : cases)
    {
        CAPTURE(c[0]);
        CAPTURE(c[1]);
        auto f = OTFFT_AVX2::OTFFT_TwoPhaseMixed::instance();
        {
            ClassTestThreads plan(c[0]);
            f->setup(n);
        }
        ClassTestThreads run(c[1]);
        auto x = input;
        f->fwd0(complex_vector{x.data()}, complex_vector{&work});
        CHECK(relError(x, ref) < 1e-13);
    }
#endif
}

TEST_CASE("TestTwoPhaseMixedFactorChoice")
{
    // M is the largest divisor up to sqrt(n); lengths without a useful pair are refused
#ifdef OTFFT_WITH_AVX2
    CHECK(OTFFT_AVX2::OTFFT_TwoPhaseMixed::chooseM(1000000) == 1000);
    CHECK(OTFFT_AVX2::OTFFT_TwoPhaseMixed::chooseM(500000) == 625);
    CHECK(OTFFT_AVX2::OTFFT_TwoPhaseMixed::chooseM(19683) == 81);
    CHECK(OTFFT_AVX2::OTFFT_TwoPhaseMixed::chooseM(1000) == 0);          // too short
    CHECK(OTFFT_AVX2::OTFFT_TwoPhaseMixed::chooseM(2 * 100003) == 0);    // a large prime factor
    CHECK(OTFFT_AVX2::OTFFT_TwoPhaseMixed::chooseM(31 * 100003) == 0);   // M below 32
    auto f = OTFFT_AVX2::OTFFT_TwoPhaseMixed::instance();
    CHECK_THROWS_AS(f->setup(2 * 100003), std::domain_error);
#endif
}

TEST_CASE("TestTwoPhaseMixedDefaultRule")
{
    // AVX2 and AVX-512: from 100,000 with 8 or more threads (D49), from 250,000 with 4 or more, from
    // 500,000 with 2 or more; with one thread above 2^19 up to 2,500,000 (D61); never for lengths without
    // a factor pair, never for the SSE2 and AVX backends. NEON has its own rule (TestTwoPhaseMixedNeonRule).
    struct Case { int threads; int n; bool chosen; };
    const Case cases[] = {
        {1, 500000, false},  {1, 524000, false},  {1, 540000, true},   {1, 1000000, true},
        {1, 2500000, true},  {1, 2560000, false}, {1, 3000000, false}, {1, 2 * 300007, false},
        {2, 400000, false}, {2, 500000, true},   {2, 1000000, true},
        {4, 200000, false},  {4, 250000, true},  {7, 200000, false},  {8, 99999, false},
        {8, 100000, true},   {12, 99999, false}, {12, 100000, true},  {12, 249999, true},
        {12, 300000, true},  {12, 1000000, true}, {12, 2 * 100003 * 3, false}};
#ifdef _OPENMP
    for (const Case& c : cases)
    {
        ClassTestThreads threads(c.threads);
        CAPTURE(c.threads);
        CAPTURE(c.n);
#ifdef OTFFT_WITH_AVX2
        CHECK(OTFFT_AVX2::selectedTwoPhaseMixed(c.n) == c.chosen);
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512()) CHECK(OTFFT_AVX512::selectedTwoPhaseMixed(c.n) == c.chosen);
#endif
#ifdef OTFFT_WITH_AVX
        CHECK_FALSE(OTFFT_AVX::selectedTwoPhaseMixed(c.n));
#endif
#ifdef OTFFT_WITH_SSE2
        CHECK_FALSE(OTFFT_SSE2::selectedTwoPhaseMixed(c.n));
#endif
    }
#endif
}

#ifdef OTFFT_WITH_NEON
TEST_CASE("TestTwoPhaseMixedNeonRule")
{
    // NEON (D93): every length from 300 with a factor pair, with any number of threads
    struct Case { int n; bool chosen; };
    const Case cases[] = {
        {144, false}, {240, false}, {288, false}, {300, true}, {320, true}, {1000, true}, {12288, true}, {100000, true},
        {786432, true}, {3000000, true}, {37 * 41, true}, {2 * 100003 * 3, false}, {7 * 100003, false}, {4 * 101, false}};
    for (int t : {1, 2, 4, 10})
    {
        ClassTestThreads threads(t);
        CAPTURE(t);
        for (const Case& c : cases)
        {
            CAPTURE(c.n);
            CHECK(OTFFT_NEON::selectedTwoPhaseMixed(c.n) == c.chosen);
        }
    }
}

#ifdef _OPENMP
TEST_CASE("TestTwoPhaseMixedNeonThreadLimit")
{
    // one thread below 2^15 (CFFT-11), at most 4 up to 2^16, all that OpenMP allows above
    for (int t : {1, 3, 4, 6, 10})
    {
        ClassTestThreads threads(t);
        CAPTURE(t);
        for (int n : {300, 20000, 32766}) CHECK(OTFFT_NEON::OTFFT_TwoPhaseMixed::threadLimit(n) == 1);
        for (int n : {32770, 60000}) CHECK(OTFFT_NEON::OTFFT_TwoPhaseMixed::threadLimit(n) == std::min(t, 4));
        for (int n : {65540, 1000000}) CHECK(OTFFT_NEON::OTFFT_TwoPhaseMixed::threadLimit(n) == t);
    }
}
#endif

TEST_CASE("TestTwoPhaseMixedNeonFactors")
{
    // the divisor nearest to 0.7*sqrt(n), a multiple of 8 and with n/M a multiple of 8 if one is near enough
    using OTFFT_NEON::OTFFT_TwoPhaseMixed::chooseM;
    CHECK(chooseM(63) == 0);
    CHECK(chooseM(64) == 8);
    CHECK(chooseM(2 * 100003) == 0);
    CHECK(chooseM(12288) == 64);         // 64 * 192
    CHECK(chooseM(100000) == 200);       // 200 * 500
    for (int n = 64; n < 20000; ++n)
    {
        const int m = chooseM(n);
        if (m == 0) continue;
        CAPTURE(n);
        const bool valid = n % m == 0 && m >= 8 && n / m >= 8 && m <= 16 * (n / m) && n / m <= 16 * m;
        CHECK(valid);
    }
}

TEST_CASE("TestTwoPhaseMixedNeonEveryLength")
{
    // every length of the class up to 1,500, so every pair of short factors, strips of every width and all radices,
    // against the mixed radix class
    for (int n = 64; n <= 1500; ++n)
    {
        if (OTFFT_NEON::OTFFT_TwoPhaseMixed::chooseM(n) == 0) continue;
        CAPTURE(n);
        auto a = OTFFT_NEON::OTFFT_TwoPhaseMixed::instance();
        auto b = OTFFT_NEON::OTFFT_MixedRadix::instance();
        a->setup(n);
        b->setup(n);
        for (int inverse = 0; inverse < 2; ++inverse)
        {
            CAPTURE(inverse);
            auto got = makeInput(n), ref = got;
            std::vector<complex_t> work(static_cast<std::size_t>(n));
            if (inverse) { a->inv(complex_vector{got.data()}, complex_vector{work.data()}); b->inv(complex_vector{ref.data()}, complex_vector{work.data()}); }
            else         { a->fwd0(complex_vector{got.data()}, complex_vector{work.data()}); b->fwd0(complex_vector{ref.data()}, complex_vector{work.data()}); }
            CHECK(relError(got, ref) < 1e-13);
        }
    }
}
#endif

TEST_CASE("TestTwoPhaseMixedStreamedWorkRule")
{
    // phase 1 streams its rows of the work array with several threads when R is a multiple of 4 (D62):
    // 1,000,000 = 1000 * 1000, 100,000 = 400 * 250, 3000 = 60 * 50; not 19683 = 243 * 81, not with one thread
    struct Case { int threads; int n; bool streams; };
    const Case cases[] = {
        {1, 1000000, false}, {1, 100000, false}, {2, 1000000, true}, {3, 100000, true},
        {12, 1000000, true}, {12, 3000, true},   {12, 19683, false}};
#ifdef _OPENMP
    for (const Case& c : cases)
    {
        ClassTestThreads threads(c.threads);
        CAPTURE(c.threads);
        CAPTURE(c.n);
#ifdef OTFFT_WITH_SSE2
        CHECK(OTFFT_SSE2::OTFFT_TwoPhaseMixed::streamsWorkAt(c.n) == c.streams);
#endif
#ifdef OTFFT_WITH_AVX
        CHECK(OTFFT_AVX::OTFFT_TwoPhaseMixed::streamsWorkAt(c.n) == c.streams);
#endif
#ifdef OTFFT_WITH_AVX2
        CHECK(OTFFT_AVX2::OTFFT_TwoPhaseMixed::streamsWorkAt(c.n) == c.streams);
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512()) CHECK(OTFFT_AVX512::OTFFT_TwoPhaseMixed::streamsWorkAt(c.n) == c.streams);
#endif
    }
#endif
}

TEST_CASE("TestTwoPhaseMixedThroughPublicApi")
{
    // createComplexFFT and createRealFFT of 1,000,000 with 12 threads (TwoPhaseMixed inside) give the
    // result of one thread (complex: TwoPhaseMixed too since D61; real: the complex FFT of 500,000 is
    // mixed radix with one thread); the complex results also match the SSE2 mixed radix class
    const int n = 1000000;
    const auto input = makeInput(n);
    std::vector<complex_t> one, many;
    std::vector<double> rin(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) rin[static_cast<std::size_t>(i)] = input[static_cast<std::size_t>(i)].Re;
    std::vector<complex_t> rone(static_cast<std::size_t>(n)), rmany(static_cast<std::size_t>(n));
    {
        ClassTestThreads threads(1);
        one = input;
        OTFFT::Factory::createComplexFFT(n)->fwd(complex_vector{one.data()});
        OTFFT::Factory::createRealFFT(n)->fwd(rin.data(), complex_vector{rone.data()});
    }
    {
        ClassTestThreads threads(12);
        many = input;
        OTFFT::Factory::createComplexFFT(n)->fwd(complex_vector{many.data()});
        OTFFT::Factory::createRealFFT(n)->fwd(rin.data(), complex_vector{rmany.data()});
    }
    CHECK(relError(many, one) < 1e-13);
    CHECK(relError(rmany, rone) < 1e-13);
#ifdef OTFFT_WITH_SSE2
    {
        ClassTestThreads threads(1);
        auto mixed = OTFFT_SSE2::OTFFT_MixedRadix::instance();
        mixed->setup(n);
        simd_array<complex_t> ref(n), work(n);
        for (int i = 0; i < n; ++i) ref[i] = input[static_cast<std::size_t>(i)];
        mixed->fwd(complex_vector{&ref[0]}, complex_vector{&work[0]});
        std::vector<complex_t> refv(&ref[0], &ref[0] + n);
        CHECK(relError(one, refv) < 1e-13);
        CHECK(relError(many, refv) < 1e-13);
    }
#endif
#ifdef OTFFT_WITH_NEON
    {
        ClassTestThreads threads(1);
        auto mixed = OTFFT_NEON::OTFFT_MixedRadix::instance();
        mixed->setup(n);
        simd_array<complex_t> ref(n), work(n);
        for (int i = 0; i < n; ++i) ref[i] = input[static_cast<std::size_t>(i)];
        mixed->fwd(complex_vector{&ref[0]}, complex_vector{&work[0]});
        std::vector<complex_t> refv(&ref[0], &ref[0] + n);
        CHECK(relError(one, refv) < 1e-13);
        CHECK(relError(many, refv) < 1e-13);
    }
#endif
}

TEST_CASE("TestMixedRadixAvxLastPass")
{
    // the last pass of radix 3, 5 and 7 with an even s works on two values of q at once in the AVX
    // backends (D64), serial below 2^19 and OpenMP from there, forward and inverse: all six functions of
    // the mixed radix class of each AVX backend against the one of the SSE2 backend (scalar passes)
#ifdef OTFFT_WITH_SSE2
    const int serial[] = {6, 20, 56, 50, 98, 480, 1000, 3000, 10080, 2 * 3 * 5 * 7, 100000};
    const int threaded[] = {524288 * 3, 131072 * 5, 131072 * 7, 1000000};
    for (int threads : {1, 4})
    {
        ClassTestThreads count(threads);
        CAPTURE(threads);
#ifdef OTFFT_WITH_AVX
        compareMixedWithScalar("OTFFT_AVX", OTFFT_AVX::OTFFT_MixedRadix::instance, serial);
        compareMixedWithScalar("OTFFT_AVX", OTFFT_AVX::OTFFT_MixedRadix::instance, threaded);
#endif
#ifdef OTFFT_WITH_AVX2
        compareMixedWithScalar("OTFFT_AVX2", OTFFT_AVX2::OTFFT_MixedRadix::instance, serial);
        compareMixedWithScalar("OTFFT_AVX2", OTFFT_AVX2::OTFFT_MixedRadix::instance, threaded);
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512())
        {
            compareMixedWithScalar("OTFFT_AVX512", OTFFT_AVX512::OTFFT_MixedRadix::instance, serial);
            compareMixedWithScalar("OTFFT_AVX512", OTFFT_AVX512::OTFFT_MixedRadix::instance, threaded);
        }
#endif
    }
#endif
}

TEST_CASE("TestMixedRadixAvxFirstPass")
{
    // the first pass (s = 1) of radix 8 and 4 stores two outputs per 256-bit register, and radix 8 loads all
    // seven twiddle factors from the table below N = 2^14 (D65): all six functions of the mixed radix class
    // of each AVX backend against the one of the SSE2 backend (scalar passes). Radix 8 first with m = N/8 odd
    // and even, below and above 2^14; radix 4 first (m odd); one thread and four (all below 2^19: serial)
#ifdef OTFFT_WITH_SSE2
    const int lengths[] = {24, 72, 240, 1000, 5040, 8 * 1575, 16000, 8 * 2187, 40000, 12, 60, 420, 4 * 2025, 4 * 4725};
    for (int threads : {1, 4})
    {
        ClassTestThreads count(threads);
        CAPTURE(threads);
#ifdef OTFFT_WITH_AVX
        compareMixedWithScalar("OTFFT_AVX", OTFFT_AVX::OTFFT_MixedRadix::instance, lengths);
#endif
#ifdef OTFFT_WITH_AVX2
        compareMixedWithScalar("OTFFT_AVX2", OTFFT_AVX2::OTFFT_MixedRadix::instance, lengths);
#endif
#ifdef OTFFT_WITH_AVX512
        if (OTFFT::test::runsAvx512())
        {
            compareMixedWithScalar("OTFFT_AVX512", OTFFT_AVX512::OTFFT_MixedRadix::instance, lengths);
        }
#endif
    }
#endif
}

}
