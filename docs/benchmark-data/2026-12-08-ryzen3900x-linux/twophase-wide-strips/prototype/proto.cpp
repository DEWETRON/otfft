// Prototype of iteration 27 (docs/perf-loop.md); built with the AVX2 backend flags against a Release build of
// master 3551859 (-DUSE_AVX2 -DOTFFT_NAMESPACE=OTFFT_AVX2 -mavx2 -mfma -O3 -std=gnu++17, -I inc -I src).
// Prototype: TwoPhase with configurable strip widths (C1 phase 1, C2 phase 2) and padded rows of y.
// usage: proto LOGN iters state   (state 0 none, 1 contiguous, 2 every other page, 3 random half)
#include "otfft_types.h"
#include "otfft_misc.h"
#include "otfft.h"
#include "otfft_platform.h"
#include "otfft_avx2.h"
#include "otfft_twophase.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <omp.h>

using namespace OTFFT_AVX2;
using namespace OTFFT_AVX2::OTFFT_TwoPhase;

static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static complex_t unit(long long e, int n)
{
    const long double th = -2.0L * 3.14159265358979323846264338327950288L * (long double)e / (long double)n;
    return complex_t(double(cosl(th)), double(sinl(th)));
}

template <int LOGN, int LOGM, int C1, int C2, int PAD>
struct Proto
{
    static constexpr int N = 1 << LOGN, M = 1 << LOGM, R = N / M, RS = R + PAD;
    complex_t* W1; complex_t* W2; complex_t* tiles; size_t ts; int nt;
    std::vector<complex_t> lo, hi;
    Proto()
    {
        W1 = static_cast<complex_t*>(std::aligned_alloc(64, sizeof(complex_t) * 2 * M * C1));
        W2 = static_cast<complex_t*>(std::aligned_alloc(64, sizeof(complex_t) * 2 * R * C2));
        OTFFT_MISC::init_Wt(8, M * C1, W1);
        OTFFT_MISC::init_Wt(8, R * C2, W2);
        ts = size_t(std::max(M * C1, R * C2));
        nt = omp_get_max_threads();
        tiles = static_cast<complex_t*>(std::aligned_alloc(64, sizeof(complex_t) * ts * 2 * nt));
        lo.resize(M); hi.resize(R);
        for (int i = 0; i < M; i++) lo[i] = unit(i, N);
        for (int j = 0; j < R; j++) hi[j] = unit((long long)j * M, N);
    }
    static size_t ysize() { return size_t(M) * RS; }
    void run(complex_t* x, complex_t* y) const
    {
#pragma omp parallel num_threads(nt)
      {
        complex_t* const t1 = tiles + 2 * ts * omp_get_thread_num();
        complex_t* const t2 = t1 + ts;
#pragma omp for schedule(static)
        for (int r0 = 0; r0 < R; r0 += C1) {
            for (int m = 0; m < M; m++)
                std::memcpy(t1 + size_t(m) * C1, x + size_t(R) * m + r0, C1 * sizeof(complex_t));
            Kernel<M, C1, false>::run(t1, t2, W1);
            for (int k = 0; k < M; k++)
                std::memcpy(y + size_t(k) * RS + r0, t1 + size_t(k) * C1, C1 * sizeof(complex_t));
        }
#pragma omp for schedule(static)
        for (int k0 = 0; k0 < M; k0 += C2) {
            for (int b = 0; b < C2; b++) {
                const complex_t* const row = y + size_t(k0 + b) * RS;
                const long long k = k0 + b;
                for (int r = 0; r < R; r++) {
                    const long long e = (static_cast<long long>(r) * k) & (N - 1);
                    const complex_t w = cmul(hi[e >> LOGM], lo[e & (M - 1)]);
                    t1[b + size_t(C2) * r] = cmul(row[r], w);
                }
            }
            Kernel<R, C2, false>::run(t1, t2, W2);
            for (int q = 0; q < R; q++)
                std::memcpy(x + size_t(k0) + size_t(q) * M, t1 + size_t(q) * C2, C2 * sizeof(complex_t));
        }
      }
    }
};

static void prepare(int state)
{
    if (state == 1) {
        std::ifstream in("/proc/buddyinfo"); std::string line; size_t small = 0;
        while (std::getline(in, line)) {
            std::istringstream ls(line); std::string a, b, c, d; ls >> a >> b >> c >> d;
            unsigned long long k; for (int o = 0; ls >> k; ++o) if (o < 9) small += k * (size_t(4096) << o);
        }
        const size_t bytes = small + (size_t(64) << 20);
        char* m = static_cast<char*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        madvise(m, bytes, MADV_NOHUGEPAGE); std::memset(m, 1, bytes);
    } else if (state == 2 || state == 3) {
        const size_t bytes = size_t(8) << 30;
        char* m = static_cast<char*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        madvise(m, bytes, MADV_NOHUGEPAGE); std::memset(m, 1, bytes);
        if (state == 2) { for (size_t o = 0; o < bytes; o += 8192) madvise(m + o, 4096, MADV_DONTNEED); }
        else {
            std::vector<size_t> ord(bytes / 4096); for (size_t i = 0; i < ord.size(); i++) ord[i] = i;
            std::shuffle(ord.begin(), ord.end(), std::mt19937_64(53));
            for (size_t i = 0; i < ord.size() / 2; i++) madvise(m + ord[i] * 4096, 4096, MADV_DONTNEED);
        }
    }
}

struct Bench
{
    int n, iters; complex_t* x; complex_t* y; std::vector<complex_t> input, ref;
    void fill() { std::memcpy(x, input.data(), sizeof(complex_t) * n); }
    double err() const
    {
        double w = 0, l = 0;
        for (int i = 0; i < n; i++) {
            l = std::max(l, std::abs(ref[i].Re)); w = std::max(w, std::abs(x[i].Re - ref[i].Re));
            w = std::max(w, std::abs(x[i].Im - ref[i].Im));
        }
        return w / l;
    }
    template <class F> void time(const char* name, F f)
    {
        double best = 1e30;
        for (int k = 0; k < iters; k++) { fill(); const double t = now(); f(); best = std::min(best, now() - t); }
        std::printf("  %-28s %8.1f ms   err %.1e\n", name, best, err());
    }
};

template <int LOGN, int LOGM, int C1, int C2, int PAD>
static void variant(Bench& b, const char* name)
{
    Proto<LOGN, LOGM, C1, C2, PAD> p;
    b.time(name, [&] { p.run(b.x, b.y); });
}

template <int LOGN> static void all(Bench& b)
{
    constexpr int H = LOGN / 2;   // the library's M for 2^21 to 2^24 (2^20: M = 2^10 too)
    variant<LOGN, H, 4, 4, 0>(b, "C=4  (lib shape)");
    variant<LOGN, H, 8, 8, 0>(b, "C=8");
    variant<LOGN, H, 16, 16, 0>(b, "C=16");
    variant<LOGN, H, 32, 32, 0>(b, "C=32");
}

int main(int argc, char** argv)
{
    const int logn = std::atoi(argv[1]), iters = std::atoi(argv[2]), state = std::atoi(argv[3]);
    prepare(state);
    Bench b; b.n = 1 << logn; b.iters = iters;
    b.input.resize(b.n);
    std::mt19937_64 rng(1); std::uniform_real_distribution<double> d(-1, 1);
    for (auto& v : b.input) v = complex_t(d(rng), d(rng));
    b.x = static_cast<complex_t*>(std::aligned_alloc(64, sizeof(complex_t) * b.n));
    b.y = static_cast<complex_t*>(std::aligned_alloc(64, sizeof(complex_t) * (size_t(b.n) + (size_t(1) << 16))));
    // reference and library times: TwoPhase (default with one thread at 2^20..2^22) and DIF16
    auto lib = OTFFT::Factory::createComplexFFT(b.n, OTFFT::OptimizationType::OPTIMIZED_FFT_AVX2);
    b.ref = b.input; lib->fwd0(OTFFT::complex_vector{b.ref.data()});
    std::printf("state %d, 2^%d, threads %d\n", state, logn, omp_get_max_threads());
    b.time("library default", [&] { lib->fwd0(OTFFT::complex_vector{b.x}); });
    if (omp_get_max_threads() == 1) {
        std::string e; char t[128];
        std::snprintf(t, sizeof t, "dif16-%d.txt", logn);
        std::FILE* f = std::fopen(t, "w"); std::fprintf(f, "otfft-tuning 1\navx2 serial %d DIF16\n", logn); std::fclose(f);
        OTFFT::loadTuningFile(t, e);
        auto dif = OTFFT::Factory::createComplexFFT(b.n, OTFFT::OptimizationType::OPTIMIZED_FFT_AVX2);
        OTFFT::resetTuning();
        b.time("library DIF16", [&] { dif->fwd0(OTFFT::complex_vector{b.x}); });
    }
    switch (logn) {
    case 20: all<20>(b); break;
    case 21: all<21>(b); break;
    case 22: all<22>(b); break;
    case 23: all<23>(b); break;
    case 24: all<24>(b); break;
    default: std::printf("only 20 to 24\n");
    }
}
