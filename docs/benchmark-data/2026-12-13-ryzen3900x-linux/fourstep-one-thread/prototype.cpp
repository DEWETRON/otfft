// Prototype: a four-step complex FFT for large N with one thread, built on OTFFT's public API.
// N = M * R. Phase 1: strips of C = 16 columns (stride R) gathered into a 16 x M tile, M-point FFTs,
// twiddle W_N^(r k1), stored as y[k1 R + r] (256-byte rows, streamed). Phase 2: for k1 in blocks of 4,
// R-point FFTs of the contiguous rows y[k1 R ..] in place (in cache), then x[k1 + M k2] (64-byte lines,
// streamed). Compared with the library's fwd0 of length N (DIF16 at 2^23 / 2^24 with one thread).
// usage: fourstep LOGN LOGM STATE(none|scatter|contiguous) [REPEATS]
#include "otfft.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <malloc.h>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <vector>

using OTFFT::complex_t;

static std::size_t scatter(double gib)
{
    const std::size_t page = 4096;
    const std::size_t bytes = static_cast<std::size_t>(gib * 1073741824.0) / (2 * page) * (2 * page);
    char* c = static_cast<char*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (c == MAP_FAILED) return 0;
    madvise(c, bytes, MADV_NOHUGEPAGE);
    std::memset(c, 1, bytes);
    const std::size_t pages = bytes / page;
    std::vector<std::size_t> order(pages);
    for (std::size_t i = 0; i < pages; ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), std::mt19937_64(53));
    for (std::size_t i = 0; i < pages / 2; ++i) madvise(c + order[i] * page, page, MADV_DONTNEED);
    return bytes / 2;
}

static std::size_t contiguous()
{
    std::ifstream in("/proc/buddyinfo");
    std::size_t small = 0;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string a, b, c, d;
        ls >> a >> b >> c >> d;
        unsigned long long n = 0;
        for (int o = 0; ls >> n; ++o)
            if (o < 9) small += static_cast<std::size_t>(n) * (std::size_t(4096) << o);
    }
    const std::size_t bytes = small + (std::size_t(64) << 20);
    void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return 0;
    madvise(m, bytes, MADV_NOHUGEPAGE);
    std::memset(m, 1, bytes);
    return bytes;
}

static complex_t* alloc(std::size_t n)
{
    return static_cast<complex_t*>(aligned_alloc(64, n * sizeof(complex_t)));
}

static inline complex_t cmul(complex_t a, complex_t b)
{
    return complex_t(a.Re * b.Re - a.Im * b.Im, a.Re * b.Im + a.Im * b.Re);
}

struct FourStep
{
    int logn, logm, N, M, R, LO;
    OTFFT::ComplexFFTPtr fm, fr;
    std::vector<complex_t> lo, hi;   // W_N^e = hi[e >> LO] * lo[e & (2^LO - 1)]
    complex_t* tile;                 // 16 x M
    double sign;

    FourStep(int ln, int lm, double s) : logn(ln), logm(lm), N(1 << ln), M(1 << lm), R(1 << (ln - lm)), sign(s)
    {
        fm = OTFFT::Factory::createComplexFFT(M);
        fr = OTFFT::Factory::createComplexFFT(R);
        LO = (logn + 1) / 2;
        lo.resize(std::size_t(1) << LO);
        hi.resize(std::size_t(1) << (logn - LO));
        const double t = sign * 2 * M_PI / N;
        for (std::size_t e = 0; e < lo.size(); ++e) lo[e] = complex_t(std::cos(t * e), std::sin(t * e));
        for (std::size_t e = 0; e < hi.size(); ++e) {
            const double a = t * double(e << LO);
            hi[e] = complex_t(std::cos(a), std::sin(a));
        }
        tile = alloc(std::size_t(16) * M);
    }

    void run(complex_t* x, complex_t* y)
    {
        constexpr int C = 16;
        const long long mask = N - 1;
        for (int r0 = 0; r0 < R; r0 += C) {
            for (int m = 0; m < M; ++m) {
                const complex_t* s = x + std::size_t(m) * R + r0;
                for (int c = 0; c < C; ++c) tile[std::size_t(c) * M + m] = s[c];
            }
            for (int c = 0; c < C; ++c) fm->fwd0(OTFFT::complex_vector{tile + std::size_t(c) * M});
            for (int k1 = 0; k1 < M; ++k1) {
                complex_t* d = y + std::size_t(k1) * R + r0;
                for (int c = 0; c < C; c += 2) {
                    complex_t v[2];
                    for (int j = 0; j < 2; ++j) {
                        const long long e = (static_cast<long long>(r0 + c + j) * k1) & mask;
                        v[j] = cmul(tile[std::size_t(c + j) * M + k1], cmul(hi[e >> LO], lo[e & ((1 << LO) - 1)]));
                    }
                    _mm256_stream_pd(&d[c].Re, _mm256_loadu_pd(&v[0].Re));
                }
            }
        }
        _mm_sfence();
        for (int k1 = 0; k1 < M; k1 += 4) {
            for (int j = 0; j < 4; ++j) fr->fwd0(OTFFT::complex_vector{y + std::size_t(k1 + j) * R});
            const complex_t* a = y + std::size_t(k1) * R;
            for (int k2 = 0; k2 < R; ++k2) {
                complex_t* d = x + k1 + std::size_t(M) * k2;
                const __m256d p = _mm256_set_pd(a[R + k2].Im, a[R + k2].Re, a[k2].Im, a[k2].Re);
                const __m256d q = _mm256_set_pd(a[3 * R + k2].Im, a[3 * R + k2].Re, a[2 * R + k2].Im, a[2 * R + k2].Re);
                _mm256_stream_pd(&d[0].Re, p);
                _mm256_stream_pd(&d[2].Re, q);
            }
        }
        _mm_sfence();
    }
};

int main(int argc, char** argv)
{
    mallopt(M_MMAP_THRESHOLD, 1 << 20);
    omp_set_num_threads(1);
    const int logn = std::atoi(argv[1]), logm = std::atoi(argv[2]);
    const std::string state = argv[3];
    const int reps = argc > 4 ? std::atoi(argv[4]) : 7;
    if (state == "scatter") scatter(8.0);
    else if (state == "contiguous") contiguous();
    const int N = 1 << logn;
    complex_t* src = alloc(N);
    complex_t* x = alloc(N);
    complex_t* y = alloc(N);
    complex_t* ref = alloc(N);
    for (int i = 0; i < N; ++i) src[i] = complex_t(std::sin(i * 0.37), std::cos(i * 0.11));
    auto lib = OTFFT::Factory::createComplexFFT(N);
    std::memcpy(ref, src, sizeof(complex_t) * N);
    lib->fwd0(OTFFT::complex_vector{ref});

    double sign = -1;
    FourStep fs(logn, logm, sign);
    std::memcpy(x, src, sizeof(complex_t) * N);
    fs.run(x, y);
    double err = 0, mag = 0;
    for (int i = 0; i < N; ++i) {
        err = std::max(err, std::hypot(x[i].Re - ref[i].Re, x[i].Im - ref[i].Im));
        mag = std::max(mag, std::hypot(ref[i].Re, ref[i].Im));
    }
    if (err / mag > 1e-9) {   // try the other sign
        FourStep f2(logn, logm, -sign);
        std::memcpy(x, src, sizeof(complex_t) * N);
        f2.run(x, y);
        double e2 = 0;
        for (int i = 0; i < N; ++i) e2 = std::max(e2, std::hypot(x[i].Re - ref[i].Re, x[i].Im - ref[i].Im));
        std::printf("# sign -1 rel err %.2e, sign +1 rel err %.2e\n", err / mag, e2 / mag);
        return 1;
    }

    std::vector<double> tl, tf;
    for (int r = 0; r < reps; ++r) {
        std::memcpy(x, src, sizeof(complex_t) * N);
        auto t0 = std::chrono::steady_clock::now();
        lib->fwd0(OTFFT::complex_vector{x});
        auto t1 = std::chrono::steady_clock::now();
        std::memcpy(x, src, sizeof(complex_t) * N);
        auto t2 = std::chrono::steady_clock::now();
        fs.run(x, y);
        auto t3 = std::chrono::steady_clock::now();
        tl.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        tf.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
    }
    std::sort(tl.begin(), tl.end());
    std::sort(tf.begin(), tf.end());
    std::printf("logn %d logm %d %-10s lib %.1f ms  fourstep %.1f ms  ratio %.3f  rel err %.1e\n", logn, logm,
                state.c_str(), tl[reps / 2], tf[reps / 2], tf[reps / 2] / tl[reps / 2], err / mag);
}
