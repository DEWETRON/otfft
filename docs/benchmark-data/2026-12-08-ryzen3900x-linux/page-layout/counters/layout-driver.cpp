// The counter runs of D53: times the complex FFT of N (OTFFT AVX2, fwd) after preparing the free memory.
// usage: layout-driver N iters state; state 0: nothing, 1: like --contiguous, 2: like --fragment 8, 3: like --scatter 8
// perf stat -x, -e cycles,dTLB-load-misses,l2_cache_req_stat.ic_dc_miss_in_l2 with iters 2 and 22; the difference / 20
// is the count per transform (ps-STATE-ITERS.txt).
#include "otfft.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <vector>
#include <random>
#include <algorithm>
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    const int n = std::atoi(argv[1]), iters = std::atoi(argv[2]), state = std::atoi(argv[3]);
    if (state == 1) {
        std::ifstream in("/proc/buddyinfo"); std::string line; size_t small = 0;
        while (std::getline(in, line)) { std::istringstream ls(line); std::string a, b, c, d; ls >> a >> b >> c >> d; unsigned long long k; for (int o = 0; ls >> k; ++o) if (o < 9) small += k * (size_t(4096) << o); }
        size_t bytes = small + (size_t(64) << 20);
        char* m = static_cast<char*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        madvise(m, bytes, MADV_NOHUGEPAGE); std::memset(m, 1, bytes);
    } else if (state == 2 || state == 3) {
        size_t bytes = size_t(8) << 30;
        char* m = static_cast<char*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        madvise(m, bytes, MADV_NOHUGEPAGE); std::memset(m, 1, bytes);
        if (state == 2) { for (size_t o = 0; o < bytes; o += 8192) madvise(m + o, 4096, MADV_DONTNEED); }
        else {
            std::vector<size_t> ord(bytes / 4096); for (size_t i = 0; i < ord.size(); i++) ord[i] = i;
            std::shuffle(ord.begin(), ord.end(), std::mt19937_64(53));
            for (size_t i = 0; i < ord.size() / 2; i++) madvise(m + ord[i] * 4096, 4096, MADV_DONTNEED);
        }
    }
    auto f = OTFFT::Factory::createComplexFFT(n, OTFFT::OptimizationType::OPTIMIZED_FFT_AVX2);
    OTFFT::complex_t* x = static_cast<OTFFT::complex_t*>(std::aligned_alloc(64, size_t(n) * 16));
    for (int i = 0; i < n; i++) x[i] = OTFFT::complex_t(std::sin(0.001 * i), 0.5);
    double best = 1e30;
    for (int k = 0; k < iters; k++) { double t = now(); f->fwd(OTFFT::complex_vector{x}); best = std::min(best, now() - t); }
    std::printf("state=%d n=%d best %.1f ms\n", state, n, best);
}
