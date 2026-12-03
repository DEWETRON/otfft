#include "otfft.h"

#include <fftw3.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <signal.h>
#include <sys/time.h>
#include <ucontext.h>
#include <dlfcn.h>

namespace
{
    using Clock = std::chrono::steady_clock;
    using Complex = OTFFT::complex_t;
    volatile double sink = 0;
    constexpr int maxSamples = 60000;
    volatile sig_atomic_t sampleCount = 0;
    volatile std::uintptr_t sampleAddresses[maxSamples];

    void sample(int, siginfo_t*, void* context)
    {
        const sig_atomic_t index = sampleCount;
        if (index < maxSamples)
        {
            const auto* state = static_cast<ucontext_t*>(context);
            sampleAddresses[index] = static_cast<std::uintptr_t>(state->uc_mcontext.gregs[REG_RIP]);
            sampleCount = index + 1;
        }
    }

    struct Buffer
    {
        Complex* data;
        explicit Buffer(std::size_t n) : data(static_cast<Complex*>(fftw_malloc(n * sizeof(Complex))))
        {
            if (!data) { std::fprintf(stderr, "allocation failed\n"); std::exit(1); }
        }
        ~Buffer() { fftw_free(data); }
        Buffer(const Buffer&) = delete;
        Buffer& operator=(const Buffer&) = delete;
    };

    template <class F>
    double measure(F run, int reps)
    {
        std::vector<double> samples;
        for (int s = 0; s < 11; ++s)
        {
            double elapsed = 0;
            for (int r = 0; r < reps; ++r)
                elapsed += run(r);
            samples.push_back(elapsed / reps);
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    }

    double elapsedUs(Clock::time_point start)
    {
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }

    void check(const Complex* got, const Complex* expected, std::size_t n)
    {
        double diff = 0, norm = 0;
        for (std::size_t i = 0; i < n; ++i)
        {
            const double re = got[i].Re - expected[i].Re;
            const double im = got[i].Im - expected[i].Im;
            diff += re * re + im * im;
            norm += expected[i].Re * expected[i].Re + expected[i].Im * expected[i].Im;
        }
        const double error = std::sqrt(diff / norm);
        if (!(error < 1e-10))
        {
            std::fprintf(stderr, "FFT validation failed: %.4g\n", error);
            std::exit(1);
        }
    }
}

int main(int argc, char** argv)
{
    if (argc != 4)
    {
        std::fprintf(stderr, "usage: measure <18|20> <tuning-file> <benchmark|profile|plan>\n");
        return 1;
    }
    const int log_n = std::atoi(argv[1]);
    const std::string mode(argv[3]);
    if ((log_n != 18 && log_n != 20) ||
        (mode != "benchmark" && mode != "profile" && mode != "plan"))
    {
        std::fprintf(stderr, "invalid length or mode\n");
        return 1;
    }
    const std::size_t n = std::size_t(1) << log_n;
    const std::size_t bytes = n * sizeof(Complex);
    omp_set_num_threads(1);
    std::string error;
    if (!OTFFT::loadTuningFile(argv[2], error))
    {
        std::fprintf(stderr, "tuning file: %s\n", error.c_str());
        return 1;
    }
    Buffer input(n), otwork(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        input.data[i].Re = std::sin(i * 0.001) + std::cos(i * 0.000037);
        input.data[i].Im = std::cos(i * 0.0013) - std::sin(i * 0.000023);
    }
    auto otfft = OTFFT::Factory::createComplexFFT(static_cast<int>(n),
                                                  OTFFT::OptimizationType::OPTIMIZED_FFT_AVX2);
    if (!otfft) { std::fprintf(stderr, "OTFFT plan failed\n"); return 1; }

    if (mode == "profile")
    {
        struct sigaction action = {};
        action.sa_sigaction = sample;
        action.sa_flags = SA_SIGINFO;
        sigemptyset(&action.sa_mask);
        if (sigaction(SIGPROF, &action, nullptr) != 0)
        {
            std::perror("sigaction");
            return 1;
        }
        struct itimerval timer = {};
        timer.it_value.tv_usec = 1000;
        timer.it_interval.tv_usec = 1000;
        if (setitimer(ITIMER_PROF, &timer, nullptr) != 0)
        {
            std::perror("setitimer");
            return 1;
        }
        const auto start = Clock::now();
        int count = 0;
        do
        {
            std::memcpy(otwork.data, input.data, bytes);
            otfft->fwd0(OTFFT::complex_vector{otwork.data});
            ++count;
        } while (std::chrono::duration<double>(Clock::now() - start).count() < 25);
        timer = {};
        if (setitimer(ITIMER_PROF, &timer, nullptr) != 0)
        {
            std::perror("setitimer");
            return 1;
        }
        sink = otwork.data[0].Re;
        std::fprintf(stderr, "log2N=%d transforms=%d samples=%d\n", log_n, count, int(sampleCount));
        for (int i = 0; i < sampleCount; ++i)
        {
            const auto address = static_cast<std::uintptr_t>(sampleAddresses[i]);
            Dl_info info = {};
            const bool found = dladdr(reinterpret_cast<const void*>(address), &info) != 0;
            std::printf("0x%zx\t%s\t%s\n", static_cast<std::size_t>(address),
                        found && info.dli_fname ? info.dli_fname : "?",
                        found && info.dli_sname ? info.dli_sname : "?");
        }
        return 0;
    }

    Buffer fftwork(n), out(n), reference(n);
    fftw_set_timelimit(10.0);
    auto* in = reinterpret_cast<fftw_complex*>(input.data);
    auto* work = reinterpret_cast<fftw_complex*>(fftwork.data);
    auto* result = reinterpret_cast<fftw_complex*>(out.data);
    fftw_plan inplace = fftw_plan_dft_1d(static_cast<int>(n), work, work, FFTW_FORWARD, FFTW_MEASURE);
    fftw_plan outplace = fftw_plan_dft_1d(static_cast<int>(n), in, result, FFTW_FORWARD, FFTW_MEASURE);
    if (!inplace || !outplace) { std::fprintf(stderr, "FFTW plan failed\n"); return 1; }

    // FFTW_MEASURE may overwrite its planning arrays.
    for (std::size_t i = 0; i < n; ++i)
    {
        input.data[i].Re = std::sin(i * 0.001) + std::cos(i * 0.000037);
        input.data[i].Im = std::cos(i * 0.0013) - std::sin(i * 0.000023);
    }
    fftw_execute(outplace);
    std::memcpy(reference.data, out.data, bytes);
    std::memcpy(otwork.data, input.data, bytes);
    otfft->fwd0(OTFFT::complex_vector{otwork.data});
    check(otwork.data, reference.data, n);
    std::memcpy(fftwork.data, input.data, bytes);
    fftw_execute(inplace);
    check(fftwork.data, reference.data, n);

    if (mode == "plan")
    {
        std::printf("in-place:\n");
        fftw_print_plan(inplace);
        std::printf("\nout-of-place:\n");
        fftw_print_plan(outplace);
        std::printf("\n");
        fftw_destroy_plan(inplace);
        fftw_destroy_plan(outplace);
        return 0;
    }

    const int reps = log_n == 18 ? 20 : 6;
    const double copy = measure([&](int r) {
        const auto t = Clock::now();
        std::memcpy(otwork.data, input.data, bytes);
        const double dt = elapsedUs(t);
        sink = otwork.data[static_cast<std::size_t>(r)].Re;
        return dt;
    }, reps);
    const double ot_only = measure([&](int) {
        std::memcpy(otwork.data, input.data, bytes);
        const auto t = Clock::now();
        otfft->fwd0(OTFFT::complex_vector{otwork.data});
        return elapsedUs(t);
    }, reps);
    const double ot_copy = measure([&](int) {
        const auto t = Clock::now();
        std::memcpy(otwork.data, input.data, bytes);
        otfft->fwd0(OTFFT::complex_vector{otwork.data});
        return elapsedUs(t);
    }, reps);
    const double fft_in_only = measure([&](int) {
        std::memcpy(fftwork.data, input.data, bytes);
        const auto t = Clock::now();
        fftw_execute(inplace);
        return elapsedUs(t);
    }, reps);
    const double fft_in_copy = measure([&](int) {
        const auto t = Clock::now();
        std::memcpy(fftwork.data, input.data, bytes);
        fftw_execute(inplace);
        return elapsedUs(t);
    }, reps);
    const double fft_out = measure([&](int) {
        const auto t = Clock::now();
        fftw_execute(outplace);
        return elapsedUs(t);
    }, reps);

    std::printf("log2N,copy_us,otfft_inplace_us,otfft_copy_fft_us,fftw_inplace_us,fftw_copy_fft_us,fftw_outplace_us\n");
    std::printf("%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                log_n, copy, ot_only, ot_copy, fft_in_only, fft_in_copy, fft_out);
    fftw_destroy_plan(inplace);
    fftw_destroy_plan(outplace);
}
