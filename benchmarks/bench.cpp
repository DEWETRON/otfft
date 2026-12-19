// OTFFT benchmark: compares OTFFT with FFTW, PocketFFT, KissFFT and, on Apple systems, Accelerate.
//
// What is timed (see docs/benchmarks.md):
//   * one forward, unnormalised transform of a given input, plan already built
//     (round trip: forward and inverse)
//   * every library gets the same input handling (D37), in two modes:
//       fresh     before each run the calling thread copies the input into the
//                 buffer the library reads; the time includes that copy, whose
//                 own time is reported in the column copy_ns
//       resident  the input is not written between runs. A transform in place
//                 destroys its input, so it is refilled once every
//                 kRefillInterval runs, which also keeps the values finite
//   * FFTW plans each case from an empty wisdom, without a time limit unless
//     --fftw-time-limit sets one
// Every result is checked against PocketFFT before it is timed; a library that
// gets a wrong answer for a case is reported as invalid and not timed.

#include "otfft.h"

#include "kiss_fft.h"
#include "kiss_fftr.h"

#include "pocketfft_hdronly.h"

#ifdef HAVE_FFTW
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <fftw3.h>
#endif

#ifdef HAVE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace
{

// RoundTrip: complex forward + inverse of the same data, as in the benchmark
// on the upstream OTFFT page (cost = DFT + IDFT).
enum class Kind { Complex, Real, DCT, RoundTrip };

const char* kindName(Kind k)
{
    switch (k)
    {
    case Kind::Complex: return "complex";
    case Kind::Real: return "real";
    case Kind::DCT: return "dct";
    case Kind::RoundTrip: return "roundtrip";
    }
    return "?";
}

// Number of doubles in the input and in the output of a transform.
std::size_t inputDoubles(Kind k, std::size_t n)
{
    return (k == Kind::Complex || k == Kind::RoundTrip) ? 2 * n : n;
}
std::size_t outputDoubles(Kind k, std::size_t n)
{
    switch (k)
    {
    case Kind::Complex:
    case Kind::RoundTrip: return 2 * n;
    case Kind::Real: return 2 * (n / 2 + 1);
    case Kind::DCT: return n;
    }
    return 0;
}

// Conventional operation counts (as in benchFFT), so MFLOPS are comparable.
double equivalentFlops(Kind k, std::size_t n)
{
    const double nl = static_cast<double>(n) * std::log2(static_cast<double>(n));
    switch (k)
    {
    case Kind::Complex: return 5.0 * nl;
    case Kind::RoundTrip: return 10.0 * nl;
    default: return 2.5 * nl;
    }
}

template <class T>
struct AlignedBuf
{
    T* p = nullptr;
    AlignedBuf() = default;
    explicit AlignedBuf(std::size_t count) { reset(count); }
    ~AlignedBuf() { release(); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    void reset(std::size_t count)
    {
        release();
        std::size_t bytes = (count * sizeof(T) + 63) / 64 * 64 + 64;
#ifdef _MSC_VER
        p = static_cast<T*>(_aligned_malloc(bytes, 64));
#else
        void* mem = nullptr;
        if (posix_memalign(&mem, 64, bytes) != 0)
        {
            mem = nullptr;
        }
        p = static_cast<T*>(mem);
#endif
        std::memset(p, 0, bytes);
    }
    void release()
    {
#ifdef _MSC_VER
        _aligned_free(p);
#else
        std::free(p);
#endif
        p = nullptr;
    }
    T* get() const { return p; }
};

// ---------------------------------------------------------------------------
// Adapters: one per library (and per OTFFT backend)
// ---------------------------------------------------------------------------

class Adapter
{
public:
    virtual ~Adapter() = default;
    virtual std::string name() const = 0;
    virtual bool supports(Kind k, std::size_t n) const = 0;
    // Build the plan and buffers. Must not be called twice without teardown().
    virtual void setup(Kind k, std::size_t n) = 0;
    virtual void teardown() = 0;
    // The buffer of inputDoubles() values that run() reads. The harness writes the input into
    // it, the same way for every library.
    virtual double* inputBuffer() = 0;
    // Writes the input into inputBuffer(). Only a library with a data layout of its own replaces
    // the plain copy; the time of this call is what the column copy_ns reports.
    virtual void load(const double* src, std::size_t count)
    {
        std::memcpy(inputBuffer(), src, count * sizeof(double));
    }
    // One transform of the data in inputBuffer(). Nothing is copied into that buffer here.
    virtual void run() = 0;
    // True if run() overwrites inputBuffer() (a transform in place).
    virtual bool destroysInput() const { return false; }
    // Copy the output out. `out` has outputDoubles() values.
    virtual void result(double* out) = 0;
    // Number of threads the library actually uses with the requested count.
    virtual int effectiveThreads(int requested) const { (void)requested; return 1; }
};

// ----- OTFFT --------------------------------------------------------------

#ifndef OTFFT_UPSTREAM
class OtfftAdapter : public Adapter
{
public:
    OtfftAdapter(std::string label, OTFFT::OptimizationType type, bool bluestein, bool threaded)
        : m_label(std::move(label)), m_type(type), m_bluestein(bluestein), m_threaded(threaded) {}

    std::string name() const override { return m_label; }

    bool supports(Kind k, std::size_t n) const override
    {
        if (m_bluestein && (k != Kind::Complex || (n & (n - 1)) == 0))
        {
            return false; // Bluestein is for lengths the mixed radix does not like
        }
        if (k != Kind::Complex && (n % 2) != 0)
        {
            return false; // OTFFT real transforms need an even length
        }
        return n >= 2;
    }

    void setup(Kind k, std::size_t n) override
    {
        m_kind = k;
        m_n = n;
        const int len = static_cast<int>(n);
        switch (k)
        {
        case Kind::Complex:
        case Kind::RoundTrip:
            m_cfft = m_bluestein ? OTFFT::Factory::createBluesteinFFT(len, m_type)
                                 : OTFFT::Factory::createComplexFFT(len, m_type);
            m_work.reset(2 * n);
            break;
        case Kind::Real:
            m_rfft = OTFFT::Factory::createRealFFT(len, m_type);
            m_in.reset(n);
            m_work.reset(2 * (n + 2)); // spectrum, N/2+1 complex values
            break;
        case Kind::DCT:
            m_dct = OTFFT::Factory::createDCT(len, m_type);
            m_work.reset(n);
            break;
        }
    }

    void teardown() override
    {
        m_cfft.reset();
        m_rfft.reset();
        m_dct.reset();
    }

    // complex, round trip and DCT work in place, the real FFT reads m_in and writes m_work
    double* inputBuffer() override { return m_kind == Kind::Real ? m_in.get() : m_work.get(); }

    void run() override
    {
        switch (m_kind)
        {
        case Kind::RoundTrip:
            // fwd scales by 1/N and inv does not: the data comes back unchanged
            m_cfft->fwd(reinterpret_cast<OTFFT::complex_t*>(m_work.get()));
            m_cfft->inv(reinterpret_cast<OTFFT::complex_t*>(m_work.get()));
            break;
        case Kind::Complex:
            m_cfft->fwd0(reinterpret_cast<OTFFT::complex_t*>(m_work.get()));
            break;
        case Kind::Real:
            m_rfft->fwd0(m_in.get(), reinterpret_cast<OTFFT::complex_t*>(m_work.get()));
            break;
        case Kind::DCT:
            m_dct->fwd0(m_work.get());
            break;
        }
    }

    // the round trip gives its input back (up to rounding), so it may be repeated
    bool destroysInput() const override { return m_kind == Kind::Complex || m_kind == Kind::DCT; }

    void result(double* out) override
    {
        std::memcpy(out, m_work.get(), outputDoubles(m_kind, m_n) * sizeof(double));
    }

    int effectiveThreads(int requested) const override { return m_threaded ? requested : 1; }

private:
    std::string m_label;
    OTFFT::OptimizationType m_type;
    bool m_bluestein;
    bool m_threaded;
    Kind m_kind = Kind::Complex;
    std::size_t m_n = 0;
    AlignedBuf<double> m_in, m_work;
    OTFFT::ComplexFFTPtr m_cfft{nullptr};
    OTFFT::RealFFTPtr m_rfft{nullptr};
    OTFFT::RealDCTPtr m_dct{nullptr};
};
#else
// Upstream OTFFT (for example 11.6e), compiled in its own executable because it
// uses the same namespace as this repository's OTFFT. Same calls, same method.
class UpstreamAdapter : public Adapter
{
public:
    UpstreamAdapter(std::string label, bool bluestein) : m_label(std::move(label)), m_bluestein(bluestein) {}

    std::string name() const override { return m_label; }

    bool supports(Kind k, std::size_t n) const override
    {
        if (m_bluestein && (k != Kind::Complex || (n & (n - 1)) == 0))
        {
            return false;
        }
        if (k != Kind::Complex && k != Kind::RoundTrip && (n % 2) != 0)
        {
            return false;
        }
        return n >= 2;
    }

    void setup(Kind k, std::size_t n) override
    {
        m_kind = k;
        m_n = n;
        switch (k)
        {
        case Kind::Complex:
        case Kind::RoundTrip:
            if (m_bluestein)
            {
                m_bst.reset(new OTFFT::Bluestein(static_cast<int>(n)));
            }
            else
            {
                m_fft.reset(new OTFFT::FFT(static_cast<int>(n)));
            }
            m_work.reset(2 * n);
            break;
        case Kind::Real:
            m_rfft.reset(new OTFFT::RFFT(static_cast<int>(n)));
            m_in.reset(n);
            m_work.reset(2 * (n + 2));
            break;
        case Kind::DCT:
            m_dct.reset(new OTFFT::DCT(static_cast<int>(n)));
            m_work.reset(n);
            break;
        }
    }

    void teardown() override
    {
        m_fft.reset();
        m_bst.reset();
        m_rfft.reset();
        m_dct.reset();
    }

    double* inputBuffer() override { return m_kind == Kind::Real ? m_in.get() : m_work.get(); }

    void run() override
    {
        OTFFT::complex_t* cw = reinterpret_cast<OTFFT::complex_t*>(m_work.get());
        switch (m_kind)
        {
        case Kind::RoundTrip:
            m_fft->fwd(cw); // scales by 1/N, inv does not: data comes back unchanged
            m_fft->inv(cw);
            break;
        case Kind::Complex:
            if (m_bluestein)
            {
                m_bst->fwd0(cw);
            }
            else
            {
                m_fft->fwd0(cw);
            }
            break;
        case Kind::Real:
            m_rfft->fwd0(m_in.get(), cw);
            break;
        case Kind::DCT:
            m_dct->fwd0(m_work.get());
            break;
        }
    }

    bool destroysInput() const override { return m_kind == Kind::Complex || m_kind == Kind::DCT; }

    void result(double* out) override
    {
        std::memcpy(out, m_work.get(), outputDoubles(m_kind, m_n) * sizeof(double));
    }

    int effectiveThreads(int requested) const override { return requested; }

private:
    std::string m_label;
    bool m_bluestein;
    Kind m_kind = Kind::Complex;
    std::size_t m_n = 0;
    AlignedBuf<double> m_in, m_work;
    std::unique_ptr<OTFFT::FFT> m_fft;
    std::unique_ptr<OTFFT::Bluestein> m_bst;
    std::unique_ptr<OTFFT::RFFT> m_rfft;
    std::unique_ptr<OTFFT::DCT> m_dct;
};
#endif

// ----- PocketFFT (also the reference) ---------------------------------------

class PocketAdapter : public Adapter
{
public:
    std::string name() const override { return "PocketFFT"; }
    bool supports(Kind k, std::size_t n) const override
    {
        (void)k;
        return n >= 2;
    }
    void setup(Kind k, std::size_t n) override
    {
        m_kind = k;
        m_n = n;
        m_in.reset(inputDoubles(k, n));
        m_out.reset(outputDoubles(k, n));
        m_out2.reset(outputDoubles(k, n));
        // warm the plan cache so that planning is not part of the first run
        run();
    }
    void teardown() override {}
    double* inputBuffer() override { return m_in.get(); }
    void run() override
    {
        using namespace pocketfft;
        const shape_t shape{m_n};
        switch (m_kind)
        {
        case Kind::RoundTrip:
            c2c(shape, stride_t{sizeof(std::complex<double>)}, stride_t{sizeof(std::complex<double>)},
                shape_t{0}, FORWARD, reinterpret_cast<const std::complex<double>*>(m_in.get()),
                reinterpret_cast<std::complex<double>*>(m_out.get()), 1.0);
            c2c(shape, stride_t{sizeof(std::complex<double>)}, stride_t{sizeof(std::complex<double>)},
                shape_t{0}, BACKWARD, reinterpret_cast<const std::complex<double>*>(m_out.get()),
                reinterpret_cast<std::complex<double>*>(m_out2.get()), 1.0);
            break;
        case Kind::Complex:
            c2c(shape, stride_t{sizeof(std::complex<double>)}, stride_t{sizeof(std::complex<double>)},
                shape_t{0}, FORWARD, reinterpret_cast<const std::complex<double>*>(m_in.get()),
                reinterpret_cast<std::complex<double>*>(m_out.get()), 1.0);
            break;
        case Kind::Real:
            r2c(shape, stride_t{sizeof(double)}, stride_t{sizeof(std::complex<double>)}, 0, FORWARD,
                m_in.get(), reinterpret_cast<std::complex<double>*>(m_out.get()), 1.0);
            break;
        case Kind::DCT:
            dct(shape, stride_t{sizeof(double)}, stride_t{sizeof(double)}, shape_t{0}, 2, m_in.get(),
                m_out.get(), 1.0, false);
            break;
        }
    }
    void result(double* out) override
    {
        const double* src = m_kind == Kind::RoundTrip ? m_out2.get() : m_out.get();
        std::memcpy(out, src, outputDoubles(m_kind, m_n) * sizeof(double));
    }

private:
    Kind m_kind = Kind::Complex;
    std::size_t m_n = 0;
    AlignedBuf<double> m_in, m_out, m_out2;
};

// ----- KissFFT --------------------------------------------------------------

class KissAdapter : public Adapter
{
public:
    std::string name() const override { return "KissFFT"; }
    bool supports(Kind k, std::size_t n) const override
    {
        if (k == Kind::DCT)
        {
            return false;
        }
        if (k == Kind::Real && (n % 2) != 0)
        {
            return false;
        }
        return n >= 2;
    }
    void setup(Kind k, std::size_t n) override
    {
        m_kind = k;
        m_n = n;
        m_in.reset(inputDoubles(k, n));
        m_out.reset(outputDoubles(k, n));
        if (k == Kind::Complex || k == Kind::RoundTrip)
        {
            m_cfg = kiss_fft_alloc(static_cast<int>(n), 0, nullptr, nullptr);
            m_icfg = kiss_fft_alloc(static_cast<int>(n), 1, nullptr, nullptr);
            m_out2.reset(2 * n);
        }
        else
        {
            m_rcfg = kiss_fftr_alloc(static_cast<int>(n), 0, nullptr, nullptr);
        }
    }
    void teardown() override
    {
        std::free(m_cfg);
        std::free(m_icfg);
        std::free(m_rcfg);
        m_icfg = nullptr;
        m_cfg = nullptr;
        m_rcfg = nullptr;
    }
    double* inputBuffer() override { return m_in.get(); }
    void run() override
    {
        if (m_kind == Kind::RoundTrip)
        {
            kiss_fft(m_cfg, reinterpret_cast<const kiss_fft_cpx*>(m_in.get()),
                     reinterpret_cast<kiss_fft_cpx*>(m_out.get()));
            kiss_fft(m_icfg, reinterpret_cast<const kiss_fft_cpx*>(m_out.get()),
                     reinterpret_cast<kiss_fft_cpx*>(m_out2.get()));
        }
        else if (m_kind == Kind::Complex)
        {
            kiss_fft(m_cfg, reinterpret_cast<const kiss_fft_cpx*>(m_in.get()),
                     reinterpret_cast<kiss_fft_cpx*>(m_out.get()));
        }
        else
        {
            kiss_fftr(m_rcfg, m_in.get(), reinterpret_cast<kiss_fft_cpx*>(m_out.get()));
        }
    }
    void result(double* out) override
    {
        const double* src = m_kind == Kind::RoundTrip ? m_out2.get() : m_out.get();
        std::memcpy(out, src, outputDoubles(m_kind, m_n) * sizeof(double));
    }

private:
    Kind m_kind = Kind::Complex;
    std::size_t m_n = 0;
    AlignedBuf<double> m_in, m_out, m_out2;
    kiss_fft_cfg m_cfg = nullptr;
    kiss_fft_cfg m_icfg = nullptr;
    kiss_fftr_cfg m_rcfg = nullptr;
};

// ----- FFTW -----------------------------------------------------------------

#ifdef HAVE_FFTW
class FftwAdapter : public Adapter
{
public:
    FftwAdapter(std::string label, unsigned flags, bool threaded)
        : m_label(std::move(label)), m_flags(flags), m_threaded(threaded) {}

    std::string name() const override { return m_label; }
    bool supports(Kind k, std::size_t n) const override
    {
        (void)k;
        return n >= 2;
    }
    void setup(Kind k, std::size_t n) override
    {
        m_kind = k;
        m_n = n;
        m_in = static_cast<double*>(fftw_malloc(inputDoubles(k, n) * sizeof(double)));
        m_out = static_cast<double*>(fftw_malloc(outputDoubles(k, n) * sizeof(double)));
        std::memset(m_in, 0, inputDoubles(k, n) * sizeof(double));
        std::memset(m_out, 0, outputDoubles(k, n) * sizeof(double));
        const int len = static_cast<int>(n);
        // Without this, FFTW-estimate would reuse the plan that FFTW-measure found for the same
        // case just before (D37).
        fftw_forget_wisdom();
#ifdef HAVE_FFTW_OMP
        fftw_plan_with_nthreads(m_threaded ? s_threads : 1);
#endif
        switch (k)
        {
        case Kind::RoundTrip:
            m_out2 = static_cast<double*>(fftw_malloc(2 * n * sizeof(double)));
            std::memset(m_out2, 0, 2 * n * sizeof(double));
            m_plan = fftw_plan_dft_1d(len, reinterpret_cast<fftw_complex*>(m_in),
                                      reinterpret_cast<fftw_complex*>(m_out), FFTW_FORWARD, m_flags);
            m_plan2 = fftw_plan_dft_1d(len, reinterpret_cast<fftw_complex*>(m_out),
                                       reinterpret_cast<fftw_complex*>(m_out2), FFTW_BACKWARD, m_flags);
            break;
        case Kind::Complex:
            m_plan = fftw_plan_dft_1d(len, reinterpret_cast<fftw_complex*>(m_in),
                                      reinterpret_cast<fftw_complex*>(m_out), FFTW_FORWARD, m_flags);
            break;
        case Kind::Real:
            m_plan = fftw_plan_dft_r2c_1d(len, m_in, reinterpret_cast<fftw_complex*>(m_out), m_flags);
            break;
        case Kind::DCT:
            m_plan = fftw_plan_r2r_1d(len, m_in, m_out, FFTW_REDFT10, m_flags);
            break;
        }
        if (!m_plan || (k == Kind::RoundTrip && !m_plan2))
        {
            std::fprintf(stderr, "FFTW could not plan %s n=%zu\n", kindName(k), n);
            std::exit(2);
        }
    }
    void teardown() override
    {
        if (m_plan)
        {
            fftw_destroy_plan(m_plan);
        }
        if (m_plan2)
        {
            fftw_destroy_plan(m_plan2);
        }
        m_plan = nullptr;
        m_plan2 = nullptr;
        fftw_free(m_in);
        fftw_free(m_out);
        fftw_free(m_out2);
        m_in = m_out = m_out2 = nullptr;
    }
    double* inputBuffer() override { return m_in; }
    void run() override
    {
        fftw_execute(m_plan);
        if (m_plan2)
        {
            fftw_execute(m_plan2);
        }
    }
    void result(double* out) override
    {
        const double* src = m_kind == Kind::RoundTrip ? m_out2 : m_out;
        std::memcpy(out, src, outputDoubles(m_kind, m_n) * sizeof(double));
    }
    int effectiveThreads(int requested) const override
    {
#ifdef HAVE_FFTW_OMP
        return m_threaded ? requested : 1;
#else
        (void)requested;
        return 1;
#endif
    }

    static int s_threads;

private:
    std::string m_label;
    unsigned m_flags;
    bool m_threaded;
    Kind m_kind = Kind::Complex;
    std::size_t m_n = 0;
    double* m_in = nullptr;
    double* m_out = nullptr;
    double* m_out2 = nullptr;
    fftw_plan m_plan = nullptr;
    fftw_plan m_plan2 = nullptr;
};
int FftwAdapter::s_threads = 1;
#endif

// ----- Accelerate (vDSP) ---------------------------------------------------

#ifdef HAVE_ACCELERATE
// vDSP transforms "split complex" data: real and imaginary parts in two arrays; of real input the
// even and the odd elements. Two variants:
//   Accelerate        input and output in the layout of the other libraries (interleaved complex,
//                     plain real array, N/2 + 1 bins); run() includes the conversions
//   Accelerate-split  vDSP's own layout on both sides; run() is the transform alone and load()
//                     splits the input
// Both transform in place with vDSP_DFT_ExecuteD, which Apple recommends over vDSP_fft_* and which was
// not slower on an M4 (docs/benchmarks.md). The forward real transform gives twice the DFT; the
// factor is taken out in result(), outside the timed part. vDSP has no double precision DCT.
class AccelerateAdapter : public Adapter
{
public:
    explicit AccelerateAdapter(bool split) : m_split(split) {}

    std::string name() const override { return m_split ? "Accelerate-split" : "Accelerate"; }
    bool supports(Kind k, std::size_t n) const override
    {
        if (k == Kind::DCT || n < 4)
        {
            return false;
        }
        // 2^k, and 3, 5 or 15 times 2^k with k >= 4 (vDSP.h); real lengths likewise
        std::size_t odd = n;
        while (odd % 2 == 0)
        {
            odd /= 2;
        }
        return odd == 1 || ((odd == 3 || odd == 5 || odd == 15) && n / odd >= 16);
    }
    void setup(Kind k, std::size_t n) override
    {
        m_kind = k;
        m_n = n;
        m_half = k == Kind::Real ? n / 2 : n;
        m_work.reset(2 * m_half + kGap);
        m_z.realp = m_work.get();
        m_z.imagp = m_work.get() + m_half + kGap;
        if (k == Kind::Real)
        {
            m_dft = vDSP_DFT_zrop_CreateSetupD(nullptr, n, vDSP_DFT_FORWARD);
        }
        else
        {
            m_dft = vDSP_DFT_zop_CreateSetupD(nullptr, n, vDSP_DFT_FORWARD);
            m_idft = vDSP_DFT_zop_CreateSetupD(m_dft, n, vDSP_DFT_INVERSE);
        }
        if (!m_dft || (k != Kind::Real && !m_idft))
        {
            std::fprintf(stderr, "Accelerate could not plan %s n=%zu\n", kindName(k), n);
            std::exit(2);
        }
        if (!m_split)
        {
            m_in.reset(inputDoubles(k, n));
            m_out.reset(outputDoubles(k, n));
        }
    }
    void teardown() override
    {
        if (m_idft)
        {
            vDSP_DFT_DestroySetupD(m_idft);
        }
        if (m_dft)
        {
            vDSP_DFT_DestroySetupD(m_dft);
        }
        m_dft = m_idft = nullptr;
    }
    double* inputBuffer() override { return m_split ? m_work.get() : m_in.get(); }
    bool destroysInput() const override { return m_split; }
    void load(const double* src, std::size_t count) override
    {
        if (m_split)
        {
            toSplit(src);
        }
        else
        {
            Adapter::load(src, count);
        }
    }
    void run() override
    {
        if (!m_split)
        {
            toSplit(m_in.get());
        }
        transform(m_dft);
        if (m_kind == Kind::RoundTrip)
        {
            transform(m_idft);
        }
        if (!m_split)
        {
            fromSplit(m_out.get());
        }
    }
    void result(double* out) override
    {
        if (m_split)
        {
            fromSplit(out);
        }
        else
        {
            std::memcpy(out, m_out.get(), outputDoubles(m_kind, m_n) * sizeof(double));
        }
        if (m_kind == Kind::Real)
        {
            for (std::size_t i = 0; i < outputDoubles(m_kind, m_n); ++i)
            {
                out[i] *= 0.5;
            }
        }
    }

private:
    // Doubles between the real and the imaginary parts. Without a gap they lie a power of two apart and
    // vDSP was up to 1.46x slower on an M4; 1096 (8 KB + 576 bytes) was the fastest of 0, 72 and 1096.
    static constexpr std::size_t kGap = 1096;

    void toSplit(const double* src)
    {
        vDSP_ctozD(reinterpret_cast<const DSPDoubleComplex*>(src), 2, &m_z, 1, m_half);
    }
    void fromSplit(double* out)
    {
        vDSP_ztocD(&m_z, 1, reinterpret_cast<DSPDoubleComplex*>(out), 2, m_half);
        if (m_kind == Kind::Real)
        {
            // bin N/2 is stored as the imaginary part of bin 0
            out[m_n] = out[1];
            out[m_n + 1] = 0.0;
            out[1] = 0.0;
        }
    }
    void transform(vDSP_DFT_SetupD plan)
    {
        vDSP_DFT_ExecuteD(plan, m_z.realp, m_z.imagp, m_z.realp, m_z.imagp);
    }

    bool m_split;
    Kind m_kind = Kind::Complex;
    std::size_t m_n = 0;
    std::size_t m_half = 0; // number of split complex elements
    AlignedBuf<double> m_in, m_out, m_work;
    DSPDoubleSplitComplex m_z{nullptr, nullptr};
    vDSP_DFT_SetupD m_dft = nullptr;
    vDSP_DFT_SetupD m_idft = nullptr;
};
#endif

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

using Clock = std::chrono::steady_clock;

// How the input is handled between the runs, the same for every library (D37).
enum class Input { Fresh, Resident };

const char* inputName(Input i) { return i == Input::Fresh ? "fresh" : "resident"; }

// Resident mode, transforms in place: the number of runs between two refills of the input.
// Each run multiplies the norm of the data by at most sqrt(N) (complex; the DCT less), so after
// 64 runs values from [-1, 1] stay far below the double range for every N up to 2^24 (about
// 2^780), and no value shrinks towards denormal numbers. The refill costs at most 1/64 of a copy
// per run.
const std::size_t kRefillInterval = 64;

double nowNs()
{
    return std::chrono::duration<double, std::nano>(Clock::now().time_since_epoch()).count();
}

struct Options
{
    std::vector<Kind> kinds{Kind::Complex, Kind::Real, Kind::DCT};
    std::vector<std::string> categories{"pow2", "smooth", "prime"};
    std::string libFilter;
    int threads = 1;
    int samples = 11;
    double targetMs = 2.0;
    double maxRunMs = 2000.0;
    std::string csvPath;
    std::string tuningPath; // OTFFT tuning file (D22), loaded before the runs
    bool quick = false;
    std::size_t minN = 0;
    std::size_t maxN = 0;   // 0: no upper limit
    std::vector<Input> inputs{Input::Fresh, Input::Resident};
    double fftwTimeLimit = 0.0; // seconds per plan; 0: no limit
    double fragmentGiB = 0.0;   // --fragment: give back every other page of this much memory (D51, D53); 0: off
    unsigned long long scatterSeed = 53;   // --scatter-seed: which random half is given back
    double scatterGiB = 0.0;    // --scatter: give back a random half of the pages of this much memory (D53); 0: off
    bool contiguous = false;    // --contiguous: use up the small free blocks first (D51)
};

struct Size
{
    std::string category;
    std::size_t n;
};

std::vector<Size> sizesFor(const Options& o)
{
    std::vector<Size> v;
    auto want = [&](const std::string& c) {
        return std::find(o.categories.begin(), o.categories.end(), c) != o.categories.end();
    };
    if (want("pow2"))
    {
        const int step = o.quick ? 4 : 2;
        for (int e = 4; e <= (o.quick ? 20 : 22); e += step)
        {
            v.push_back({"pow2", std::size_t(1) << e});
        }
    }
    if (want("pow2all"))
    {
        // every exponent, like the table on the upstream OTFFT page
        for (int e = 1; e <= 24; ++e)
        {
            v.push_back({"pow2all", std::size_t(1) << e});
        }
    }
    if (want("smooth"))
    {
        for (std::size_t n : {480u, 1000u, 3000u, 10080u, 100000u, 1000000u})
        {
            v.push_back({"smooth", n});
        }
    }
    if (want("prime"))
    {
        for (std::size_t n : {1009u, 10007u, 100003u})
        {
            v.push_back({"prime", n});
        }
    }
    v.erase(std::remove_if(v.begin(), v.end(), [&](const Size& z) { return z.n < o.minN || (o.maxN != 0 && z.n > o.maxN); }), v.end());
    return v;
}

std::vector<std::unique_ptr<Adapter>> makeAdapters(const Options& o)
{
    std::vector<std::unique_ptr<Adapter>> a;
#ifdef OTFFT_UPSTREAM
    a.emplace_back(new UpstreamAdapter("OTFFT-upstream", false));
    a.emplace_back(new UpstreamAdapter("OTFFT-upstream-bluestein", true));
#else
    a.emplace_back(new OtfftAdapter("OTFFT", OTFFT::OptimizationType::OPTIMIZED_FFT_AUTO, false, true));
#ifdef OTFFT_WITH_SSE2
    a.emplace_back(new OtfftAdapter("OTFFT-sse2", OTFFT::OptimizationType::OPTIMIZED_FFT_SSE2, false, true));
#endif
#ifdef OTFFT_WITH_AVX
    a.emplace_back(new OtfftAdapter("OTFFT-avx", OTFFT::OptimizationType::OPTIMIZED_FFT_AVX, false, true));
#endif
#ifdef OTFFT_WITH_AVX2
    a.emplace_back(new OtfftAdapter("OTFFT-avx2", OTFFT::OptimizationType::OPTIMIZED_FFT_AVX2, false, true));
#endif
#ifdef OTFFT_WITH_NEON
    a.emplace_back(new OtfftAdapter("OTFFT-neon", OTFFT::OptimizationType::OPTIMIZED_FFT_NEON, false, true));
#endif
#ifdef OTFFT_WITH_AVX512
    // never chosen by OPTIMIZED_FFT_AUTO (D32); the library throws std::domain_error if the CPU cannot run it
    try
    {
        OTFFT::Factory::createComplexFFT(16, OTFFT::OptimizationType::OPTIMIZED_FFT_AVX512);
        a.emplace_back(new OtfftAdapter("OTFFT-avx512", OTFFT::OptimizationType::OPTIMIZED_FFT_AVX512, false, true));
    }
    catch (const std::domain_error& e)
    {
        std::fprintf(stderr, "OTFFT-avx512 skipped: %s\n", e.what());
    }
#endif
    a.emplace_back(new OtfftAdapter("OTFFT-bluestein", OTFFT::OptimizationType::OPTIMIZED_FFT_AUTO, true, true));
#endif
#ifdef HAVE_FFTW
    a.emplace_back(new FftwAdapter("FFTW-measure", FFTW_MEASURE, true));
    a.emplace_back(new FftwAdapter("FFTW-estimate", FFTW_ESTIMATE, true));
#endif
#ifdef HAVE_ACCELERATE
    a.emplace_back(new AccelerateAdapter(false));
    a.emplace_back(new AccelerateAdapter(true));
#endif
    a.emplace_back(new PocketAdapter());
    a.emplace_back(new KissAdapter());

    if (!o.libFilter.empty())
    {
        a.erase(std::remove_if(a.begin(), a.end(),
                               [&](const std::unique_ptr<Adapter>& p) {
                                   return p->name().find(o.libFilter) == std::string::npos &&
                                          p->name() != "PocketFFT"; // always needed as reference
                               }),
                a.end());
    }
    return a;
}

// Tells the compiler that the memory at p is read, so that it cannot drop a copy into it.
inline void keepMemory(const void* p)
{
#if defined(__GNUC__) || defined(__clang__)
    __asm__ __volatile__("" : : "g"(p) : "memory");
#else
    static const void* volatile sink;
    sink = p;
#endif
}

// Nanoseconds per call of f, over reps calls.
template <class F>
double timeReps(std::size_t reps, const F& f)
{
    const double t0 = nowNs();
    for (std::size_t r = 0; r < reps; ++r)
    {
        f();
    }
    return (nowNs() - t0) / static_cast<double>(reps);
}

bool allFinite(const double* p, std::size_t count)
{
    return std::all_of(p, p + count, [](double v) { return std::isfinite(v); });
}

double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Compare `got` with `ref`. Returns the relative error after the best scalar
// fit; `scale` is that fit (1.0 when the conventions agree).
double compare(const std::vector<double>& got, const std::vector<double>& ref, double& scale)
{
    double gr = 0, rr = 0, maxRef = 0;
    for (std::size_t i = 0; i < ref.size(); ++i)
    {
        gr += got[i] * ref[i];
        rr += ref[i] * ref[i];
        maxRef = std::max(maxRef, std::fabs(ref[i]));
    }
    scale = rr > 0 ? gr / rr : 1.0;
    if (std::fabs(scale - 1.0) < 1e-9)
    {
        scale = 1.0;
    }
    double maxErr = 0;
    for (std::size_t i = 0; i < ref.size(); ++i)
    {
        maxErr = std::max(maxErr, std::fabs(got[i] - scale * ref[i]));
    }
    return maxRef > 0 ? maxErr / maxRef : maxErr;
}

std::string cpuModel()
{
#if defined(__APPLE__)
    char brand[128] = {};
    std::size_t size = sizeof(brand) - 1;
    if (sysctlbyname("machdep.cpu.brand_string", brand, &size, nullptr, 0) == 0)
    {
        return brand;
    }
#endif
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line))
    {
        if (line.compare(0, 10, "model name") == 0)
        {
            auto pos = line.find(':');
            return pos == std::string::npos ? line : line.substr(pos + 2);
        }
    }
    return "unknown";
}

std::string readFirstLine(const char* path)
{
    std::ifstream f(path);
    std::string s;
    std::getline(f, s);
    return s;
}

void printEnvironment(const Options& o)
{
    std::fprintf(stderr, "# cpu: %s\n", cpuModel().c_str());
#ifdef OTFFT_UPSTREAM
    std::fprintf(stderr, "# otfft: upstream sources (not this repository)\n");
#endif
    std::fprintf(stderr, "# governor: %s\n",
                 readFirstLine("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").c_str());
#ifdef __VERSION__
    std::fprintf(stderr, "# compiler: %s\n", __VERSION__);
#endif
#if defined(__OPTIMIZE__)
    std::fprintf(stderr, "# optimised build: yes\n");
#elif defined(_MSC_VER) && !defined(__clang__) && defined(NDEBUG) && !defined(_DEBUG)
    // MSVC has no macro for /O1 or /O2 (clang-cl defines __OPTIMIZE__). CMake's Release, RelWithDebInfo and
    // MinSizeRel add /O2 or /O1 together with /DNDEBUG; Debug has /Od and the debug runtime (_DEBUG).
    std::fprintf(stderr, "# optimised build: yes (MSVC, assumed from NDEBUG)\n");
#else
    std::fprintf(stderr, "# optimised build: NO (results are not meaningful)\n");
#endif
#ifdef HAVE_FFTW
    std::fprintf(stderr, "# fftw: %s\n", fftw_version);
    if (o.fftwTimeLimit > 0)
        std::fprintf(stderr, "# fftw planning limit: %.0f s per plan\n", o.fftwTimeLimit);
    else
        std::fprintf(stderr, "# fftw planning limit: none\n");
#endif
    std::fprintf(stderr, "# threads: %d, samples: %d, target batch: %.1f ms\n", o.threads, o.samples,
                 o.targetMs);
}

std::vector<std::string> split(const std::string& s, char sep)
{
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep))
    {
        if (!item.empty())
        {
            out.push_back(item);
        }
    }
    return out;
}

bool parseArgs(int argc, char** argv, Options& o)
{
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--threads") o.threads = std::max(1, std::atoi(next().c_str()));
        else if (a == "--lib") o.libFilter = next();
        else if (a == "--csv") o.csvPath = next();
        else if (a == "--tuning") o.tuningPath = next();
        else if (a == "--samples") o.samples = std::max(3, std::atoi(next().c_str()));
        else if (a == "--target-ms") o.targetMs = std::atof(next().c_str());
        else if (a == "--max-run-ms") o.maxRunMs = std::atof(next().c_str());
        else if (a == "--min-n") o.minN = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--max-n") o.maxN = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--quick") { o.quick = true; o.samples = 5; o.targetMs = 1.0; }
        else if (a == "--sizes") o.categories = split(next(), ',');
        else if (a == "--fftw-time-limit") o.fftwTimeLimit = std::atof(next().c_str());
        else if (a == "--fragment") o.fragmentGiB = std::atof(next().c_str());
        else if (a == "--scatter") o.scatterGiB = std::atof(next().c_str());
        else if (a == "--scatter-seed") o.scatterSeed = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--contiguous") o.contiguous = true;
        else if (a == "--input")
        {
            o.inputs.clear();
            for (const auto& m : split(next(), ','))
            {
                if (m == "fresh") o.inputs.push_back(Input::Fresh);
                else if (m == "resident") o.inputs.push_back(Input::Resident);
                else { std::fprintf(stderr, "unknown input mode %s\n", m.c_str()); return false; }
            }
            if (o.inputs.empty()) { std::fprintf(stderr, "--input needs fresh, resident or both\n"); return false; }
        }
        else if (a == "--kinds")
        {
            o.kinds.clear();
            for (const auto& k : split(next(), ','))
            {
                if (k == "complex") o.kinds.push_back(Kind::Complex);
                else if (k == "real") o.kinds.push_back(Kind::Real);
                else if (k == "dct") o.kinds.push_back(Kind::DCT);
                else if (k == "roundtrip") o.kinds.push_back(Kind::RoundTrip);
                else { std::fprintf(stderr, "unknown kind %s\n", k.c_str()); return false; }
            }
        }
        else
        {
            std::fprintf(stderr,
                         "usage: otfft_bench [--kinds complex,real,dct,roundtrip] [--sizes pow2,pow2all,smooth,prime]\n"
                         "                   [--lib NAME] [--threads T] [--samples S] [--target-ms MS]\n                   [--max-run-ms MS]\n"
                         "                   [--csv FILE] [--quick] [--min-n N] [--max-n N] [--tuning FILE]\n"
                         "                   [--input fresh,resident] [--fftw-time-limit SECONDS]\n"
                         "                   [--fragment GIB | --scatter GIB | --contiguous]\n");
            return false;
        }
    }
    return true;
}

// The physical layout of the arrays (D51, D53). The L2 cache is indexed by physical address, so
// where an array's 4 KB pages lie decides which cache sets its strided accesses use: on
// physically contiguous memory a power-of-two stride of 32 KB or more maps every access to the
// same few sets, on pages in random order the accesses spread over all sets. These functions
// prepare the free memory before the runs; the arrays allocated afterwards come from it.
//
// --fragment (random = false): touches GiB of memory and gives back every other 4 KB page, so
// the free pages all have the same lowest page-number bit: half of the page colours, a bad case
// for strided access. --scatter (random = true): gives back a random half of the pages instead
// (fixed seed): pages of all colours in random order, as in a machine whose free memory is
// mixed. The rest stays allocated until the process ends, so the pages given back cannot merge
// into larger free blocks. Linux only. Returns the bytes given back (0 if not done).
std::size_t fragmentFreeMemory(double gib, bool random, unsigned long long seed)
{
#if defined(__linux__)
    const std::size_t page = 4096;
    const std::size_t bytes = static_cast<std::size_t>(gib * 1024.0 * 1024.0 * 1024.0) / (2 * page) * (2 * page);
    if (bytes == 0)
    {
        return 0;
    }
    void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED)
    {
        std::perror("--fragment: mmap");
        return 0;
    }
    char* c = static_cast<char*>(m);
    madvise(c, bytes, MADV_NOHUGEPAGE);   // single 4 KB pages, also with transparent huge pages "always"
    std::memset(c, 1, bytes);
    const std::size_t pages = bytes / page;
    if (random)
    {
        std::vector<std::size_t> order(pages);
        for (std::size_t i = 0; i < pages; ++i)
        {
            order[i] = i;
        }
        std::shuffle(order.begin(), order.end(), std::mt19937_64(seed));
        for (std::size_t i = 0; i < pages / 2; ++i)
        {
            madvise(c + order[i] * page, page, MADV_DONTNEED);
        }
    }
    else
    {
        for (std::size_t off = 0; off < bytes; off += 2 * page)
        {
            madvise(c + off, page, MADV_DONTNEED);
        }
    }
    return bytes / 2;   // the mapping stays: the other half keeps the given-back pages apart
#else
    (void)gib;
    (void)random;
    return 0;
#endif
}

// --contiguous (D51, D53): physically contiguous arrays. The kernel serves a page from the
// smallest free block, so the free blocks below 2 MiB (listed in /proc/buddyinfo) are taken
// first: this allocates and keeps that much memory, and the arrays allocated afterwards come
// from large, physically contiguous blocks. This is not the state of a freshly started machine
// (whose small free blocks give pages in mixed order), and for power-of-two strides it is a bad
// case. Linux only. Returns the bytes kept (0 if not done).
std::size_t useUpSmallFreeBlocks()
{
#if defined(__linux__)
    std::ifstream in("/proc/buddyinfo");
    if (!in)
    {
        return 0;
    }
    std::size_t small = 0;
    std::string line;
    while (std::getline(in, line))
    {
        std::istringstream ls(line);
        std::string node, nodeId, zone, zoneName;
        ls >> node >> nodeId >> zone >> zoneName;   // "Node 0, zone Normal"
        unsigned long long count = 0;
        for (int order = 0; ls >> count; ++order)
        {
            if (order < 9)   // 4 KB << 9 = 2 MiB
            {
                small += static_cast<std::size_t>(count) * (std::size_t(4096) << order);
            }
        }
    }
    const std::size_t bytes = small + (std::size_t(64) << 20);   // some margin
    void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED)
    {
        std::perror("--contiguous: mmap");
        return 0;
    }
    madvise(m, bytes, MADV_NOHUGEPAGE);
    std::memset(m, 1, bytes);
    return bytes;   // kept until the process ends
#else
    return 0;
#endif
}

} // namespace

int main(int argc, char** argv)
{
#if defined(__GLIBC__)
    // A fixed mmap threshold (D57): every large array gets its own fresh mapping. glibc raises the threshold
    // after a large block is freed; arrays then come from the heap, in memory of earlier lengths, and the
    // timings depend on what the process allocated before (a longer --csv name moved one-thread TwoPhase
    // at 2^22 from 42 to 70 ms).
    mallopt(M_MMAP_THRESHOLD, 128 * 1024);
#endif
    Options o;
    if (!parseArgs(argc, argv, o))
    {
        return 1;
    }

#ifdef _OPENMP
    omp_set_num_threads(o.threads);
#endif
#ifdef HAVE_FFTW_OMP
    fftw_init_threads();
    FftwAdapter::s_threads = o.threads;
#endif
#ifdef HAVE_FFTW
    fftw_set_timelimit(o.fftwTimeLimit > 0 ? o.fftwTimeLimit : FFTW_NO_TIMELIMIT);
#endif

#ifndef OTFFT_UPSTREAM
    if (!o.tuningPath.empty())
    {
        std::string error;
        if (!OTFFT::loadTuningFile(o.tuningPath, error))
        {
            std::fprintf(stderr, "tuning file %s: %s\n", o.tuningPath.c_str(), error.c_str());
            return 1;
        }
        std::fprintf(stderr, "# tuning file: %s\n", o.tuningPath.c_str());
    }
#else
    if (!o.tuningPath.empty())
    {
        std::fprintf(stderr, "--tuning: not available for the upstream OTFFT\n");
        return 1;
    }
#endif

    printEnvironment(o);
    if ((o.fragmentGiB > 0) + (o.scatterGiB > 0) + o.contiguous > 1)
    {
        std::fprintf(stderr, "--fragment, --scatter and --contiguous exclude each other\n");
        return 1;
    }
    if (o.contiguous)
    {
        const std::size_t kept = useUpSmallFreeBlocks();
        if (kept == 0)
        {
            std::fprintf(stderr, "--contiguous: not available on this system\n");
            return 1;
        }
        std::fprintf(stderr, "# contiguous: %.2f GiB of small free blocks used up\n",
                     static_cast<double>(kept) / (1024.0 * 1024.0 * 1024.0));
    }
    if (o.fragmentGiB > 0)
    {
        const std::size_t given = fragmentFreeMemory(o.fragmentGiB, false, 0);
        if (given == 0)
        {
            std::fprintf(stderr, "--fragment: not available on this system\n");
            return 1;
        }
        std::fprintf(stderr, "# fragment: %.1f GiB touched, every other 4 KB page given back (%.1f GiB)\n",
                     o.fragmentGiB, static_cast<double>(given) / (1024.0 * 1024.0 * 1024.0));
    }
    if (o.scatterGiB > 0)
    {
        const std::size_t given = fragmentFreeMemory(o.scatterGiB, true, o.scatterSeed);
        if (given == 0)
        {
            std::fprintf(stderr, "--scatter: not available on this system\n");
            return 1;
        }
        std::fprintf(stderr, "# scatter: %.1f GiB touched, a random half of the 4 KB pages given back (%.1f GiB)\n",
                     o.scatterGiB, static_cast<double>(given) / (1024.0 * 1024.0 * 1024.0));
    }

    std::FILE* csv = stdout;
    if (!o.csvPath.empty())
    {
        csv = std::fopen(o.csvPath.c_str(), "w");
        if (!csv)
        {
            std::perror("csv");
            return 1;
        }
    }
    std::fprintf(csv, "library,kind,category,n,threads,median_ns,min_ns,mflops,plan_us,rel_error,scale,status,copy_ns,input\n");

    auto adapters = makeAdapters(o);
    PocketAdapter* reference = nullptr;
    for (auto& a : adapters)
    {
        if (auto* p = dynamic_cast<PocketAdapter*>(a.get()))
        {
            reference = p;
        }
    }

    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    for (Kind kind : o.kinds)
    {
        for (const auto& sz : sizesFor(o))
        {
            const std::size_t n = sz.n;
            if (kind != Kind::Complex && (n % 2) != 0)
            {
                // still run: libraries that support odd real lengths are shown; others are skipped
            }
            std::vector<double> input(inputDoubles(kind, n));
            for (auto& x : input)
            {
                x = dist(rng);
            }
            // every library is refilled from this one aligned copy of the input
            AlignedBuf<double> pristine(input.size());
            const std::size_t inputBytes = input.size() * sizeof(double);
            std::memcpy(pristine.get(), input.data(), inputBytes);
            auto fill = [&](Adapter& ad) { ad.load(pristine.get(), input.size()); };

            // reference result
            std::vector<double> ref(outputDoubles(kind, n));
            if (kind == Kind::RoundTrip)
            {
                ref = input; // forward + inverse gives the input back, up to a scale
            }
            else
            {
                reference->setup(kind, n);
                fill(*reference);
                reference->run();
                reference->result(ref.data());
                reference->teardown();
            }

            for (auto& a : adapters)
            {
                if (!a->supports(kind, n))
                {
                    continue;
                }
                // single-threaded libraries give the same numbers at any thread count
                if (o.threads > 1 && a->effectiveThreads(o.threads) == 1)
                {
                    continue;
                }

                // plan
                const double p0 = nowNs();
                a->setup(kind, n);
                const double planUs = (nowNs() - p0) / 1e3;

                fill(*a);
                a->run();
                std::vector<double> got(outputDoubles(kind, n));
                a->result(got.data());
                double scale = 1.0;
                const double err = compare(got, ref, scale);
                // unnormalised round trips accumulate more rounding error with N
                const bool valid = std::isfinite(err) && err < (kind == Kind::RoundTrip ? 1e-7 : 1e-9);
                // a different DCT scale is fine, a different complex/real scale is not
                const bool scaleOk = kind == Kind::DCT || kind == Kind::RoundTrip || scale == 1.0;

                if (!valid || !scaleOk)
                {
                    std::fprintf(csv, "%s,%s,%s,%zu,%d,,,,%.1f,%.3g,%.6g,invalid,,\n", a->name().c_str(),
                                 kindName(kind), sz.category.c_str(), n, a->effectiveThreads(o.threads),
                                 planUs, err, scale);
                    std::fflush(csv);
                    a->teardown();
                    continue;
                }

                // time one run: skip hopeless cases, use fewer samples for slow ones
                fill(*a);
                const double w0 = nowNs();
                a->run();
                const double oneRunNs = nowNs() - w0;
                if (oneRunNs > o.maxRunMs * 1e6)
                {
                    std::fprintf(csv, "%s,%s,%s,%zu,%d,,,,%.1f,%.3g,%.6g,too_slow,,\n", a->name().c_str(),
                                 kindName(kind), sz.category.c_str(), n, a->effectiveThreads(o.threads),
                                 planUs, err, scale);
                    std::fflush(csv);
                    a->teardown();
                    continue;
                }
                const int samples = oneRunNs > 200e6 ? std::max(3, o.samples / 3) : o.samples;

                for (const Input mode : o.inputs)
                {
                    // runs left until a transform in place needs its input again (resident mode)
                    std::size_t runsLeft = 0;
                    auto step = [&]() {
                        if (mode == Input::Fresh)
                        {
                            fill(*a);
                        }
                        else if (a->destroysInput())
                        {
                            if (runsLeft == 0)
                            {
                                fill(*a);
                                runsLeft = kRefillInterval;
                            }
                            --runsLeft;
                        }
                        a->run();
                    };

                    fill(*a);
                    for (int i = 0; i < 2; ++i)
                    {
                        step();
                    }
                    std::size_t reps = 1;
                    for (;;)
                    {
                        const double dt = timeReps(reps, step) * static_cast<double>(reps);
                        if (dt >= o.targetMs * 1e6 || reps >= (std::size_t(1) << 24))
                        {
                            break;
                        }
                        const double grow = dt > 0 ? (o.targetMs * 1e6 * 1.2) / dt : 8.0;
                        reps = std::max<std::size_t>(reps + 1, static_cast<std::size_t>(reps * std::min(grow, 8.0)));
                    }

                    std::vector<double> perRun;
                    for (int s = 0; s < samples; ++s)
                    {
                        perRun.push_back(timeReps(reps, step));
                    }
                    const double med = median(perRun);
                    const double mn = *std::min_element(perRun.begin(), perRun.end());
                    const double mflops = equivalentFlops(kind, n) / med * 1e3;

                    // fresh mode: the time of the copy alone, measured the same way
                    double copyNs = 0.0;
                    if (mode == Input::Fresh)
                    {
                        std::vector<double> copyRuns;
                        for (int s = 0; s < samples; ++s)
                        {
                            copyRuns.push_back(timeReps(reps, [&]() {
                                fill(*a);
                                keepMemory(a->inputBuffer());
                            }));
                        }
                        copyNs = median(copyRuns);
                    }
                    else if (a->destroysInput() && !allFinite(a->inputBuffer(), input.size()))
                    {
                        std::fprintf(stderr, "%s %s n=%zu: values overflowed between refills, resident times are wrong\n",
                                     a->name().c_str(), kindName(kind), n);
                        return 2;
                    }
                    else if (!a->destroysInput() && kind != Kind::RoundTrip &&
                             std::memcmp(a->inputBuffer(), pristine.get(), inputBytes) != 0)
                    {
                        std::fprintf(stderr, "%s overwrote its input (%s n=%zu): resident times are wrong\n",
                                     a->name().c_str(), kindName(kind), n);
                        return 2;
                    }

                    std::fprintf(csv, "%s,%s,%s,%zu,%d,%.1f,%.1f,%.1f,%.1f,%.3g,%.6g,ok,%.1f,%s\n",
                                 a->name().c_str(), kindName(kind), sz.category.c_str(), n,
                                 a->effectiveThreads(o.threads), med, mn, mflops, planUs, err, scale, copyNs,
                                 inputName(mode));
                    std::fflush(csv);
                }
                a->teardown();
            }
            std::fprintf(stderr, "# done %s n=%zu\n", kindName(kind), n);
        }
    }

    if (csv != stdout)
    {
        std::fclose(csv);
    }
    return 0;
}
