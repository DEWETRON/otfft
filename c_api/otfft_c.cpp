// C interface of OTFFT (docs/spec/capi.md, decision D79). No exception leaves a function here.

#include "otfft_c.h"
#include "otfft.h"

#include <cstdlib>
#include <exception>
#include <new>
#include <stdexcept>

#ifdef _OPENMP
#  include <omp.h>
#endif

#if defined(_MSC_VER)
#  include <malloc.h>
#endif

#ifndef OTFFT_C_VERSION_STRING
#  define OTFFT_C_VERSION_STRING "unknown"
#endif

static_assert(sizeof(OTFFT::complex_t) == 2 * sizeof(double), "complex_t must be two doubles");

namespace
{
    const int kMaxLength = 1 << 30;
    const int kMaxThreads = 4096;

    // Gives the calling thread the OpenMP thread count of a plan for the life of the object (decision D84).
    // The library reads omp_get_max_threads() when a plan is made (algorithm choice, number of buffers) and
    // in each transform (never more threads than the user allows now); the count is a setting of the calling
    // thread, so scoping it does not touch other threads or other plans.
    class ThreadScope
    {
    public:
        explicit ThreadScope(int threads) noexcept
        {
#ifdef _OPENMP
            if (threads > 0)
            {
                saved_ = omp_get_max_threads();
                omp_set_num_threads(threads);
                active_ = true;
            }
#else
            (void)threads;
#endif
        }
        ~ThreadScope()
        {
#ifdef _OPENMP
            if (active_) omp_set_num_threads(saved_);
#endif
        }
        ThreadScope(const ThreadScope&) = delete;
        ThreadScope& operator=(const ThreadScope&) = delete;
    private:
        int saved_ = 0;
        bool active_ = false;
    };

    struct BackendEntry
    {
        otfft_c_backend id;
        OTFFT::OptimizationType type;
    };

    // Backends compiled in, best first (AUTO takes the first the CPU can run; AVX-512 never).
    const BackendEntry kBackends[] = {
#ifdef OTFFT_WITH_AVX2
        {OTFFT_C_AVX2, OTFFT::OptimizationType::OPTIMIZED_FFT_AVX2},
#endif
#ifdef OTFFT_WITH_AVX
        {OTFFT_C_AVX, OTFFT::OptimizationType::OPTIMIZED_FFT_AVX},
#endif
#ifdef OTFFT_WITH_SSE2
        {OTFFT_C_SSE2, OTFFT::OptimizationType::OPTIMIZED_FFT_SSE2},
#endif
#ifdef OTFFT_WITH_NEON
        {OTFFT_C_NEON, OTFFT::OptimizationType::OPTIMIZED_FFT_NEON},
#endif
        {OTFFT_C_AUTO, OTFFT::OptimizationType::OPTIMIZED_FFT_AUTO}  // end marker, never used as a backend
    };

#ifdef OTFFT_WITH_AVX512
    const BackendEntry kAvx512 = {OTFFT_C_AVX512, OTFFT::OptimizationType::OPTIMIZED_FFT_AVX512};
#endif

    const BackendEntry* find(otfft_c_backend id)
    {
        for (const BackendEntry* e = kBackends; e->id != OTFFT_C_AUTO; ++e)
        {
            if (e->id == id) return e;
        }
#ifdef OTFFT_WITH_AVX512
        if (id == OTFFT_C_AVX512) return &kAvx512;
#endif
        return nullptr;
    }

    // Can this CPU run the backend? The factory throws when it cannot (an empty plan is cheap).
    bool runnable(const BackendEntry& e)
    {
        try
        {
            OTFFT::Factory::createComplexFFT(0, e.type);
            return true;
        }
        catch (...)
        {
            return false;
        }
    }

    // Backend that AUTO picks on this CPU, or OTFFT_C_AUTO if none (cannot happen on x86-64 and ARM64).
    otfft_c_backend autoBackend()
    {
        static const otfft_c_backend chosen = []() {
            for (const BackendEntry* e = kBackends; e->id != OTFFT_C_AUTO; ++e)
            {
                if (runnable(*e)) return e->id;
            }
            return OTFFT_C_AUTO;
        }();
        return chosen;
    }

    // The backend a request resolves to. On failure sets status and returns false.
    bool resolve(otfft_c_backend request, otfft_c_backend& resolved, OTFFT::OptimizationType& type,
                 otfft_c_status& status)
    {
        if (request == OTFFT_C_AUTO)
        {
            resolved = autoBackend();
            if (resolved == OTFFT_C_AUTO)
            {
                status = OTFFT_C_UNSUPPORTED_BACKEND;
                return false;
            }
            type = OTFFT::OptimizationType::OPTIMIZED_FFT_AUTO;
            return true;
        }
        const BackendEntry* e = find(request);
        if (e == nullptr || !runnable(*e))
        {
            status = OTFFT_C_UNSUPPORTED_BACKEND;
            return false;
        }
        resolved = e->id;
        type = e->type;
        return true;
    }

    void setStatus(otfft_c_status* out, otfft_c_status value)
    {
        if (out != nullptr) *out = value;
    }

    otfft_c_status failure()
    {
        try
        {
            throw;
        }
        catch (const std::bad_alloc&)
        {
            return OTFFT_C_OUT_OF_MEMORY;
        }
        catch (const std::domain_error&)
        {
            return OTFFT_C_UNSUPPORTED_BACKEND;
        }
        catch (const std::invalid_argument&)
        {
            return OTFFT_C_INVALID_ARGUMENT;
        }
        catch (...)
        {
            return OTFFT_C_INTERNAL_ERROR;
        }
    }

    inline OTFFT::complex_t* cx(double* p) { return reinterpret_cast<OTFFT::complex_t*>(p); }
}

struct otfft_c_complex_plan
{
    OTFFT::ComplexFFTPtr fft;
    int n;
    otfft_c_backend isa;
    int threads;
};

struct otfft_c_real_plan
{
    OTFFT::RealFFTPtr fft;
    int n;
    otfft_c_backend isa;
    int threads;
};

extern "C"
{

int otfft_c_abi_version(void) { return OTFFT_C_ABI_VERSION; }

const char* otfft_c_version(void) { return OTFFT_C_VERSION_STRING; }

int otfft_c_backend_available(otfft_c_backend backend)
{
    try
    {
        if (backend == OTFFT_C_AUTO) return 1;
        const BackendEntry* e = find(backend);
        return (e != nullptr && runnable(*e)) ? 1 : 0;
    }
    catch (...)
    {
        return 0;
    }
}

int otfft_c_default_threads(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

const char* otfft_c_status_name(otfft_c_status status)
{
    switch (status)
    {
    case OTFFT_C_OK: return "ok";
    case OTFFT_C_INVALID_ARGUMENT: return "invalid argument";
    case OTFFT_C_UNSUPPORTED_BACKEND: return "unsupported backend";
    case OTFFT_C_OUT_OF_MEMORY: return "out of memory";
    case OTFFT_C_INTERNAL_ERROR: return "internal error";
    }
    return "unknown";
}

const char* otfft_c_backend_name(otfft_c_backend backend)
{
    switch (backend)
    {
    case OTFFT_C_AUTO: return "AUTO";
    case OTFFT_C_SSE2: return "SSE2";
    case OTFFT_C_AVX: return "AVX";
    case OTFFT_C_AVX2: return "AVX2";
    case OTFFT_C_AVX512: return "AVX-512";
    case OTFFT_C_NEON: return "NEON";
    }
    return "unknown";
}

double* otfft_c_alloc(size_t doubles)
{
    try
    {
        if (doubles == 0) doubles = 1;
        if (doubles > static_cast<size_t>(-1) / sizeof(double) - 64) return nullptr;
        const size_t bytes = doubles * sizeof(double);
#if defined(_MSC_VER)
        return static_cast<double*>(_aligned_malloc(bytes, 64));
#else
        void* p = nullptr;
        return posix_memalign(&p, 64, bytes) == 0 ? static_cast<double*>(p) : nullptr;
#endif
    }
    catch (...)
    {
        return nullptr;
    }
}

void otfft_c_free(double* buffer)
{
#if defined(_MSC_VER)
    _aligned_free(buffer);
#else
    std::free(buffer);
#endif
}

/* ---- complex ---- */

otfft_c_complex_plan* otfft_c_complex_create_threads(int n, otfft_c_backend backend, int threads, otfft_c_status* status)
{
    try
    {
        if (n < 1 || n > kMaxLength || threads < 0 || threads > kMaxThreads)
        {
            setStatus(status, OTFFT_C_INVALID_ARGUMENT);
            return nullptr;
        }
        otfft_c_backend resolved = OTFFT_C_AUTO;
        OTFFT::OptimizationType type = OTFFT::OptimizationType::OPTIMIZED_FFT_AUTO;
        otfft_c_status st = OTFFT_C_OK;
        if (!resolve(backend, resolved, type, st))
        {
            setStatus(status, st);
            return nullptr;
        }
        ThreadScope scope(threads);
        otfft_c_complex_plan* plan =
            new otfft_c_complex_plan{OTFFT::Factory::createComplexFFT(n, type), n, resolved, threads};
        setStatus(status, OTFFT_C_OK);
        return plan;
    }
    catch (...)
    {
        setStatus(status, failure());
        return nullptr;
    }
}

otfft_c_complex_plan* otfft_c_complex_create(int n, otfft_c_backend backend, otfft_c_status* status)
{
    return otfft_c_complex_create_threads(n, backend, 0, status);
}

void otfft_c_complex_destroy(otfft_c_complex_plan* plan)
{
    try { delete plan; } catch (...) {}
}

int otfft_c_complex_length(const otfft_c_complex_plan* plan) { return plan ? plan->n : 0; }

int otfft_c_complex_threads(const otfft_c_complex_plan* plan) { return plan ? plan->threads : 0; }

otfft_c_backend otfft_c_complex_isa(const otfft_c_complex_plan* plan) { return plan ? plan->isa : OTFFT_C_AUTO; }

#define OTFFT_C_COMPLEX_CALL(NAME)                                                       \
    otfft_c_status otfft_c_complex_##NAME(const otfft_c_complex_plan* plan, double* data) \
    {                                                                                    \
        if (plan == nullptr || data == nullptr) return OTFFT_C_INVALID_ARGUMENT;         \
        try { ThreadScope scope(plan->threads); plan->fft->NAME(cx(data)); return OTFFT_C_OK; } \
        catch (...) { return failure(); }                                                \
    }

OTFFT_C_COMPLEX_CALL(fwd)
OTFFT_C_COMPLEX_CALL(fwd0)
OTFFT_C_COMPLEX_CALL(fwdu)
OTFFT_C_COMPLEX_CALL(inv)
OTFFT_C_COMPLEX_CALL(invn)
OTFFT_C_COMPLEX_CALL(invu)

/* ---- real ---- */

otfft_c_real_plan* otfft_c_real_create_threads(int n, otfft_c_backend backend, int threads, otfft_c_status* status)
{
    try
    {
        if (n < 2 || n > kMaxLength || (n & 1) != 0 || threads < 0 || threads > kMaxThreads)
        {
            setStatus(status, OTFFT_C_INVALID_ARGUMENT);
            return nullptr;
        }
        otfft_c_backend resolved = OTFFT_C_AUTO;
        OTFFT::OptimizationType type = OTFFT::OptimizationType::OPTIMIZED_FFT_AUTO;
        otfft_c_status st = OTFFT_C_OK;
        if (!resolve(backend, resolved, type, st))
        {
            setStatus(status, st);
            return nullptr;
        }
        ThreadScope scope(threads);
        otfft_c_real_plan* plan =
            new otfft_c_real_plan{OTFFT::Factory::createRealFFT(n, type), n, resolved, threads};
        setStatus(status, OTFFT_C_OK);
        return plan;
    }
    catch (...)
    {
        setStatus(status, failure());
        return nullptr;
    }
}

otfft_c_real_plan* otfft_c_real_create(int n, otfft_c_backend backend, otfft_c_status* status)
{
    return otfft_c_real_create_threads(n, backend, 0, status);
}

void otfft_c_real_destroy(otfft_c_real_plan* plan)
{
    try { delete plan; } catch (...) {}
}

int otfft_c_real_length(const otfft_c_real_plan* plan) { return plan ? plan->n : 0; }

int otfft_c_real_threads(const otfft_c_real_plan* plan) { return plan ? plan->threads : 0; }

otfft_c_backend otfft_c_real_isa(const otfft_c_real_plan* plan) { return plan ? plan->isa : OTFFT_C_AUTO; }

#define OTFFT_C_REAL_FWD(NAME)                                                                          \
    otfft_c_status otfft_c_real_##NAME(const otfft_c_real_plan* plan, const double* in, double* out)    \
    {                                                                                                   \
        if (plan == nullptr || in == nullptr || out == nullptr) return OTFFT_C_INVALID_ARGUMENT;        \
        try { ThreadScope scope(plan->threads); plan->fft->NAME(in, cx(out)); return OTFFT_C_OK; }     \
        catch (...) { return failure(); }                                                               \
    }

#define OTFFT_C_REAL_INV(NAME)                                                                          \
    otfft_c_status otfft_c_real_##NAME(const otfft_c_real_plan* plan, double* in, double* out)          \
    {                                                                                                   \
        if (plan == nullptr || in == nullptr || out == nullptr) return OTFFT_C_INVALID_ARGUMENT;        \
        try { ThreadScope scope(plan->threads); plan->fft->NAME(cx(in), out); return OTFFT_C_OK; }     \
        catch (...) { return failure(); }                                                               \
    }

OTFFT_C_REAL_FWD(fwd)
OTFFT_C_REAL_FWD(fwd0)
OTFFT_C_REAL_FWD(fwdu)
OTFFT_C_REAL_INV(inv)
OTFFT_C_REAL_INV(invn)
OTFFT_C_REAL_INV(invu)

} // extern "C"
