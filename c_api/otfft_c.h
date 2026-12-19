/*
 * otfft_c.h: C interface of OTFFT, for programs in C and in other languages.
 *
 * Rules of this interface (docs/spec/capi.md, decision D79):
 *
 *   - Every function is extern "C" and never throws. A function that can fail returns an
 *     otfft_c_status (0 is success), or a null handle and the status through an out parameter.
 *   - ABI: otfft_c_abi_version() changes only when this header changes in a way an existing
 *     binary cannot survive (a function removed or its meaning changed, a struct or enum
 *     value changed). Added functions and added enum values do not change it. This header says the version it
 *     was written for in OTFFT_C_ABI_VERSION; compare the two at start-up.
 *   - A plan is not thread safe: it owns a work buffer that every transform call uses. Use one
 *     plan per thread. (This is about threads calling the library; the threads a plan uses inside
 *     a transform are a separate matter, see "Threads inside a plan" below.) Creating and freeing plans, and the functions that take no plan, are
 *     safe from any thread.
 *   - Data is interleaved double: a complex value is two doubles (real, imaginary), so a
 *     complex vector of n values is 2*n doubles. Buffers must be 64-byte aligned. Get them
 *     from otfft_c_alloc(), or align them yourself. Buffers are not owned by the plan.
 */
#ifndef OTFFT_C_H
#define OTFFT_C_H

#include <stddef.h>

/* Export: otfft_c_BUILDING is set when the library is built. A program that links the
   static library defines OTFFT_C_STATIC before including this header. */
#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(OTFFT_C_STATIC)
#    define OTFFT_C_API
#  elif defined(otfft_c_BUILDING)
#    define OTFFT_C_API __declspec(dllexport)
#  else
#    define OTFFT_C_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define OTFFT_C_API __attribute__((visibility("default")))
#else
#  define OTFFT_C_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Version of this header's ABI. */
#define OTFFT_C_ABI_VERSION 1

/* Result of a call. 0 is success. New values may be added without an ABI change; treat
   an unknown nonzero value as an error. */
typedef enum otfft_c_status
{
    OTFFT_C_OK = 0,
    OTFFT_C_INVALID_ARGUMENT = 1,   /* null pointer, length out of range, odd length for a real plan */
    OTFFT_C_UNSUPPORTED_BACKEND = 2,/* not built into this library, or this CPU cannot run it */
    OTFFT_C_OUT_OF_MEMORY = 3,
    OTFFT_C_INTERNAL_ERROR = 4      /* an exception reached the boundary (a bug) */
} otfft_c_status;

/* Instruction set of a plan. OTFFT_C_AUTO is only a request: it picks the best backend the
   CPU supports, AVX-512 first if the library has it. A plan reports the backend it really uses.
   New values may be added without an ABI change. */
typedef enum otfft_c_backend
{
    OTFFT_C_AUTO = 0,
    OTFFT_C_SSE2 = 1,
    OTFFT_C_AVX = 2,
    OTFFT_C_AVX2 = 3,
    OTFFT_C_AVX512 = 4,             /* only if the library was built with it */
    OTFFT_C_NEON = 5                /* ARM64, the only backend there */
} otfft_c_backend;

typedef struct otfft_c_complex_plan otfft_c_complex_plan;
typedef struct otfft_c_real_plan otfft_c_real_plan;

/* ---- library ---- */

/* The ABI version this binary implements. Equals OTFFT_C_ABI_VERSION of the header it was built from. */
OTFFT_C_API int otfft_c_abi_version(void);

/* Version of the OTFFT code, such as "11.6". Static string; do not free. */
OTFFT_C_API const char* otfft_c_version(void);

/* 1 if the backend is built in and this CPU can run it, else 0. OTFFT_C_AUTO is always 1. */
OTFFT_C_API int otfft_c_backend_available(otfft_c_backend backend);

/* Name of a status or backend ("SSE2", "AVX2", ...; "unknown" for other values). Static string. */
OTFFT_C_API const char* otfft_c_status_name(otfft_c_status status);
OTFFT_C_API const char* otfft_c_backend_name(otfft_c_backend backend);

/* Memory for data buffers: room for `doubles` doubles, 64-byte aligned, or NULL. Free with otfft_c_free(). */
OTFFT_C_API double* otfft_c_alloc(size_t doubles);
OTFFT_C_API void otfft_c_free(double* buffer);

/* ---- threads inside a plan ----
 *
 * The library uses OpenMP. A plan made with otfft_c_*_create() uses the thread count OpenMP has when
 * the plan is made and when each transform is called (OMP_NUM_THREADS, omp_set_num_threads). A plan
 * made with otfft_c_*_create_threads() has its own count, whatever the process setting is:
 *
 *   threads == 0   as create(): follow the process setting
 *   threads == 1   one thread: no worker thread is started (a transform still passes through an OpenMP
 *                  region of a team of one)
 *   threads >= 2   at most that many threads; the algorithm is chosen for that count when the plan is made.
 *                  Short transforms stay on one thread whatever the count (they gain nothing from threads).
 *
 * The count applies to the plan only: the plan sets it for the calling thread during plan creation and
 * during each transform call and puts the caller's setting back before it returns, so other plans and
 * the caller's own OpenMP code are not affected, and plans used on different threads do not disturb each
 * other. Range: 0 to 4096 (INVALID_ARGUMENT outside). A library built without OpenMP accepts the argument
 * and always uses one thread; otfft_c_default_threads() is 1 then.
 */

/* Threads a plan made with threads == 0 uses now, on the calling thread: the OpenMP setting, or 1. */
OTFFT_C_API int otfft_c_default_threads(void);

/* ---- complex plan: in-place FFT of n complex values (2*n doubles) ----
 *
 * Any length n from 1 to 2^30 works (lengths with a large prime factor use Bluestein's algorithm).
 *
 * Scale of each function:
 *   fwd   forward, times 1/n         inv   inverse, no scale
 *   fwd0  forward, no scale          invn  inverse, times 1/n
 *   fwdu  forward, times 1/sqrt(n)   invu  inverse, times 1/sqrt(n)
 * so fwd followed by inv, fwd0 followed by invn, and fwdu followed by invu give back the input.
 */

/* Returns the plan, or NULL and the reason in *status (status may be NULL). */
OTFFT_C_API otfft_c_complex_plan* otfft_c_complex_create(int n, otfft_c_backend backend, otfft_c_status* status);
OTFFT_C_API otfft_c_complex_plan* otfft_c_complex_create_threads(int n, otfft_c_backend backend, int threads, otfft_c_status* status);
OTFFT_C_API void otfft_c_complex_destroy(otfft_c_complex_plan* plan);   /* NULL is allowed */
OTFFT_C_API int otfft_c_complex_threads(const otfft_c_complex_plan* plan);              /* the count given at creation; 0 for NULL */
OTFFT_C_API int otfft_c_complex_length(const otfft_c_complex_plan* plan);               /* 0 for NULL */
OTFFT_C_API otfft_c_backend otfft_c_complex_isa(const otfft_c_complex_plan* plan);      /* backend in use; OTFFT_C_AUTO for NULL */

OTFFT_C_API otfft_c_status otfft_c_complex_fwd(const otfft_c_complex_plan* plan, double* data);
OTFFT_C_API otfft_c_status otfft_c_complex_fwd0(const otfft_c_complex_plan* plan, double* data);
OTFFT_C_API otfft_c_status otfft_c_complex_fwdu(const otfft_c_complex_plan* plan, double* data);
OTFFT_C_API otfft_c_status otfft_c_complex_inv(const otfft_c_complex_plan* plan, double* data);
OTFFT_C_API otfft_c_status otfft_c_complex_invn(const otfft_c_complex_plan* plan, double* data);
OTFFT_C_API otfft_c_status otfft_c_complex_invu(const otfft_c_complex_plan* plan, double* data);

/* ---- real plan: real signal of n values <-> spectrum ----
 *
 * n must be even, from 2 to 2^30. The spectrum has n complex values (2*n doubles), not
 * n/2+1: the forward functions write the whole conjugate-symmetric spectrum, bins n/2+1
 * to n-1 mirroring the lower half. The scales are those of the complex plan.
 *
 * Forward: `in` is n doubles and is not changed, `out` is 2*n doubles.
 * Inverse: `in` is the spectrum (2*n doubles) and IS DESTROYED, `out` is n doubles.
 * `in` and `out` must not overlap.
 */
OTFFT_C_API otfft_c_real_plan* otfft_c_real_create(int n, otfft_c_backend backend, otfft_c_status* status);
OTFFT_C_API otfft_c_real_plan* otfft_c_real_create_threads(int n, otfft_c_backend backend, int threads, otfft_c_status* status);
OTFFT_C_API void otfft_c_real_destroy(otfft_c_real_plan* plan);         /* NULL is allowed */
OTFFT_C_API int otfft_c_real_threads(const otfft_c_real_plan* plan);                    /* the count given at creation; 0 for NULL */
OTFFT_C_API int otfft_c_real_length(const otfft_c_real_plan* plan);                     /* 0 for NULL */
OTFFT_C_API otfft_c_backend otfft_c_real_isa(const otfft_c_real_plan* plan);            /* backend in use; OTFFT_C_AUTO for NULL */

OTFFT_C_API otfft_c_status otfft_c_real_fwd(const otfft_c_real_plan* plan, const double* in, double* out);
OTFFT_C_API otfft_c_status otfft_c_real_fwd0(const otfft_c_real_plan* plan, const double* in, double* out);
OTFFT_C_API otfft_c_status otfft_c_real_fwdu(const otfft_c_real_plan* plan, const double* in, double* out);
OTFFT_C_API otfft_c_status otfft_c_real_inv(const otfft_c_real_plan* plan, double* in, double* out);
OTFFT_C_API otfft_c_status otfft_c_real_invn(const otfft_c_real_plan* plan, double* in, double* out);
OTFFT_C_API otfft_c_status otfft_c_real_invu(const otfft_c_real_plan* plan, double* in, double* out);

#ifdef __cplusplus
}
#endif

#endif /* OTFFT_C_H */
