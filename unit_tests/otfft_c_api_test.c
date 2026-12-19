/* Test of the C interface (c_api/otfft_c.h, docs/spec/capi.md). Plain C, no test framework:
   exit code 0 when every check passes. Every transform is compared with the direct DFT sum. */
#include "otfft_c.h"
#include "../version_info/MajorVersion.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond)                                                                   \
    do {                                                                              \
        ++g_checks;                                                                   \
        if (!(cond)) {                                                                \
            ++g_failures;                                                             \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                    \
        }                                                                             \
    } while (0)

#define CHECK_NEAR(err, tol, what, n)                                                 \
    do {                                                                              \
        ++g_checks;                                                                   \
        if (!((err) <= (tol))) {                                                      \
            ++g_failures;                                                             \
            printf("FAIL %s:%d: %s n=%d relative error %g > %g\n", __FILE__, __LINE__, \
                   what, n, (double)(err), (double)(tol));                            \
        }                                                                             \
    } while (0)

static const double kPi = 3.14159265358979323846;

/* Deterministic pseudo random numbers in [-1, 1). */
static uint64_t g_seed = 0x9E3779B97F4A7C15ull;
static double next_random(void)
{
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(int64_t)(g_seed >> 11) / 4503599627370496.0 - 1.0; /* 2^52 */
}

/* y[k] = sum_j x[j] * exp(sign * 2 pi i j k / n), complex, interleaved. The product j*k is
   reduced modulo n, so the angle is exact for large n and one table of n angles serves all terms. */
static void direct_dft(const double* x, double* y, int n, int sign)
{
    long double* c = (long double*)malloc(2 * (size_t)n * sizeof(long double));
    int k, j;
    if (!c) { ++g_failures; return; }
    for (j = 0; j < n; ++j) {
        const long double a = sign * 2.0L * (long double)kPi * (long double)j / (long double)n;
        c[2 * j] = cosl(a);
        c[2 * j + 1] = sinl(a);
    }
    for (k = 0; k < n; ++k) {
        long double re = 0, im = 0;
        for (j = 0; j < n; ++j) {
            const int64_t m = ((int64_t)j * k) % n;
            re += x[2 * j] * c[2 * m] - x[2 * j + 1] * c[2 * m + 1];
            im += x[2 * j] * c[2 * m + 1] + x[2 * j + 1] * c[2 * m];
        }
        y[2 * k] = (double)re;
        y[2 * k + 1] = (double)im;
    }
    free(c);
}

/* Largest difference over the largest magnitude of the reference. */
static double relative_error(const double* a, const double* ref, int count)
{
    double diff = 0, mag = 0;
    int i;
    for (i = 0; i < count; ++i) {
        const double d = fabs(a[i] - ref[i]);
        if (d > diff) diff = d;
        if (fabs(ref[i]) > mag) mag = fabs(ref[i]);
    }
    return diff / (mag > 1e-300 ? mag : 1e-300);
}

static void scale(double* v, int count, double f)
{
    int i;
    for (i = 0; i < count; ++i) v[i] *= f;
}

static double tolerance(int n) { return 2e-13 * (1.0 + log((double)n + 1.0)) * (n > 100 ? 8 : 1); }

typedef otfft_c_status (*complex_fn)(const otfft_c_complex_plan*, double*);
typedef otfft_c_status (*real_fwd_fn)(const otfft_c_real_plan*, const double*, double*);
typedef otfft_c_status (*real_inv_fn)(const otfft_c_real_plan*, double*, double*);

/* One complex length, one backend: all six functions against the direct sum. */
static void test_complex(int n, otfft_c_backend backend)
{
    otfft_c_status st = OTFFT_C_INTERNAL_ERROR;
    otfft_c_complex_plan* plan = otfft_c_complex_create(n, backend, &st);
    double* x = otfft_c_alloc(2 * (size_t)n);
    double* w = otfft_c_alloc(2 * (size_t)n);
    double* ref = otfft_c_alloc(2 * (size_t)n);
    double* ref_inv = otfft_c_alloc(2 * (size_t)n);
    int i, f;
    const struct { const char* name; complex_fn fn; int sign; int mode; } cases[] = {
        /* mode: 0 no scale, 1 times 1/n, 2 times 1/sqrt(n) */
        {"fwd", otfft_c_complex_fwd, -1, 1}, {"fwd0", otfft_c_complex_fwd0, -1, 0},
        {"fwdu", otfft_c_complex_fwdu, -1, 2}, {"inv", otfft_c_complex_inv, +1, 0},
        {"invn", otfft_c_complex_invn, +1, 1}, {"invu", otfft_c_complex_invu, +1, 2}};

    CHECK(st == OTFFT_C_OK);
    CHECK(plan != NULL && x && w && ref && ref_inv);
    if (!plan || !x || !w || !ref || !ref_inv) goto done;
    CHECK(otfft_c_complex_length(plan) == n);
    CHECK(backend == OTFFT_C_AUTO ? otfft_c_complex_isa(plan) != OTFFT_C_AUTO : otfft_c_complex_isa(plan) == backend);
    CHECK((uintptr_t)x % 64 == 0);

    for (i = 0; i < 2 * n; ++i) x[i] = next_random();
    direct_dft(x, ref, n, -1);
    direct_dft(x, ref_inv, n, +1);
    for (f = 0; f < 6; ++f) {
        const double s = cases[f].mode == 0 ? 1.0 : cases[f].mode == 1 ? 1.0 / n : 1.0 / sqrt((double)n);
        const double* sum = cases[f].sign < 0 ? ref : ref_inv;
        double* want = otfft_c_alloc(2 * (size_t)n);
        if (!want) { ++g_failures; continue; }
        memcpy(want, sum, 2 * (size_t)n * sizeof(double));
        scale(want, 2 * n, s);
        memcpy(w, x, 2 * (size_t)n * sizeof(double));
        CHECK(cases[f].fn(plan, w) == OTFFT_C_OK);
        CHECK_NEAR(relative_error(w, want, 2 * n), tolerance(n), cases[f].name, n);
        otfft_c_free(want);
    }

    /* round trips: the scales of the two directions must multiply to 1/n */
    memcpy(w, x, 2 * (size_t)n * sizeof(double));
    CHECK(otfft_c_complex_fwd(plan, w) == OTFFT_C_OK);
    CHECK(otfft_c_complex_inv(plan, w) == OTFFT_C_OK);
    CHECK_NEAR(relative_error(w, x, 2 * n), tolerance(n), "fwd, inv", n);
    memcpy(w, x, 2 * (size_t)n * sizeof(double));
    CHECK(otfft_c_complex_fwd0(plan, w) == OTFFT_C_OK);
    CHECK(otfft_c_complex_invn(plan, w) == OTFFT_C_OK);
    CHECK_NEAR(relative_error(w, x, 2 * n), tolerance(n), "fwd0, invn", n);
    memcpy(w, x, 2 * (size_t)n * sizeof(double));
    CHECK(otfft_c_complex_fwdu(plan, w) == OTFFT_C_OK);
    CHECK(otfft_c_complex_invu(plan, w) == OTFFT_C_OK);
    CHECK_NEAR(relative_error(w, x, 2 * n), tolerance(n), "fwdu, invu", n);
done:
    otfft_c_free(x); otfft_c_free(w); otfft_c_free(ref); otfft_c_free(ref_inv);
    otfft_c_complex_destroy(plan);
}

/* One real length: the forward functions give all n bins, the inverse functions give the signal back. */
static void test_real(int n, otfft_c_backend backend)
{
    otfft_c_status st = OTFFT_C_INTERNAL_ERROR;
    otfft_c_real_plan* plan = otfft_c_real_create(n, backend, &st);
    double* x = otfft_c_alloc((size_t)n);
    double* xc = otfft_c_alloc(2 * (size_t)n);   /* the signal as complex values */
    double* spec = otfft_c_alloc(2 * (size_t)n);
    double* ref = otfft_c_alloc(2 * (size_t)n);
    double* y = otfft_c_alloc((size_t)n);
    double* in_copy = otfft_c_alloc((size_t)n);
    int i, f;
    const struct { const char* name; real_fwd_fn fn; int mode; } fwd[] = {
        {"real fwd", otfft_c_real_fwd, 1}, {"real fwd0", otfft_c_real_fwd0, 0}, {"real fwdu", otfft_c_real_fwdu, 2}};
    const struct { const char* name; real_inv_fn fn; int mode; } inv[] = {
        {"real inv", otfft_c_real_inv, 0}, {"real invn", otfft_c_real_invn, 1}, {"real invu", otfft_c_real_invu, 2}};

    CHECK(st == OTFFT_C_OK);
    CHECK(plan != NULL && x && xc && spec && ref && y && in_copy);
    if (!plan || !x || !xc || !spec || !ref || !y || !in_copy) goto done;
    CHECK(otfft_c_real_length(plan) == n);
    CHECK(backend == OTFFT_C_AUTO ? otfft_c_real_isa(plan) != OTFFT_C_AUTO : otfft_c_real_isa(plan) == backend);

    for (i = 0; i < n; ++i) { x[i] = next_random(); xc[2 * i] = x[i]; xc[2 * i + 1] = 0; }
    memcpy(in_copy, x, (size_t)n * sizeof(double));
    direct_dft(xc, ref, n, -1);

    for (f = 0; f < 3; ++f) {
        double s = fwd[f].mode == 0 ? 1.0 : fwd[f].mode == 1 ? 1.0 / n : 1.0 / sqrt((double)n);
        double* r = otfft_c_alloc(2 * (size_t)n);
        if (!r) { ++g_failures; continue; }
        memcpy(r, ref, 2 * (size_t)n * sizeof(double));
        scale(r, 2 * n, s);
        memset(spec, 0, 2 * (size_t)n * sizeof(double));
        CHECK(fwd[f].fn(plan, x, spec) == OTFFT_C_OK);
        CHECK(memcmp(x, in_copy, (size_t)n * sizeof(double)) == 0);   /* input unchanged */
        CHECK_NEAR(relative_error(spec, r, 2 * n), tolerance(n), fwd[f].name, n);   /* all n bins, upper half too */
        otfft_c_free(r);
    }

    /* inverse: start from the spectrum of the signal made with the matching forward scale */
    for (f = 0; f < 3; ++f) {
        /* forward scale 1/n pairs with inv, no scale with invn, unitary with invu */
        const real_fwd_fn pair_fwd = f == 0 ? otfft_c_real_fwd : f == 1 ? otfft_c_real_fwd0 : otfft_c_real_fwdu;
        CHECK(pair_fwd(plan, x, spec) == OTFFT_C_OK);
        CHECK(inv[f].fn(plan, spec, y) == OTFFT_C_OK);
        CHECK_NEAR(relative_error(y, x, n), tolerance(n), inv[f].name, n);
    }
done:
    otfft_c_free(x); otfft_c_free(xc); otfft_c_free(spec); otfft_c_free(ref); otfft_c_free(y); otfft_c_free(in_copy);
    otfft_c_real_destroy(plan);
}

static void test_library(void)
{
    char* p;
    CHECK(otfft_c_abi_version() == OTFFT_C_ABI_VERSION);
    {
        char expected[32];                  /* the version of version_info/MajorVersion.h (D87) */
        snprintf(expected, sizeof(expected), "%d.%d", VERSION_MAJOR, VERSION_MINOR);
        CHECK(otfft_c_version() != NULL && strcmp(otfft_c_version(), expected) == 0);
    }
    CHECK(otfft_c_backend_available(OTFFT_C_AUTO) == 1);
    CHECK(otfft_c_backend_available((otfft_c_backend)99) == 0);
    CHECK(strcmp(otfft_c_backend_name(OTFFT_C_AVX2), "AVX2") == 0);
    CHECK(OTFFT_C_NEON == 5 && strcmp(otfft_c_backend_name(OTFFT_C_NEON), "NEON") == 0);
    /* NEON is the backend of ARM64 and of no other target */
#if defined(__aarch64__) || defined(_M_ARM64)
    CHECK(otfft_c_backend_available(OTFFT_C_NEON) == 1 && otfft_c_backend_available(OTFFT_C_SSE2) == 0);
#else
    CHECK(otfft_c_backend_available(OTFFT_C_NEON) == 0 && otfft_c_backend_available(OTFFT_C_SSE2) == 1);
#endif
    CHECK(strcmp(otfft_c_status_name(OTFFT_C_OK), "ok") == 0);
    CHECK(strcmp(otfft_c_status_name((otfft_c_status)99), "unknown") == 0);

    p = (char*)otfft_c_alloc(1);
    CHECK(p != NULL && (uintptr_t)p % 64 == 0);
    otfft_c_free((double*)p);
    p = (char*)otfft_c_alloc(0);
    CHECK(p != NULL);
    otfft_c_free((double*)p);
    otfft_c_free(NULL);
    CHECK(otfft_c_alloc((size_t)-1) == NULL);
}

static void test_errors(void)
{
    otfft_c_status st;
    double buf[16] = {0};
    otfft_c_complex_plan* cp;
    otfft_c_real_plan* rp;

    st = OTFFT_C_OK; CHECK(otfft_c_complex_create(0, OTFFT_C_AUTO, &st) == NULL && st == OTFFT_C_INVALID_ARGUMENT);
    st = OTFFT_C_OK; CHECK(otfft_c_complex_create(-5, OTFFT_C_AUTO, &st) == NULL && st == OTFFT_C_INVALID_ARGUMENT);
    st = OTFFT_C_OK; CHECK(otfft_c_complex_create((1 << 30) + 1, OTFFT_C_AUTO, &st) == NULL && st == OTFFT_C_INVALID_ARGUMENT);
    CHECK(otfft_c_complex_create(0, OTFFT_C_AUTO, NULL) == NULL);   /* status may be NULL */
    st = OTFFT_C_OK; CHECK(otfft_c_real_create(7, OTFFT_C_AUTO, &st) == NULL && st == OTFFT_C_INVALID_ARGUMENT);
    st = OTFFT_C_OK; CHECK(otfft_c_real_create(0, OTFFT_C_AUTO, &st) == NULL && st == OTFFT_C_INVALID_ARGUMENT);
    st = OTFFT_C_OK; CHECK(otfft_c_complex_create(8, (otfft_c_backend)99, &st) == NULL && st == OTFFT_C_UNSUPPORTED_BACKEND);
    st = OTFFT_C_OK; CHECK(otfft_c_real_create(8, (otfft_c_backend)-1, &st) == NULL && st == OTFFT_C_UNSUPPORTED_BACKEND);

    /* AVX-512 is not built in, or the CPU cannot run it: the request fails and AUTO still works */
    if (!otfft_c_backend_available(OTFFT_C_AVX512)) {
        st = OTFFT_C_OK; CHECK(otfft_c_complex_create(8, OTFFT_C_AVX512, &st) == NULL && st == OTFFT_C_UNSUPPORTED_BACKEND);
    }
    /* AUTO picks AVX-512 exactly when it is available (D93) */
    cp = otfft_c_complex_create(8, OTFFT_C_AUTO, &st);
    CHECK(cp != NULL && (otfft_c_complex_isa(cp) == OTFFT_C_AVX512) == (otfft_c_backend_available(OTFFT_C_AVX512) == 1));

    CHECK(otfft_c_complex_fwd(NULL, buf) == OTFFT_C_INVALID_ARGUMENT);
    CHECK(otfft_c_complex_fwd(cp, NULL) == OTFFT_C_INVALID_ARGUMENT);
    CHECK(otfft_c_complex_length(NULL) == 0);
    CHECK(otfft_c_complex_isa(NULL) == OTFFT_C_AUTO);
    rp = otfft_c_real_create(8, OTFFT_C_AUTO, &st);
    CHECK(rp != NULL && (otfft_c_real_isa(rp) == OTFFT_C_AVX512) == (otfft_c_backend_available(OTFFT_C_AVX512) == 1));
    CHECK(otfft_c_real_fwd(rp, NULL, buf) == OTFFT_C_INVALID_ARGUMENT);
    CHECK(otfft_c_real_fwd(rp, buf, NULL) == OTFFT_C_INVALID_ARGUMENT);
    CHECK(otfft_c_real_inv(NULL, buf, buf) == OTFFT_C_INVALID_ARGUMENT);
    CHECK(otfft_c_real_length(NULL) == 0);
    otfft_c_complex_destroy(cp);
    otfft_c_real_destroy(rp);
    otfft_c_complex_destroy(NULL);
    otfft_c_real_destroy(NULL);
}

int main(void)
{
    /* powers of two, mixed radix (factors 3, 5, 7, 9, 11), one more than a power of two, large primes (Bluestein) */
    static const int complex_lengths[] = {1, 2, 3, 4, 8, 16, 64, 1024, 4096,
                                          6, 12, 45, 100, 480, 1000, 2310, 10080,
                                          17, 101, 1009, 10007};
    static const int real_lengths[] = {2, 4, 8, 16, 64, 1024, 4096, 6, 12, 100, 480, 1000, 2310};
    static const otfft_c_backend backends[] = {OTFFT_C_AUTO, OTFFT_C_SSE2, OTFFT_C_AVX, OTFFT_C_AVX2, OTFFT_C_AVX512, OTFFT_C_NEON};
    size_t b, i;

    test_library();
    test_errors();

    for (b = 0; b < sizeof(backends) / sizeof(backends[0]); ++b) {
        if (!otfft_c_backend_available(backends[b])) {
            printf("backend %s: not available, skipped\n", otfft_c_backend_name(backends[b]));
            continue;
        }
        printf("backend %s\n", otfft_c_backend_name(backends[b]));
        for (i = 0; i < sizeof(complex_lengths) / sizeof(complex_lengths[0]); ++i) {
            /* the direct sum is O(n^2): 10,007 and 10,080 run on AUTO only */
            if (complex_lengths[i] >= 10000 && backends[b] != OTFFT_C_AUTO) continue;
            test_complex(complex_lengths[i], backends[b]);
        }
        for (i = 0; i < sizeof(real_lengths) / sizeof(real_lengths[0]); ++i) test_real(real_lengths[i], backends[b]);
    }

    printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
