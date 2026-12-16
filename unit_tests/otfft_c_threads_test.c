/* Test of the thread count per plan of the C interface (c_api/otfft_c.h, docs/spec/capi.md CAPI-9, D84).
   ctest runs it with OMP_NUM_THREADS=8, like a caller whose process has OpenMP set to 8 threads.

   How the thread count is observed: OpenMP starts its worker threads at the first parallel region that
   needs them and keeps them. So the number of threads of this process, read from the operating system,
   does not grow while only plans with one thread run, and grows when a plan that follows the process
   setting runs a transform long enough to use threads. This process runs this test and nothing else.
   The checks are "not more threads than before": the number can also fall, because the system may end
   threads of its own (Windows starts some for loading the program and ends them when they are idle). */
#include "otfft_c.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  include <windows.h>
#  include <tlhelp32.h>
#elif defined(__APPLE__)
#  include <mach/mach.h>
#endif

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

/* Threads of this process, or -1 if this system cannot tell. */
static int process_threads(void)
{
#if defined(_WIN32)
    const DWORD pid = GetCurrentProcessId();
    int count = 0;
    THREADENTRY32 e;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return -1;
    e.dwSize = sizeof(e);
    if (Thread32First(snap, &e)) {
        do { if (e.th32OwnerProcessID == pid) ++count; } while (Thread32Next(snap, &e));
    }
    CloseHandle(snap);
    return count;
#elif defined(__linux__)
    char line[256];
    int count = -1;
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "Threads:", 8) == 0) { count = atoi(line + 8); break; }
    }
    fclose(f);
    return count;
#elif defined(__APPLE__)
    thread_act_array_t threads;
    mach_msg_type_number_t count = 0;
    mach_msg_type_number_t i;
    if (task_threads(mach_task_self(), &threads, &count) != KERN_SUCCESS) return -1;
    for (i = 0; i < count; ++i) mach_port_deallocate(mach_task_self(), threads[i]);
    vm_deallocate(mach_task_self(), (vm_address_t)threads, count * sizeof(threads[0]));
    return (int)count;
#else
    return -1;
#endif
}

static uint64_t g_seed = 0x2545F4914F6CDD1Dull;
static double next_random(void)
{
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(int64_t)(g_seed >> 11) / 4503599627370496.0 - 1.0;
}

static double max_diff(const double* a, const double* b, size_t count)
{
    double d = 0;
    size_t i;
    for (i = 0; i < count; ++i) { const double e = fabs(a[i] - b[i]); if (e > d) d = e; }
    return d;
}

/* Runs a forward and an inverse transform on a long complex vector; true if the round trip is exact. */
static int complex_round_trip(otfft_c_complex_plan* plan, int n, double* data, const double* orig)
{
    memcpy(data, orig, 2 * (size_t)n * sizeof(double));
    if (otfft_c_complex_fwd0(plan, data) != OTFFT_C_OK) return 0;
    if (otfft_c_complex_invn(plan, data) != OTFFT_C_OK) return 0;
    return max_diff(data, orig, 2 * (size_t)n) < 1e-9;
}

int main(void)
{
    const int n = 1 << 22;                    /* long enough that every algorithm uses threads when it may */
    const int default_threads = otfft_c_default_threads();
    const int baseline = process_threads();
    double* orig = otfft_c_alloc(2 * (size_t)n);
    double* data = otfft_c_alloc(2 * (size_t)n);
    double* real_in = otfft_c_alloc((size_t)n);
    double* real_out = otfft_c_alloc((size_t)n);
    double* spec = otfft_c_alloc(2 * (size_t)n);
    otfft_c_status st = OTFFT_C_INTERNAL_ERROR;
    otfft_c_complex_plan* one;
    otfft_c_real_plan* real_one;
    otfft_c_complex_plan* plan;
    size_t i;
    int k;

    if (!orig || !data || !real_in || !real_out || !spec) { printf("out of memory\n"); return 2; }
    for (i = 0; i < 2 * (size_t)n; ++i) orig[i] = next_random();
    for (i = 0; i < (size_t)n; ++i) real_in[i] = next_random();

    printf("OpenMP default %d threads, process has %d threads\n", default_threads, baseline);
    if (default_threads < 2) { printf("this build or run has no OpenMP threads: nothing to test, skipped\n"); return 0; }
    if (baseline < 1) { printf("this system cannot count the threads of a process: skipped\n"); return 0; }

    /* argument checks and the count a plan reports */
    CHECK(otfft_c_complex_create_threads(8, OTFFT_C_AUTO, -1, &st) == NULL && st == OTFFT_C_INVALID_ARGUMENT);
    CHECK(otfft_c_complex_create_threads(8, OTFFT_C_AUTO, 4097, &st) == NULL && st == OTFFT_C_INVALID_ARGUMENT);
    CHECK(otfft_c_real_create_threads(8, OTFFT_C_AUTO, -1, &st) == NULL && st == OTFFT_C_INVALID_ARGUMENT);
    CHECK(otfft_c_complex_threads(NULL) == 0 && otfft_c_real_threads(NULL) == 0);

    /* 1. plans with one thread: no worker thread appears, results are right, the caller's setting is kept */
    one = otfft_c_complex_create_threads(n, OTFFT_C_AUTO, 1, &st);
    CHECK(st == OTFFT_C_OK && one != NULL);
    real_one = otfft_c_real_create_threads(n, OTFFT_C_AUTO, 1, &st);
    CHECK(st == OTFFT_C_OK && real_one != NULL);
    if (!one || !real_one) return 2;
    CHECK(otfft_c_complex_threads(one) == 1 && otfft_c_real_threads(real_one) == 1);
    CHECK(otfft_c_default_threads() == default_threads);   /* making the plan did not change the setting */
    for (k = 0; k < 3; ++k) {
        CHECK(complex_round_trip(one, n, data, orig));
        CHECK(otfft_c_real_fwd0(real_one, real_in, spec) == OTFFT_C_OK);
        CHECK(otfft_c_real_invn(real_one, spec, real_out) == OTFFT_C_OK);
        CHECK(max_diff(real_out, real_in, (size_t)n) < 1e-9);
    }
    CHECK(otfft_c_default_threads() == default_threads);   /* nor did the transforms */
    {
        const int now = process_threads();
        printf("one thread: process threads %d (before %d)\n", now, baseline);
        CHECK(now >= 1 && now <= baseline);                /* no thread was started */
    }

    /* 2. control: a plan that follows the process setting (8 threads) does start threads; without this
          the check above would prove nothing */
    plan = otfft_c_complex_create(n, OTFFT_C_AUTO, &st);
    CHECK(st == OTFFT_C_OK && plan != NULL);
    CHECK(otfft_c_complex_threads(plan) == 0);
    if (!plan) return 2;
    CHECK(complex_round_trip(plan, n, data, orig));
    CHECK(process_threads() > baseline);
    printf("default plan: process threads %d\n", process_threads());
    otfft_c_complex_destroy(plan);

    /* 3. a plan with its own count, here 2: results are right, the setting of the process is untouched.
          (The number of threads that appeared is not checked: the pool of the control is still there.) */
    plan = otfft_c_complex_create_threads(n, OTFFT_C_AUTO, 2, &st);
    CHECK(st == OTFFT_C_OK && plan != NULL && otfft_c_complex_threads(plan) == 2);
    if (plan) {
        CHECK(complex_round_trip(plan, n, data, orig));
        CHECK(otfft_c_default_threads() == default_threads);
    }
    otfft_c_complex_destroy(plan);

    /* 4. the one-thread plans still work after the pool exists, and the pool is not grown by them */
    {
        const int before = process_threads();
        CHECK(complex_round_trip(one, n, data, orig));
        {
            const int now = process_threads();
            printf("one thread again: process threads %d (before %d)\n", now, before);
            CHECK(now >= 1 && now <= before);
        }
    }

    otfft_c_complex_destroy(one);
    otfft_c_real_destroy(real_one);
    otfft_c_free(orig); otfft_c_free(data); otfft_c_free(real_in); otfft_c_free(real_out); otfft_c_free(spec);

    printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
