/* Which lengths use threads: a probe of the C interface (docs/spec/complex.md CFFT-11, issue #113).

   otfft_c_threadprobe KIND N BACKEND [none|some]

   KIND is complex or real, N the length, BACKEND auto, sse2, avx, avx2, avx512 or neon. It makes a plan that follows the
   process setting (threads 0), runs the forward transform a few times, and prints the number of threads of the process
   before and after, read from the operating system. OpenMP starts its workers at the first parallel region that needs
   them, so a process that runs one length shows whether that length uses threads: run it with OMP_NUM_THREADS=8, one
   process per length. With a fourth argument it exits with 1 if the answer differs ("none": no thread was started,
   "some": threads were started), and with 77 if this system cannot count threads or the backend is not available
   (ctest: SKIP_RETURN_CODE). */
#include "otfft_c.h"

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

static int backend_of(const char* s)
{
    static const char* const names[] = {"auto", "sse2", "avx", "avx2", "avx512", "neon"};
    static const otfft_c_backend values[] = {OTFFT_C_AUTO, OTFFT_C_SSE2, OTFFT_C_AVX, OTFFT_C_AVX2, OTFFT_C_AVX512, OTFFT_C_NEON};
    size_t i;
    for (i = 0; i < sizeof(names) / sizeof(names[0]); ++i)
        if (strcmp(s, names[i]) == 0) return (int)values[i];
    return -1;
}

int main(int argc, char** argv)
{
    int real, backend, before, after, i;
    long n;
    double* in;
    double* out;
    otfft_c_status st = OTFFT_C_OK;

    if (argc < 4) {
        fprintf(stderr, "usage: %s complex|real N BACKEND [none|some]\n", argv[0]);
        return 2;
    }
    real = strcmp(argv[1], "real") == 0;
    n = atol(argv[2]);
    backend = backend_of(argv[3]);
    if (n < 1 || backend < 0 || (!real && strcmp(argv[1], "complex") != 0)) { fprintf(stderr, "bad argument\n"); return 2; }
    if (!otfft_c_backend_available((otfft_c_backend)backend)) { printf("backend %s not available\n", argv[3]); return 77; }

    in = otfft_c_alloc((size_t)n * 2);
    out = otfft_c_alloc((size_t)n * 2);
    if (!in || !out) return 2;
    for (i = 0; i < (int)(n * 2); ++i) in[i] = (double)((i * 7919) % 1000) / 1000.0 - 0.5;

    before = process_threads();
    if (real) {
        otfft_c_real_plan* p = otfft_c_real_create((int)n, (otfft_c_backend)backend, &st);
        if (!p) { printf("no plan, status %d\n", (int)st); return 2; }
        for (i = 0; i < 3; ++i) otfft_c_real_fwd(p, in, out);
        otfft_c_real_destroy(p);
    } else {
        otfft_c_complex_plan* p = otfft_c_complex_create((int)n, (otfft_c_backend)backend, &st);
        if (!p) { printf("no plan, status %d\n", (int)st); return 2; }
        for (i = 0; i < 3; ++i) otfft_c_complex_fwd(p, in);
        otfft_c_complex_destroy(p);
    }
    after = process_threads();
    otfft_c_free(in);
    otfft_c_free(out);

    printf("%s n=%ld backend=%s threads before %d after %d: %s\n", argv[1], n, argv[3], before, after,
           before < 0 ? "unknown" : (after > before ? "threads" : "one thread"));
    if (before < 0) return 77;
    if (argc >= 5) {
        const int used = after > before;
        if (strcmp(argv[4], "some") == 0 && !used) return 1;
        if (strcmp(argv[4], "none") == 0 && used) return 1;
    }
    return 0;
}
