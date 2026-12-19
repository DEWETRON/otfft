C interface
===========

`c_api/otfft_c.h`: a C ABI over the complex and the real FFT, for programs in C and in other languages
(first user: the Rust port otfft-rs, issue #111). It is built only with `-DOTFFT_BUILD_C_API=ON` and
is not part of `inc/otfft.h`. Decision D79.

Rules
-----

*   **CAPI-1** `[done]` Every function is `extern "C"` and never throws. A failure comes back as an
    `otfft_c_status` (0 is success): `INVALID_ARGUMENT` (null pointer, length out of range, odd real
    length), `UNSUPPORTED_BACKEND`, `OUT_OF_MEMORY`, `INTERNAL_ERROR`. A create function returns a null
    handle and puts the status in its `status` argument, which may be null. A destroy function takes a
    null handle. (`otfft_c_api_test: test_errors`)
*   **CAPI-2** `[done]` `otfft_c_abi_version()` returns `OTFFT_C_ABI_VERSION` of the header the binary was
    built from, 1 now. It changes only when an existing binary cannot work with the new header: a
    function removed or changed in meaning, a struct or an enum value changed. Added functions, added
    status values and added backend values (NEON, D85) do not change it. `otfft_c_version()` returns the OTFFT code version of
    `version_info/MajorVersion.h` ("11.6", D87): the major and minor number of the release tag. (`otfft_c_api_test: test_library`)
*   **CAPI-3** `[done]` A complex plan of length n (1 to 2^30, any length the factory takes, so lengths with
    a large prime factor use Bluestein, CFFT-7) transforms 2*n `double` values, interleaved real and
    imaginary, in place. The six functions `fwd`, `fwd0`, `fwdu`, `inv`, `invn`, `invu` have the scales of
    CFFT-4 (`fwd` 1/n, `fwd0` none, `fwdu` 1/sqrt(n), `inv` none, `invn` 1/n, `invu` 1/sqrt(n)). `fwdn` and
    `inv0` of the C++ class repeat `fwd` and `inv` and are not offered. Checked against the direct DFT sum
    for powers of two, mixed radix (factors 3, 5, 7, 11) and primes 17 to 10,007, and the round trips of the
    three scale pairs. (`otfft_c_api_test: test_complex`)
*   **CAPI-4** `[done]` A real plan has an even length n from 2 to 2^30. The forward functions read n doubles
    (not changed) and write **n** complex values, 2*n doubles, the whole conjugate-symmetric spectrum
    (RFFT-1), not n/2+1. The inverse functions read the spectrum, **destroy it**, and write n doubles
    (RFFT-2). `in` and `out` must not overlap. The scales are those of CAPI-3. (`otfft_c_api_test:
    test_real`)
*   **CAPI-5** `[done]` A plan is made for `OTFFT_C_AUTO` or a named backend (SSE2, AVX, AVX2, AVX-512, NEON). NEON
    is the only backend on ARM64 and exists on no other target (FAC-16). AUTO
    picks the best the CPU supports, AVX-512 first when it is built in (FAC-14, D93). A named backend that is not built in, or
    that the CPU cannot run, fails with `UNSUPPORTED_BACKEND`. `otfft_c_complex_isa` and
    `otfft_c_real_isa` return the backend the plan really uses, never AUTO; `otfft_c_backend_available`
    says whether a backend can be requested. (`otfft_c_api_test: test_complex, test_real, test_errors`;
    the AVX-512 part is skipped on a CPU or build without it)
*   **CAPI-6** `[done]` Data buffers must be 64-byte aligned (FAC-7: the library does not say which
    alignment its backends need at most, AVX-512 needs 64). `otfft_c_alloc(doubles)` and `otfft_c_free`
    give such memory. The plan does not own or copy the buffers. (`otfft_c_api_test: test_library`)
*   **CAPI-7** `[built]` A plan is not thread safe (FAC-6); one plan per thread. Plans made on different
    threads, and the functions without a plan, can be used concurrently. No test runs two threads.
*   **CAPI-8** `[done]` The shared library exports the 32 functions of `otfft_c.h` and no other symbol:
    `__declspec(dllexport)` on Windows, a version script on Linux, an export list on macOS. Checked on
    2026-12-16 by reading the export table of the DLL (MSVC) and with `nm -D` on the shared object (GCC
    15.2), and with `nm -gU` on the macOS library (x86-64, cross-built, not run): the 27 functions of ABI 1 as
    first built, all `otfft_c_*`; with the thread functions (CAPI-9) 32 on Linux (checked) and
    with the ARM64 library on an Apple M4. No test in `ctest` checks it.
*   **CAPI-9** `[done]` A plan has a thread count of its own: `otfft_c_complex_create_threads` and
    `otfft_c_real_create_threads` take `threads`: 0 follows the process (OpenMP's setting when the plan is made
    and when a transform is called, as `create`), 1 is one thread, N at most N threads, up to 4096 (more, or
    negative: `INVALID_ARGUMENT`). `otfft_c_complex_threads` and `otfft_c_real_threads` return the count a plan
    was made with. The plan sets the count for the calling thread while it is made (the algorithm and the number of
    work buffers follow the count, CFFT-8) and during each transform, and puts the caller's setting back before it
    returns: other plans, other threads and the caller's own OpenMP code are not affected (D84).
    `otfft_c_default_threads()` returns the setting a `threads == 0` plan follows, 1 in a build without OpenMP.
    With `threads == 1` no worker thread is started: with `OMP_NUM_THREADS=8` set for the process, the thread
    count of the process stays the same through transforms of 2^22 (complex and real), and grows from 4 to 12
    (Windows) and from 1 to 8 (Linux, macOS) with a plan that follows the setting. A transform still runs through an
    OpenMP region of a team of one; "no call into OpenMP at all" is not given (the library has 104 parallel
    regions, and only the one of the NEON two-phase classes is skipped with one thread). Transforms shorter than the thresholds of CFFT-11 (table there: 2^15 complex,
    2^16 real) stay on one thread whatever the count. (`otfft_c_threads_test`, run with `OMP_NUM_THREADS=8`; checked by switching the
    scoping off, which fails it)
    Added without a change of ABI version (CAPI-2).
*   **CAPI-10** `[planned]` The DCT and Bluestein plans are not offered; Bluestein is used by the complex plan
    where CFFT-7 says so.

Seen in upstream
----------------

*   Upstream 11.6e has a C99 interface in `C99/otfft_c.h` that wraps its internal classes. This one is new,
    on `OTFFT::Factory`, with the same file name and the prefix `otfft_c_`; the two are not compatible (D27,
    D79).

Decided
-------

*   D79: a C ABI of its own over the factory, opt-in, shared library with explicit exports.
*   D84: the thread count of a plan is scoped around its calls.
*   D85: the NEON backend value, ABI version unchanged.
*   D87: the version is the one of the fork, 11.6.

Questions
---------

*   Should ctest check the export list (CAPI-8)?
