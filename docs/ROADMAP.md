Roadmap
=======

What we plan to do next. Items have a stable id (`R<milestone>.<n>`). Mark
finished items with `[x]` and keep them; do not renumber. Behaviour changes
also go in `docs/spec/`, design choices in `docs/decisions.md`.

Milestone 1: Foundations
------------------------

*   [x] **R1.1** Run benchmarks: measure the transforms (complex, real, DCT,
    Bluestein) per backend and length, and record results in
    `docs/benchmarks.md`. Compared with FFTW, PocketFFT and KissFFT.
*   [x] **R1.2** Remove dependencies: Boost.Test replaced by vendored doctest
    (D8). The library itself never depended on Boost.
*   [x] **R1.3** Add examples: small buildable programs for the complex,
    real, DCT and Bluestein transforms, built by CMake.
    Done: `examples/` (D18, BLD-8). Each program checks its own result and
    `ctest` runs it. Not covered: the C++ API of a project that uses the
    library through `add_subdirectory` (no example project yet).

Milestone 1b: Fixes and speed found by the benchmarks
-----------------------------------------------------

*   [x] **R1.4** Prime lengths with `createComplexFFT`: wrong result from a
    prime factor of 46,341 (int overflow, [#16](https://github.com/DEWETRON/otfft/issues/16))
    and O(N^2) speed ([#17](https://github.com/DEWETRON/otfft/issues/17)). Fix, or route to
    Bluestein, and add a unit test for prime lengths.
    Done: lengths with a prime factor above 100 use Bluestein (D13,
    `unit_tests/otfft_prime_test.cpp`). Still open: the real FFT and DCT with
    such a half length (spec RFFT-6).
*   [x] **R1.5** Lengths with factors 3, 5 and 7 were 2x to 11x slower than FFTW
    (worst: N=10,080); now 1.2x to 1.4x for N = 480 to 100,000 (issue closed).
    Not done, no longer part of this item: N = 1,000,000 (1.55x, memory bound), lengths
    with the factors 11 and 13 (not measured), a radix-9 pass. Add a radix-7 butterfly and improve the mixed radix
    steps ([#18](https://github.com/DEWETRON/otfft/issues/18)).
    Done: the radix-7 butterfly (D15; a factor 7 is 1.9x to 5.5x faster) and
    the symmetric radix 3 and 5 butterflies (D16; a factor 5 is 1.1x to 1.4x
    faster, powers of 3 are unchanged). Measured against FFTW 3.3.10 (GCC, WSL2,
    Intel notebook): lengths with 3, 5 and 7 are now 1.9x to 2.2x slower than
    FFTW (N = 480, 1,000, 3,000, 10,080, 100,000; before 2.8x to 3.2x), so the
    "2x to 11x" of this item is now about 2x. The FFTW comparison on the Ryzen 9
    3900X (`docs/benchmarks.md`, "Lengths with factors 3, 5 and 7 against FFTW"):
    1.6x to 2.3x behind FFTW, N = 10,080 from 11.3x to 1.8x. Still open: close the
    rest of the gap.
    Analysed (`docs/benchmarks.md`, "Where the time goes in the mixed radix code"): the
    radix 3, 5 and 7 passes are two thirds of the time and work on one complex number at a time;
    a prototype with two values at once (256-bit) is 1.9x to 2.2x faster per pass and
    bit-identical; the first pass (radix 8, s = 1) is 28% of the passes and 3 to 4 times slower
    per point than the later ones, cause not isolated. Done (D28): the AVX passes for the radix 3, 5 and 7 core passes, forward and
    inverse, serial and OpenMP: 1.15x to 1.37x faster for N = 480 to 100,000, N = 10,080
    1.27x; N = 1,000,000 unchanged. First pass (radix 8 and 4 with s = 1) with two values of p at once
    (D29): a further 1.11x to 1.23x for N = 480 to 100,000, N = 1,000,000 unchanged. Still open:
    the end passes, the passes with an odd s (odd lengths, and radix 3, 5, 7 passes before any
    factor 2), a radix-9 pass.
    FFTW comparison after D28 and D29 (`docs/benchmarks.md`, 2026-11-25, Ryzen 9 3900X, one
    thread): OTFFT is 1.2x to 1.4x behind FFTW for N = 480 to 100,000 (before 1.8x to 2.3x),
    N = 1,000,000 1.55x (unchanged, now the largest gap).
    Placement of the work buffer (D31): the speed depended on the distance between the input and the
    work buffer by up to 3.4x; with a fixed distance the worst case of mixed radix lengths with a large
    power-of-two factor is 1.6x to 2.6x faster, N = 100,000 1.16x (1.30x to 1.13x behind FFTW). Not
    measured on another CPU.
*   [x] **R1.6** OpenMP: do not thread below the break-even size (N=16,384 was
    2.5x slower with 12 threads) and scale better above it (1.8x at 4M points,
    [#19](https://github.com/DEWETRON/otfft/issues/19), closed).
    Both parts are done (below). Not part of this item any more, tracked under R1.8: 12 threads
    at 2^16 to 2^19 (FFTW up to 1.75x faster on cached data in the README snapshot of 2026-12-14),
    the built-in threaded table, guided against static schedule, the eight-step thresholds,
    two threads at 2^18, the SSE2 and AVX backends and other CPUs.
    Done: the first part (D17): per-class thresholds at the measured break-even and
    the serial table below 2^15 with several threads (N=16,384 with 4 and 8
    threads on the Intel notebook: from a collapse to the 1-thread speed). Thresholds of the mixed radix code (2^19), the real FFT and the DCT (2^20) at the measured
    break-even on the Ryzen 9 3900X (D30): the loss with 12 threads of 0.45x to 0.8x between 2^15 and
    2^18 is gone. Bluestein and the power-of-two classes were checked on the Ryzen with the changed
    library and show no loss (one length, Bluestein N = 32,771, 0.91x with 12 threads). Still open: the eight-step thresholds (only reachable from 2^15 through the
    factory, no loss seen), two threads at 2^18 (SixStep 0.83x), and a run on the Intel notebook
    and the 9950X. Scaling
    above the break-even: the TwoPhase algorithm (D35, spec CFFT-17 to CFFT-19) needs 0.60 to 0.83 of the time from
    2^20 with 2 to 16 threads on the 9950X (AVX2 backend), and from 2^18 or 2^16 as the table says. Not measured:
    the SSE2 and AVX backends, other CPUs. Earlier, scaling improved for the lengths where the table uses SixStep
    (R1.10: SixStep 1.5x to 2.5x faster from 2^19, N = 4,194,304 with 8 threads
    1.19x complex, 1.82x real); the table still picks SixStep where DIF8 is
    faster on the Intel notebook (R1.8).
*   [x] **R1.7** Decide whether the AVX2 backend is worth keeping (no gain over
    AVX in the benchmarks); recheck after R2.1.
    Decided: keep it (D21). The "no gain" was a build flag gap: GCC and Clang
    do not enable FMA with `-mavx2` and the flags had no `-mfma`. With it the
    AVX2 backend is 5% to 7% faster over all sizes and 10% to 18% faster at N = 64 to
    4,096 (GCC 15.2, one thread, Intel notebook); MSVC already had it. The
    backend is now chosen only on CPUs with AVX2 and FMA, and
    `otfft_backend_test` checks the flags. Not done: a run on the Ryzen and with
    Clang; the recheck after R2.1 (AVX-512) stays.

Milestone 1c: Catch up with upstream 11.6e
------------------------------------------

Background and measurements: `docs/upstream-comparison.md`.

*   [ ] **R1.8** Re-tune the per-size algorithm table
    (`src/otfft_algo.cpp`) for the machines we care about: port upstream's
    `ffttune` or add a run-time tuner. Upstream's table alone gave +28% to
    +94% for N = 2^16 to 2^20 on the benchmark machine.
    Done: the tool, `tools/ffttune.cpp` (`-DOTFFT_BUILD_TOOLS=ON`, D12), the
    baselines on an Intel and an AMD CPU, and a new table for one thread
    (D14, 1.15x to 1.87x faster from N = 16,384 on the Intel notebook). Still
    open: re-tune the table used with more than one thread (it is the old
    table; one 12-thread run exists, with odd results at 2^19 and 2^21), and
    check the new serial table on the Ryzen with the library, not only with
    `ffttune`.
    After R1.9 the best class at 2^18 to 2^22 differs between MSVC and GCC
    (`docs/benchmarks.md`, "Exp kernels (R1.9)"), so the table has to be tuned
    again for the exp kernels, on more than one machine and compiler.
    Done for the NEON backend, which has its own tables, from one CPU (D83).
    Measured target (2026-11-24, `docs/benchmarks.md`): the fork reaches 0.5 to
    0.6 of upstream 11.6e for complex N = 65,536 to 524,288 with one thread.
    Run-time part: a tuning file can replace the built-in tables (D22, FAC-9 to
    FAC-13), and `ffttune --out` writes one (D23). Still open: the choice of the
    built-in default.
    Threaded table: DIF4 at 2^16 and 2^17 (D25; Ryzen 9 3900X, 4 to 24 threads, GCC). Still
    open: the rest of the threaded table (2^15, 2^19, 2^20, 2^24 are unstable), and a
    run on the Intel notebook and the 9950X.
*   [x] **R1.9** Port the `exp` kernels (`otfft_avx{dif,dit}{8,16}exp.h`,
    `init_Wq`, `init_Wr`, `EXP_THRESHOLD = 2^18`) from upstream 11.6e.
    Done: the four kernel files, `EXP_THRESHOLD = 2^18` and a test of every
    class, backend and function (D19, CFFT-12). `init_Wq` and `init_Wr` are not
    used by upstream 11.6e, so they were not ported. Not a speed gain yet: on the
    Intel notebook the best class changes by 0.93x to 1.13x (DIT16 is faster on both
    compilers, DIF16 only with GCC); the Ryzen, where the gap to FFTW is largest,
    has not been run. The table is not retuned for the new kernels (see R1.8).
*   [x] **R1.10** Port the OpenMP changes of 11.6e: two six-step thresholds,
    `schedule(static)` and `guided`, `omp sections` in the eight-step; then
    re-measure for issue [#19](https://github.com/DEWETRON/otfft/issues/19).
    Measured target: real and DCT with 12 threads from N = 262,144 are 0.5 to
    0.8 of upstream.
    Done (D20, CFFT-13): the three changes and a test of every variant. The
    eight-step code from 2^19 ran its six-step parts on one thread (a missing
    `omp parallel`, not in upstream); now SixStep is 1.5x to 2.5x faster there
    (4 and 8 threads, Intel notebook), and through the library with 8 threads
    N = 4,194,304 is 1.19x (complex), 1.82x (real) and 1.58x (DCT) faster. The
    guided threshold is 2^17, not upstream's 2^16 (0.7x to 0.8x at N = 2^16).
    Not done: the comparison with upstream at 12 threads and a run on the Ryzen;
    at N = 262,144 nothing changed measurably.
*   [x] **R1.11** After R1.8 to R1.10: update the version strings (still
    11.4xv) and the sync statement in the README. Try to get upstream 11.5e
    to find which changes came when.
    Done (D26): the README states which parts come from 11.6e. The version strings are
    not changed: no file is identical to 11.6e, so `11.6e` in a header would claim a sync
    that is not there. 11.5e: the download page links `otfft-11.5e.tar.gz`, but the server
    answers 404 (checked 2026-11-25), so it could not be compared. R1.8 is still open, which
    the item's "after" did not wait for.
*   [x] **R1.12** Report the `(i*j)%k` overflow and the O(N^2) generic radix
    (issues #16 to #18) to the upstream author; the code is identical in
    11.6e.
    Closed without sending (2026-11-25): the author (Takuya Okahisa, "OK Ojisan") lists no
    email address, tracker or account on the download page, in the 11.6e README or in
    `LICENSE.txt`, so there is no channel. Both bugs were confirmed on the unmodified
    11.6e sources (prime N up to 30,011 correct and O(N^2); from N = 50,021 a segmentation
    fault). The finished report is `docs/upstream-report-prime-lengths.md`; send it if a
    contact turns up. The fork is not affected (D13).
*   [x] **R1.13** Decide whether to take over the C99 and Fortran 2003
    interfaces, and the upstream benchmark programs, from 11.6e.
    Decided: none of them (D27). Reopen when a user needs a C or Fortran interface.
    The C interface was reopened by R1.14.
*   [x] **R1.14** A C interface for other languages (otfft-rs, issue #111): `c_api/otfft_c.h`, optional
    target `otfft_c`, complex and real plans, spec `capi.md`, D79. Done. A thread count per plan
    (issue #113, D84); the table of lengths where threads start (CFFT-11) and the OpenMP runtime named in the release notes (D88).
    macOS ARM64 and a CI job there (D85). Not done: the DCT, a clang-cl build, a library that loads without OpenMP.
*   [ ] **R1.15** Release artefacts for other languages: shared libraries per platform with a manifest
    ([#112](https://github.com/DEWETRON/otfft/issues/112), D80). Done: the release workflow for Windows
    and Linux x86-64, `manifest.json`, `SHA256SUMS`, symbols, licence text, `tools/release/otfft_fetch.py`.
    Done: macOS ARM64 with its OpenMP runtime (D85, spec BLD-17).
    The AVX-512 backend is in the x86-64 libraries, opt-in (issue #114, D86).
    The workflow published its first pre-release, `v11.6.0-rc1`.
    Not done: a final release made by the workflow, Linux AArch64 (R2.2).

Milestone 2: Platforms
----------------------

*   [ ] **R2.1** Support newer AMD64 instruction set extensions (beyond
    SSE2, AVX and AVX2, for example AVX-512), selected at run time like the
    existing backends (D3).
    Done (D32, spec FAC-14, BLD-10): the groundwork. `-DOTFFT_WITH_AVX512=ON` builds a fourth backend
    (the AVX2 code compiled for AVX512F, DQ and VL), run-time detection including the operating
    system state, `OPTIMIZED_FFT_AVX512` (explicit only, never `AUTO`), the `avx512` name in tuning
    files, and tests; built and tested with GCC on a CPU **without** AVX-512. Still open: the 512-bit
    kernels (upstream 11.6e has none, only helper functions in `otfft_misc.h`; **corrected by D95:** the radix-8 and
    radix-16 kernels use those helpers, so they run 512-bit already), the decision whether `AUTO` may choose it (frequency effects on some Intel CPUs), the Clang and
    MSVC builds, and `ffttune` support for the backend.
    Run on the Ryzen 9 9950X (2026-11-26): FAC-15 passes (all 79 test cases). `otfft_bench` has the
    backend (`OTFFT-avx512`): on one thread it is a median 3% faster than AVX2 over 51 cases (up to
    20% at 2^18 and above), with 16 threads there is no difference, and FFTW with 16 threads is 2.3x to
    4.3x faster than both at large powers of two (section "AVX-512 backend against AVX2 and FFTW" of
    `docs/benchmarks.md`).
    Run on an Intel Core i7-1165G7 with MSVC (2026-12-19): the MSVC build works and the whole suite passes; on one
    thread AVX-512 is a median 7% faster than AVX2 over 51 cases and 25% to 30% faster at 2^20 and 2^22 in every round,
    no case reliably slower (section "AVX-512 backend on an Intel CPU (Core i7-1165G7)"); a repeat run the same day gave
    a median 1% and 16% to 21% at those sizes, with some cases 3% to 6% slower (D95).
    Done (D93, spec FAC-10, FAC-14, BLD-7, CAPI-5): `AUTO` chooses the backend on a CPU that can run it, the backend uses
    `avx2` tuning entries when it has none of its own, and `ffttune --backend avx512`.
    Done (D95): the radix-8 and radix-16 kernels turned out to use 512-bit vectors already; against a 256-bit build they are
    2% to 3% faster on the i7-1165G7, so they stay. Still open: 512-bit code in the other kernels (ZMM registers appear
    only in the radix-8 and radix-16 `exp` kernels), the Clang build, and a CPU with a large AVX-512 clock penalty.
    Written (D96, spec CFFT-34), **not run on AVX-512 hardware**: a radix-32 pass in the DIT16 exp kernel (2^18 and up), built
    with MSVC and GCC 15.2. Still to do: run `otfft_exp_test` and `otfft_bench` on an AVX-512 CPU and keep or drop it by the numbers.
*   [ ] **R2.2** Support ARM64 (NEON), including a CI job and the same
    run-time backend choice.
    Done (D81, spec BLD-14, BLD-15): the macOS build (OpenMP from Homebrew, linker options, compiler flags by
    target architecture). Done (D82, spec FAC-16, BLD-16, CFFT-30): the NEON backend on macOS and its CI job.
    Done (D83, spec CFFT-16, CFFT-31): algorithm tables and buffer distance measured on an Apple M4.
    Done (D85): the C interface and the macOS release target. Done (D90, spec RFFT-16): a work buffer for the FFT inside the
    real FFT. Done (D91, dropped with D94): `RealDIT` on NEON for several threads. Done (D92, spec CFFT-32): a threaded complex FFT
    of its own for powers of two. Done (D94, spec CFFT-33): the same for other lengths, with any number of threads.
    Still open: Linux AArch64.

Notes
-----

*   R1.1 comes first: it gives the baseline R2.1 and R2.2 are judged against.
