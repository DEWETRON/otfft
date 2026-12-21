Decisions
=========

Why OTFFT (DEWETRON fork) is built the way it is. Each entry gives the
decision, the reason, and what would make us revisit it. Add new entries at
the end; mark replaced ones as superseded rather than deleting them.

Context
-------

**Goal:** a fast FFT library for measurement software, kept close to upstream
OTFFT (Stockham algorithm, AVX, template metaprogramming) so upstream
improvements can be merged.

Entries were written from the repository history and the code; where a date
or owner is unknown it is left out.

D1: Stay in sync with upstream OTFFT
------------------------------------
*   **What:** upstream (<http://wwwa.pikara.ne.jp/okojisan/otfft-en/download.html>) changes (from 11.5 on) are merged in small pull
    requests (#5, #6, #7).
*   **Why:** upstream holds the algorithms; our value is packaging and tests.
*   **Revisit when:** upstream stops, or our changes outgrow merging.

D2: Abstract interfaces behind a factory
----------------------------------------
*   **What:** `ComplexFFT`, `RealFFT`, `RealDCT` are abstract classes created
    by `OTFFT::Factory`. Smart pointers use a custom deleter.
*   **Why:** the caller needs no knowledge of which CPU backend runs.
*   **Rejected:** upstream's concrete classes only; they tie the caller to one
    instruction set at compile time.

D3: One library per CPU backend
-------------------------------
*   **What:** SSE2, AVX and AVX2 are compiled separately and picked at run
    time (`OPTIMIZED_FFT_AUTO`).
*   **Why:** one binary runs well on old and new CPUs.
*   **Risk:** more build time and larger binaries.

D4: Keep upstream normalisation names
-------------------------------------
*   **What:** `fwd` scales by 1/N, `inv` does not; `0`, `u`, `n` variants as
    upstream.
*   **Why:** existing callers and upstream merges.
*   **Revisit when:** a breaking release is acceptable.

D5: Bluestein for arbitrary lengths
-----------------------------------
*   **What:** `createBluesteinFFT` handles lengths the mixed radix does not.
*   **Why:** callers had inputs with prime lengths.

D6: Standard OpenMP
-------------------
*   **What:** use `#pragma omp` from the compiler, not a custom thread layer.
*   **Why:** portable across GCC and Visual Studio.

D7: Specs and decisions live in `docs/`
---------------------------------------
*   **What:** `docs/spec/` holds behaviour rules with ids and status tags;
    this file holds decisions. `AGENTS.md` holds working rules.
*   **Why:** same layout as the other glaure projects.

D8: doctest instead of Boost.Test
---------------------------------
*   **What:** unit tests use doctest 2.4.11, vendored as one header in
    `third_party/doctest`. `BOOST_CHECK_CLOSE` is kept as `CHECK_CLOSE_PCT`
    (same strong percent comparison) in `unit_tests/otfft_test_checks.h`.
*   **Why:** Boost was needed only by the tests. It had to be installed on every
    CI machine, `FindBoost` is gone from CMake 4, and about 80 lines of
    Boost link logic had no caller.
*   **Rejected:** a home-made test macro set (we would have to maintain it).
*   **Done:** CI no longer installs Boost; stale Boost CMake code, `.travis.yml`
    and the duplicate `appyeyor.yml` removed.
*   **Revisit when:** doctest stops being maintained.

D9: GitHub Actions is the only CI
---------------------------------
*   **What:** `.github/workflows/cmake.yml` builds and tests on Ubuntu and
    Windows. AppVeyor (`.appveyor.yml`) and Shippable (`.shippable.yml`) are
    removed, like Travis before.
*   **Why:** the AppVeyor config built only tags on Visual Studio 2013/2017
    images that cannot run our CMake 3.22 minimum; Shippable has shut down.
*   **Revisit when:** we need compilers or platforms GitHub runners lack
    (for example ARM64, roadmap R2.2).

D10: Benchmark against FFTW, PocketFFT and KissFFT
--------------------------------------------------
*   **What:** `benchmarks/` holds a small in-repo harness (no Google Benchmark)
    and adapters for each library. Every result is checked against PocketFFT
    before it is timed. Results go to `docs/benchmarks.md` and
    `docs/benchmark-data/<date>/`.
*   **Why:** roadmap R1.1, and a baseline for the ARM64 and AVX-512 work.
*   **Limit:** FFTW is GPL, so it is found on the system and linked only into
    the benchmark tool; it is never vendored. PocketFFT and KissFFT (BSD) are
    vendored.
*   **Not in CI:** shared runners are too noisy; CI only builds it if asked.
*   **Revisit when:** we want trend tracking, or a quieter benchmark machine.

D11: Benchmark upstream OTFFT through an optional CMake variable
----------------------------------------------------------------
*   **What:** `-DOTFFT_UPSTREAM_DIR=<dir>` builds the sources of an upstream
    OTFFT release as a separate library and a second tool,
    `otfft_bench_upstream`, using the same harness. `benchmarks/compare_upstream.py`
    compares two result files.
*   **Why:** the OTFFT author's published numbers could not be matched, and only
    a same-machine, same-session run of upstream code shows whether this fork
    lost speed. Result: `docs/benchmarks.md`.
*   **Limit:** upstream sources are not vendored; the option is off by default and the
    caller supplies the directory.
*   **Revisit when:** the fork is resynchronised with upstream (R1.8 to R1.11).

D12: ffttune prints the algorithm table, it does not generate library files
---------------------------------------------------------------------------
*   **What:** `tools/ffttune.cpp`, built with `-DOTFFT_BUILD_TOOLS=ON` (off by
    default), is the port of upstream's `ffttune` (roadmap R1.8). It times the
    seven algorithms (DIF4, DIT4, DIF8, DIT8, DIF16, DIT16, SixStep) per
    power-of-two length with the fork's own classes of one backend, checks each
    result against DIF4, and prints a table and the `case` lines for the switch
    in `src/otfft_algo.cpp`. `--out FILE` wrote those lines to a file (replaced by a
    tuning file in D23; the lines are still printed).
*   **Why:** the table decides the speed for large N, and the best choice
    depends on CPU, compiler and thread count (`docs/benchmarks.md`, "Algorithm
    selection baseline"). Upstream's tool writes nine `otfft_gen_*.h` files
    that the library includes; here a person reads the numbers and edits the
    switch, so a table is only changed after it was measured on the machines we
    care about, and in a reviewed pull request with a test.
*   **Rejected:** generated headers included by `src/otfft_algo.cpp` (a tuning
    run on one machine would change the library silently); a run-time tuner
    (planning time and noise, left to R1.8).
*   **Limit:** one backend and one thread count per run; the medians of 9
    batches are not noise-free (the tool marks results within 5% as ties).
    CI builds and runs the tool only if asked.
*   **Revisit when:** the table is re-tuned (R1.8), or run-time tuning is wanted.

D13: createComplexFFT uses Bluestein for lengths with a large prime factor
--------------------------------------------------------------------------
*   **What:** `FFT::setup(n)` (the class behind `createComplexFFT`) builds a
    `Bluestein` object when `n` has a prime factor above 100, and the mixed
    radix code otherwise. The check is in the class, not the factory, so
    `setup(n)` on an existing object also switches. Roadmap R1.4.
*   **Why:** the mixed radix code has butterflies only for 2, 3, 4, 5 and 8;
    any other prime factor k costs O(k) per point, so primes were O(N^2) (48 s at
    N=100,003, issue #17). From k = 46,341 the index `(i*j)%k` overflowed `int`
    and the result was wrong (issue #16). On one Intel notebook the Bluestein
    FFT was as fast or faster from k = 53 to 79 and 2x to 17x faster from
    k = 127; the limit 100 sits between. The index is also computed without
    `%` and without overflow now, in all eight generic loops, so the mixed
    radix code stays correct for any factor.
*   **Rejected:** only fixing the overflow (still O(N^2)); a Bluestein path for
    every length (slower for smooth lengths); a radix-7, 11, 13 butterfly
    (R1.5 is about 7 and smooth lengths, separate work).
*   **Limit:** the real FFT and the DCT of length N call the complex FFT of
    length N/2 directly and are not routed (spec RFFT-6). Factors between 53 and
    79 are close to the crossover; the limit was measured on one CPU and one
    compiler and may move with R1.5.
*   **Revisit when:** R1.5 adds butterflies for more factors, or measurements
    on other CPUs (Ryzen, ARM64) put the crossover elsewhere.

D14: two algorithm tables for the power-of-two FFT, chosen by the thread count
------------------------------------------------------------------------------
*   **What:** `src/otfft_algo.cpp` has two tables of the algorithm per length
    2^1 to 2^24 (DIF4, DIT4, DIF8, DIT8, DIF16, DIT16, SixStep).
    `ALGORITHM_SERIAL` is used when `omp_get_max_threads()` is 1 (or the library
    has no OpenMP) when the plan is made, `ALGORITHM_THREADED` otherwise.
    `ALGORITHM_THREADED` is the table the fork had so far (upstream's);
    `ALGORITHM_SERIAL` differs from it from 2^14. Roadmap R1.8.
*   **Why:** `tools/ffttune` (D12) on an Intel Core Ultra 7 268V (MSVC) and an
    AMD Ryzen 9 9950X (GCC) showed that the old table loses 1.1x to 3.3x with one
    thread from 2^14 (SixStep at 2^16 and above), but that SixStep is the best
    choice with 12 threads (the other algorithms scale poorly: DIF8 at 2^20 is
    2.9x slower). One table cannot serve both, and the two machines also
    disagree on the best one-thread algorithm (Intel DIF8 almost everywhere;
    Ryzen DIF4 at 2^13 to 2^19). `ALGORITHM_SERIAL` takes, for each length from
    2^14, the algorithm with the smallest slowdown on the worse machine (at most
    1.26x of the fastest on either).
*   **Rejected:** one new table for every case (slows threaded runs at large N);
    generated headers (D12); a run-time tuner (R1.8 keeps it as an option).
*   **Limit:** the thread table is not re-tuned (one 12-thread run on one CPU
    only, with odd results at 2^19 and 2^21); the serial table comes from
    two CPUs, one thread, AVX2, and its choices at 2^22 and 2^23 are within
    5% of others. The table is chosen when the plan is made, so changing the
    thread count afterwards does not change the plan. Other backends (SSE2) use
    the same tables.
*   **Revisit when:** a threaded retune exists, or R1.6 (do not thread below the
    break-even size) changes which algorithms scale, or other CPUs (ARM64) are
    measured.

D15: radix-7 butterfly in the symmetric form
--------------------------------------------
*   **What:** `src/otfft_mixedradix.h` has a radix-7 butterfly (`fwdend7`,
    `fwdcore7`, `invend7`, `invcore7` and the OpenMP versions with `p`), called
    when the remaining length is divisible by 7 after 8, 4, 2, 5 and 3. It
    computes the 7-point DFT from the sums and differences of the symmetric
    pairs (x1+x6, x2+x5, x3+x4 and the differences) with real constants (the
    cosines and sines of 2 pi k / 7), 18 multiplications by a real number per
    butterfly instead of 36 complex ones. The twiddle factors of the core
    step are read from the table (`W[k*sp]`, inverse `W[N-k*sp]`), not built
    by repeated multiplication. Roadmap R1.5, issue #18.
*   **Why:** a factor 7 used the generic loop (O(7) complex multiplications per
    output with a table lookup each); N=10,080 was 11x slower than FFTW on the
    Ryzen. Now a factor 7 is 1.9x to 5.5x faster and costs about the same per
    point as 3 and 5.
*   **Rejected:** the same plain form as the radix 3 and 5 butterflies (no
    gain from symmetry); butterflies for 11 and 13 (factors above 7 up to 100
    stay in the generic code, above 100 they use Bluestein, D13).
*   **Limit:** the results differ from the old code in the last bits (other
    order of operations). Only the Intel notebook with MSVC was measured.
*   **Revisit when:** the radix 3 and 5 butterflies are changed to the
    symmetric form (R1.5), or when R2.1 and R2.2 need other kernels.

D16: radix-3 and radix-5 butterflies in the symmetric form
-----------------------------------------------------------
*   **What:** the radix-3 and radix-5 butterflies in `src/otfft_mixedradix.h`
    (`fwdend3`, `fwdcore3`, `fwdend5`, `fwdcore5`, the inverse ones and the
    OpenMP versions with `p`) use the same symmetric form as the radix-7
    butterfly (D15): sums and differences of the symmetric pairs with real
    constants, one `bfly3` and one `bfly5` kernel shared by all of them. The
    twiddle factors of the core step are read from the table (`W[k*sp]`,
    inverse `W[N-k*sp]`). The end functions no longer take the twiddle table.
    Roadmap R1.5, issue #18.
*   **Why:** 2 and 8 real multiplications instead of 4 and 16 complex ones per
    butterfly. Measured on the Intel notebook: lengths with a factor 5 are 1.1x
    to 1.4x faster. Powers of 3 do not change measurably (probably the
    radix-3 pass was already cheap; not investigated), but the code is shared
    with the other radices and not slower beyond noise.
*   **Rejected:** keeping the plain form for radix 3 (no gain, but two forms of
    the same idea in one file); a hand-written radix-9 or radix-25 pass (more
    code for lengths that are rare).
*   **Limit:** the results differ from the old code in the last bits (other
    order of operations). Measured on one CPU, with MSVC and with GCC (WSL2); on
    that CPU the transform is still about 2x slower than FFTW for lengths with
    3, 5 and 7 (docs/benchmarks.md), so the butterflies were not the only cost.
*   **Revisit when:** FFTW comparison shows that the pass structure (number of
    passes, memory traffic) and not the butterflies is the remaining cost, or
    R2.1 and R2.2 need other kernels.

D17: threading thresholds at the measured break-even
----------------------------------------------------
*   **What:** each AVX algorithm class starts to use OpenMP threads from a length
    given by its `OMP_THRESHOLD` (`src/otfft_avx*.h`). New values (log2): DIF4 18,
    DIT4 16, DIF8 16, DIT8 16, DIF16 15, DIT16 14; SixStep stays at 14. With more
    than one thread the threaded table of D14 is used only from 2^15
    (`THREADED_MIN_LOG` in `src/otfft_algo.cpp`), below it the serial table.
    Roadmap R1.6, issue #19.
*   **Why:** measured with `tools/ffttune` (D12) on a Ryzen 9 9950X (12 threads)
    and an Intel Core Ultra 7 268V (2 to 8 threads): the old thresholds (2^11 to
    2^13) made the transform 1.1x to 3.2x slower than with one thread on the Ryzen,
    and the best threaded transform was slower than the best serial one up to 2^14
    (1.5x at 2^13). On the Intel notebook N=16,384 with 4 and 8 threads ran at
    under 1% of the one-thread speed before, and at the one-thread speed after.
*   **Rejected:** one threshold for all classes (on the Ryzen the break-even of the
    classes differs by up to 2^6, from 2^14 to 2^20); thresholds that depend on the thread count or the CPU (the data
    do not show a rule: the break-even of one class changes by 2^4 between two
    CPUs); the Ryzen-only values (2^18 to 2^20 for the radix-4 and radix-8
    classes, which would give up the 2-thread gain on the Intel notebook from
    2^14).
*   **Limit:** a compromise for DIF4, DIT4, DIF8 and DIT8 (2^16 and 2^18,
    from two CPUs); 1.0x to 1.4x losses remain at 2^16 to 2^17 on the Ryzen with
    12 threads. Not run on the Ryzen with the changed library. The thresholds of
    the eight-step, mixed radix, real FFT, DCT and Bluestein code are not
    changed (not measured). The best algorithm with threads still differs
    between the two CPUs (R1.8).
*   **Revisit when:** the threaded table is retuned (R1.8), the Ryzen result is in,
    or a run-time calibration of the break-even is added.

D18: examples check their own result and run under ctest
--------------------------------------------------------
*   **What:** `examples/` has one small program per transform (complex, real,
    DCT, Bluestein). Each one compares its output with a direct formula or a
    round trip, prints the numbers, and returns 0 only if the checks pass.
    `ctest` runs them (`example.<name>`). `OTFFT_BUILD_EXAMPLES` is ON for the
    top-level project and OFF in a subproject. Roadmap R1.3, spec BLD-8.
*   **Why:** an example that nobody runs stops compiling or stops being true
    (for instance the real FFT output length N, not N/2+1, or the scaling of
    `fwd` and `inv`). Running them in the CI that already runs `ctest` costs
    about 10 seconds and needs no new job.
*   **Rejected:** examples that only print (nothing fails when the API
    changes); a separate CI job (no gain); the examples as doctest cases (they
    would not show what a user program looks like).
*   **Limit:** the checks are tolerance checks, not speed checks. The
    examples use the factory API only, with C++11, like the public header.
*   **Revisit when:** a subproject example (a CMake project that uses
    `add_subdirectory(otfft)`) is wanted, or examples for a new backend (R2.1).

D19: exp kernels for the large radix-8 and radix-16 transforms
---------------------------------------------------------------
*   **What:** from N = 2^18 (`EXP_THRESHOLD`, as upstream) the classes DIF8, DIT8, DIF16
    and DIT16 call the exp kernels in `src/otfft_avx{dif,dit}{8,16}exp.h`, ported from
    upstream 11.6e. They compute the twiddle factors in registers (`expj`) and keep no
    weight table (`W = 0` from 2^18). The headers are the upstream ones in the fork's
    namespace, with the entry points `inline`; the body is not re-indented, to keep the
    diff to upstream small. Roadmap R1.9, spec CFFT-12.
*   **Why:** the roadmap asks for them, and the large-N transforms read a table of N/8 to
    N complex numbers from memory in the old path. Measured on the Intel notebook the
    effect is within -7% to +13% for the best class, so the reason to keep them is
    upstream parity and the Ryzen result, not a shown gain (`docs/benchmarks.md`,
    "Exp kernels (R1.9)").
*   **Rejected:** porting `init_Wq` and `init_Wr` (named in the roadmap item; upstream
    11.6e never calls them); changing the algorithm table in the same step (the noise at
    one machine is 5% to 20%, and MSVC and GCC disagree about the best class, so a table
    from this data would be a guess); a different `EXP_THRESHOLD` per class (the same
    data does not say where each class gains: DIF16 gains with GCC and loses with MSVC).
*   **Limit:** no gain shown on the Intel notebook (neutral to +13%); not run on the
    Ryzen. Under GCC the unchanged table now picks DIF8 for 2^18 to 2^21, which is 5% to
    12% slower than before for that class while DIF16 and DIT16 became up to 35% faster.
*   **Revisit when:** the Ryzen result is in; then retune the table (R1.8) and decide a
    threshold per class.

D20: one parallel region for the eight-step code, guided schedule from 2^18
---------------------------------------------------------------------------
*   **What:** in `src/otfft_eightstep.h`, from N = 2^19 (`OMP_THRESHOLD2`) the whole step
    runs in one `omp parallel` region (as upstream 11.6e); below it the eight sub-transforms
    are `omp sections`; the last loop is `nowait`. In `src/otfft_sixstepsq.h` there are two
    thresholds: `OMP_THRESHOLD1 = 2^14` (one thread below), a static schedule from there
    (`part2`) and a guided schedule from `OMP_THRESHOLD2 = 2^17` (`part3`, new), that is
    from 2^18 because the square code exists for even log2 N only. The weight-table set-up in
    `src/otfft_algo_sixstep.cpp` uses `OMP_THRESHOLD1` (same value as before). Roadmap R1.10,
    issue #19, spec CFFT-13.
*   **Why:** the eight-step code called the six-step `part2` outside a parallel region, so its
    `omp for` loops ran on one thread; one region fixes that (SixStep 1.5x to 2.5x faster at
    2^19 to 2^23 with 4 and 8 threads). The guided schedule balances the triangular loops over
    block pairs. See `docs/benchmarks.md`, "OpenMP structure of the eight-step and six-step
    code (R1.10)".
*   **Rejected:** upstream's guided threshold 2^16 (the guided schedule was 0.70x to 0.81x of
    static at N = 2^16 with 8 and 4 threads on the Intel notebook; library speed there did
    not change with the static one); removing the fork's `firstprivate` clauses (not part of
    the problem, kept); changing the algorithm table in the same step (the table is R1.8).
*   **Limit:** one CPU (8 cores, MSVC) with 4 and 8 threads; not run on the Ryzen with 12 or
    16 threads, nor with GCC for speed. With 4 threads the guided schedule is neutral to
    16% slower at 2^18 to 2^20 and with 8 threads up to 1.44x faster. SixStep is still not the
    best class at 2^19 and above on this CPU, so `createComplexFFT` gains only where the table
    selects it.
*   **Revisit when:** the Ryzen result is in (the guided threshold may be lower there), or
    the threaded table is retuned (R1.8).

D21: keep the AVX2 backend, build it with FMA everywhere
--------------------------------------------------------
*   **What:** the AVX2 backend stays. The GCC and Clang flags for it are `-mavx2 -mfma` (CMake);
    the run-time check chooses it only if the CPU has AVX2 and FMA (`CPU_FEATURE_AVX2` in
    `src/otfft.cpp` includes the FMA bit); every backend reports how it was compiled
    (`compiledWithAvx`, `compiledWithAvx2`, `compiledWithFma` in `src/otfft_algo.cpp`) and
    `otfft_backend_test` checks it. Roadmap R1.7, spec FAC-8 and BLD-9.
*   **Why:** the backends share all code and differ in flags. The complex multiplication uses FMA
    where `__FMA__` is defined; MSVC defines it for `/arch:AVX2`, GCC and Clang need `-mfma`.
    Without it the GCC AVX2 backend was up to 3% slower than AVX (the "no gain" of R1.1); with it
    5% to 7% faster over all sizes and 10% to 18% faster at N = 64 to 4,096 (`docs/benchmarks.md`,
    "AVX2 backend: FMA with GCC and Clang (R1.7)").
*   **Rejected:** removing the AVX2 backend (it would give up the MSVC gain of 1.06x to 1.10x and
    this one, to save build time); `-march=haswell` or `-march=native`
    (ties the build to a CPU generation or the build machine); FMA in the AVX or SSE2 backend (an
    AVX-only CPU has no FMA, the code would crash there); a run-time FMA switch inside one
    backend (every call would branch).
*   **Limit:** measured with GCC 15.2, one thread, on one CPU (Core Ultra 7 268V). Not run on the
    Ryzen or with Clang. The Intel compiler flags were not changed. A CPU with AVX2 and no FMA
    (not known to exist in hardware) would use the AVX backend. The dispatch is not unit tested
    (no way to fake CPUID); `otfft_backend_test` checks the build flags only.
*   **Revisit when:** R2.1 adds AVX-512 (the roadmap item asks for a recheck), or the Ryzen shows
    no gain.

D22: run-time tuning file for the algorithm tables
--------------------------------------------------
*   **What:** `OTFFT::loadTuningFile(path, error)` and `OTFFT::resetTuning()` in `inc/otfft.h`.
    A text file (`otfft-tuning 1`, entries `<backend> <serial|threaded> <log2 N> <algorithm>`)
    overrides the built-in tables of `src/otfft_algo.cpp` for the lengths it lists. The store
    is in the common library (`src/otfft_tuning.cpp`), shared by the three backends, and
    guarded by a mutex; `selectAlgorithm` asks it first. Roadmap R1.8, spec FAC-9 to FAC-13.
*   **Why:** the best algorithm differs by machine and compiler (Intel notebook with MSVC, Ryzen
    9 9950X and 3900X with GCC: DIF8 against DIF4 at 2^17 and 2^18, `docs/benchmarks.md`), and
    one built-in table can only be the compromise with the smallest worst slowdown. A file
    lets a machine use its own optimum without a rebuild; the built-in table stays the default.
*   **Rejected:** a tuner inside the library that measures at first use (slow, noisy by a few
    percent, results change between runs); generating source for compilation as upstream's
    `ffttune` does (needs a rebuild per machine); merging a new file into the old one (the
    result would depend on the order of calls); accepting algorithm numbers (names are
    readable and cannot be mistaken for the table's numbering).
*   **Limit:** the file is not checked against the machine (CPU, compiler, thread count), so a
    file from another machine is used as it is. (`ffttune --out` writes this format since D23.)
    No environment variable loads a file. The built-in tables are not changed.
    The tables are per backend and per serial/threaded, not per thread count.
*   **Revisit when:** a wrong file from
    another machine causes trouble (then record the CPU and compiler in the file and check them).

D23: `ffttune --out` writes a tuning file
-----------------------------------------
*   **What:** `--out FILE` writes the format of D22 (spec FAC-10) instead of the `case` lines: the
    `serial` table when `--threads` is 1, the `threaded` table when it is more, one line per
    measured length with the fastest algorithm (ties within 5% are marked in a comment), and
    comments with the CPU model, compiler, backend, thread count and run settings. The
    `case` lines are still printed on standard output. After writing, `ffttune` loads the
    file with `OTFFT::loadTuningFile` and exits with an error if it is rejected;
    `ctest` runs this for both tables (`ffttune.tuning_file`, `ffttune.tuning_file_threaded`).
    Spec BLD-7. Roadmap R1.8.
*   **Why:** one run of the tool gives a file the library can use, with no edit of the source or
    rebuild. The comments record where the file came from, as a person (or later a check) needs
    when a file moves to another machine.
*   **Rejected:** keeping the `case` lines in `--out` and adding a second option for the new
    format (two formats to keep, and the `case` lines are of use only to a person who reads the
    standard output); one run writing both tables (a run measures one thread count).
*   **Limit:** the file is not checked against the machine when loaded (D22). The tool picks the
    fastest algorithm per length; it does not choose a compromise over several machines as the
    built-in tables do (D14). The old `.txt` files in `docs/benchmark-data/` are `case` lines
    and cannot be loaded. The tool is Linux-oriented for the CPU name (`/proc/cpuinfo`; other
    systems write `unknown`).
*   **Revisit when:** a file from the wrong machine is loaded by mistake (check the comment data
    in `loadTuningFile`), or an environment variable loads the file at start.

D24: do not mark the six-step kernels noinline
----------------------------------------------
*   **What:** the six-step kernels (`transpose_kernel` and `mult_twiddle_factor_kernel` in
    `src/otfft_sixstepsq.h`, the eight-step kernels in `src/otfft_eightstep.h`) stay as they are. A patch
    that marks them `noinline` for GCC and Clang is kept in
    `docs/benchmark-data/2026-11-24-ryzen3900x-linux/compile-context/noinline-kernels.patch`.
    Roadmap R1.6, issue #19, `docs/benchmarks.md` ("Why the one-thread speed of the six-step code varies").
*   **Why:** with the kernels inlined into the loops, the six-step transform takes up to 1.8x longer on
    one thread (2^18: 2,500 us against 1,400 us), but only on one thread. With 2 to 12 threads the change
    makes no difference (0.91x to 1.10x), and the default tables use SixStep only with several threads.
    The patch makes 2^15 about 10% slower with 1 thread and 7% with 2.
*   **Rejected:** applying the patch (no gain on any default path, small loss at 2^15); a compiler
    parameter such as more inlining (made it slower, 2,447 us).
*   **Limit:** GCC 15.2.0 on one CPU. MSVC and Clang were not measured.
*   **Revisit when:** a default path uses SixStep with one thread, or the cost of moving data between
    cores falls (for example with the few-exchanges algorithm) so that the kernels matter at several threads.

D25: DIF4 at 2^16 and 2^17 in the threaded table
------------------------------------------------
*   **What:** `ALGORITHM_THREADED` in `src/otfft_algo.cpp` picks DIF4 at 2^16 and 2^17 (was
    SixStep and DIT8, the upstream values). All other entries are unchanged. Roadmap R1.8, spec CFFT-8.
*   **Why:** `ffttune --backend avx2 --threads T`, two runs each for T = 2, 4, 8, 12 and 24 on the
    Ryzen 9 3900X (GCC 15.2.0): DIF4 was the fastest class at 2^16 and 2^17 in every run with 4 or more
    threads. The earlier 12-thread A/B run (`docs/benchmarks.md`) measured the old picks 1.67x (2^16)
    and 2.51x (2^17) slower than DIF4.
*   **Rejected:** also changing 2^15 (the winner changes with the thread count: SixStep, DIF4, DIT4,
    DIF8) and 2^19, 2^20 and 2^24 (the winner changes between runs or the classes are within 5%).
*   **Limit:** one CPU, one compiler, AVX2. Raw runs: `docs/benchmark-data/2026-11-24-ryzen3900x-linux/threaded-table/` (`tT-rN.txt`, T threads, run N). With 2 threads the winner at 2^16 was DIT4 and at 2^17
    DIT16 or DIT4, so DIF4 may lose a little there. The Intel notebook and the 9950X were not run
    with this change. The tuning file (D22) overrides the table on a machine where it is wrong.
*   **Revisit when:** another CPU or compiler picks a different class at these lengths, or a
    threaded retune of the whole table is done.

D26: keep the `11.4xv` version strings, state the sync in the README
--------------------------------------------------------------------
*   **What:** the version line in the file headers (`Version 11.4xv`) is not changed, except in
    the files ported from 11.6e, which already say `11.6e` (`otfft_avx{dif,dit}{8,16}exp.h`).
    The README "Status" says what comes from 11.6e and what does not. Roadmap R1.11.
*   **Why:** compared with upstream 11.6e (whitespace ignored, version lines removed) every file in
    `src/` and `inc/` that has a counterpart differs, from about 100 changed words
    (`otfft_avxdit16omp.h`, `otfft_sixstepsq.h`, `otfft_eightstep.h`) to several thousand
    (`otfft_mixedradix.h`, `otfft_avxdit8.h`). A header that says `11.6e` would claim an identity
    that does not exist. `11.4xv` names the upstream version the file was taken from.
*   **Rejected:** setting all headers to `11.6e` (false); a fork version scheme in the headers
    (nothing reads it, and the library version is in CMake).
*   **Limit:** a file with ported parts from 11.6e (the six-step and eight-step files, R1.10) still
    says `11.4xv`. 11.5e could not be downloaded (404), so which changes came in 11.5e is not known.
*   **Revisit when:** the fork syncs a whole file from a newer upstream release.

D27: do not take over the C99 and Fortran 2003 interfaces and the upstream benchmark programs
---------------------------------------------------------------------------------------------
*   **Status:** the C part is superseded by D79 (a C interface of our own); the rest stands.
*   **What:** from upstream 11.6e the fork takes over neither the C99 interface (`otfft_c.h`,
    `otfft_c.cpp`, directory `C99/`), nor the Fortran 2003 interface (`otfft.f03`, directory
    `Fortran2003/`), nor the benchmark and check programs (`fftbench1` to `fftbench5`, `fftcheck`,
    `fftcheck2`, `bstcheck`, `dctcheck`). Roadmap R1.13.
*   **Why:** both interfaces wrap upstream's classes (`FFT0`, `RFFT`, `DCT`, `Bluestein`), which are
    internal in the fork (README); a port is new code on top of `OTFFT::Factory`, with its own
    tests and build, and no user, issue or roadmap item asks for it. The benchmark programs are
    covered: `benchmarks/` compares with FFTW, PocketFFT and KissFFT, and builds upstream OTFFT in
    its own executable (`benchmarks/bench.cpp`); the checks are covered by the doctest suites in
    `unit_tests/`.
*   **Rejected:** copying the C99 and Fortran files as they are (they call upstream's classes, which the
    fork does not export, and would drift from the library); porting `fftbench1` to `fftbench5`
    (`otfft_bench` already covers the comparison with other libraries; upstream's README says
    `fftbench5` needs Ooura's `fftsg.c`, which is not vendored).
*   **Limit:** a C or Fortran caller has no interface. A C wrapper is small if needed (the factory
    functions return abstract classes, so it needs opaque handles and `extern "C"` functions).
*   **Revisit when:** a user needs the library from C or Fortran.

D28: AVX versions of the radix-3, 5 and 7 core passes of the mixed radix code
-----------------------------------------------------------------------------
*   **What:** `fwdcore3`, `fwdcore5`, `fwdcore7`, `invcore3`, `invcore5`, `invcore7` and their OpenMP
    versions (`...p`) in `src/otfft_mixedradix.h` call a 256-bit version (`corePassY`,
    `corePassYp`) when `s` is even and the file is compiled with AVX (`OTFFT_MIXED_YMM`). The
    version handles two values of `q` at once, with the same butterflies operation by operation.
    The SSE2 backend and passes with an odd `s` are unchanged. Roadmap R1.5, spec CFFT-14.
*   **Why:** the passes of radix 3, 5 and 7 were two thirds of the time and worked on one complex
    number per register (`docs/benchmarks.md`, "Where the time goes in the mixed radix code"). Per
    pass the gain is 1.9x to 2.2x; for the whole forward transform, one thread, Ryzen 9 3900X, GCC 15.2.0,
    AVX2: 1.15x (N = 480) to 1.37x (N = 3,000), 1.27x at N = 10,080, 1.34x at N = 100,000, five
    alternating rounds each (`docs/benchmarks.md`, "AVX passes in the library").
*   **Rejected:** a separate set of functions with their own dispatch (the check `s` even is in
    the pass, so `fwdfft` is unchanged); wider registers (AVX-512, R2.1); changing the SSE2 backend
    (it has no 256-bit registers).
*   **Limit:** the end passes (`...end3`, `...end5`, `...end7`, the last pass), the radix-2, 4 and
    8 passes and the first pass (`s` = 1) are still scalar; N = 1,000,000 did not change (0.97x
    to 1.01x, memory bound, one thread). One CPU, one compiler. The AVX passes are not checked
    against the scalar passes of the same build, but against the Bluestein transform (the test
    breaks when either butterfly is changed: a sign flipped in the forward radix 3, 5 or 7
    butterfly fails the test, checked by hand).
*   **Revisit when:** the end passes and the first pass are vectorised, or AVX-512 is added.
*   **Extended** by D64: the end passes of radix 3, 5 and 7 now have AVX versions as well.
*   **Extended** by D68: the twiddle factor is the first operand of the multiply in these passes.

D29: AVX version of the first pass (s = 1) of radix 8 and 4 of the mixed radix code
-----------------------------------------------------------------------------------
*   **What:** the `s == 1` branch of `fwdcore8`, `invcore8`, `fwdcore4`, `invcore4` and their OpenMP
    versions in `src/otfft_mixedradix.h` works on two values of `p` at once (`core8s1Y`, `core4s1Y`,
    `OTFFT_MIXED_YMM`). The inputs of `p` and `p+1` are adjacent, the two halves of a result go to
    two places 8 (or 4) points apart. With an odd number of `p` the last one uses the scalar code.
    The twiddle factors w1 to w3 are loaded from the table, w4 to w7 are products (as in the
    `s >= 2` branch). Roadmap R1.5, spec CFFT-14, follows D28.
*   **Why:** the first pass was 28% of the passes at N = 10,080 and cost 1.35 ns per point against
    0.3 to 0.5 for the same radix with `s` = 8 (`docs/benchmarks.md`). One thread, Ryzen 9 3900X,
    GCC 15.2.0, AVX2, one forward transform, 5 alternating rounds against the library of D28:
    1.23x (N = 480), 1.20x (1,000), 1.17x (3,000), 1.16x (10,080), 1.11x (100,000), 0.99x
    (1,000,000).
*   **Rejected:** all seven twiddle factors from the table: faster for small N (1.31x, 1.26x, 1.23x,
    1.19x, 1.10x at the same lengths) but 0.93x at N = 1,000,000, where the pass is memory bound
    and the table is read in seven strided streams; products of w1 only (the same arithmetic as the
    scalar code, bit-identical): 1.40x for the pass alone against 1.7x to 2.0x for the table
    variant (prototype, `docs/benchmark-data/2026-11-25-ryzen3900x-linux/mixed-radix-first-pass/`);
    radix 2 and radix 3, 5, 7 with `s` = 1 (the radix-2 first pass costs 0.39 ns per point, and with
    an odd `s` all passes of the radix 3, 5, 7 stay scalar: a different change, over `p`).
*   **Limit:** results are not bit-identical to the scalar first pass (w1 to w3 from the table, not
    products; in the prototype with all seven twiddle factors from the table the differences to the old result
    were up to 3e-14 absolute, not measured for the kept variant; the table values are the more
    accurate ones). Lengths with an odd part only (no factor 2) and the first pass of radix 2
    are unchanged. One CPU, one compiler, AVX2. The test breaks when the butterfly of any of the
    four functions is changed (a changed add/sub in the first output of each, checked by hand).
*   **Revisit when:** the end passes or the odd-`s` passes are vectorised, or AVX-512 is added.
*   **Superseded in part** by D65: below N = 2^14 radix 8 now loads all seven twiddle factors from the table,
    and the results of p and p+1 are written as whole 256-bit lines.

D30: OpenMP thresholds of the mixed radix code, the real FFT and the DCT
------------------------------------------------------------------------
*   **What:** `OMP_THRESHOLD` of the mixed radix code (`src/otfft_mixedradix.h`) is 2^19 (was 2^15),
    `OMP_THRESHOLD` of `RFFT` and `DCT0` (`src/otfft_base.h`) is 2^20 (was 2^15). The weight tables keep
    their thresholds (`OMP_THRESHOLD_W`), Bluestein is unchanged. Below the threshold the transform runs
    on one thread whatever the thread count. Roadmap R1.6, issue #19, spec CFFT-15, RFFT-7, DCT-6.
*   **Why:** with 12 threads on the Ryzen 9 3900X the mixed radix transform was 0.52x to 0.76x of the
    one-thread speed from 2^15 to about 400,000, and the real FFT and the DCT 0.45x to 0.8x from 2^15
    to 2^18 (`docs/benchmarks.md`, "OpenMP break-even of the mixed radix code, the real FFT and the DCT").
    With the new values the 12-thread time at these lengths is the time of the serial code (0.98x to 1.45x of the
    best one-thread time of the first sweep; the code is serial, so the differences are the placement
    of the buffers), and above them the gains are as before (mixed radix 1.5x to
    1.8x from N = 786,432, real FFT 1.2x to 2.4x, DCT 1.4x to 1.8x from 2^20).
*   **Rejected:** a threshold per thread count or CPU (D17: the break-even of one class changed by
    2^4 between two CPUs, and the plan does not know the CPU); 2^19 for the real FFT and the DCT (the real
    FFT is neutral there; the DCT with the old threshold at 2^19 was 1.13x with 12 threads and 0.86x with 2);
    raising the thresholds of Bluestein and the power-of-two classes (no loss measured).
*   **Limit:** one CPU, one compiler. The Intel notebook and the 9950X were not measured; the values may
    cost a gain there where the break-even is lower. At N = 2^19 the DCT with 12 threads is 7% slower than
    with the old threshold; with 2 threads the real FFT of N = 2^19 is 0.75x of one thread because of
    the SixStep class at 2^18 (not changed here). The tests that exercised the OpenMP versions of the mixed
    radix passes at N >= 2^15 now use lengths from 2^19 (the older lengths stay as serial tests).
*   **Revisit when:** another CPU gives a different break-even, or the threaded table is retuned per thread
    count (R1.8).

D31: place the work buffer of the complex FFT 1728 bytes from the input, modulo 4096
-------------------------------------------------------------------------------------
*   **What:** `FFT::workFor(x)` (`src/otfft_algo.cpp`) returns the work buffer moved, inside its
    allocation, so that `(work - x) mod 4096 == 1728` (a multiple of 32 bytes, so the alignment is
    kept). All eight transform functions of `FFT` use it. `FFT::setup` allocates 4096 bytes more
    for the buffer (at most 4064 are used for the shift). The real FFT, the DCT and Bluestein call
    `FFT` and get it too. Roadmap R1.5, spec CFFT-16.
*   **Why:** the speed of the complex transforms depends on the distance between the input and
    the work buffer modulo 4096 bytes (`docs/benchmarks.md`, "Where the work buffer sits"). Over the 64
    offsets that are multiples of 64 bytes, 104 of 151 lengths (power-of-two and mixed radix, 71 chosen
    by hand and 80 random ones) varied by more than 10% between the best and the worst, up to 3.4x
    (offset 0 is among the worst). 1728 was within 1.06x of the best offset for each of the 71
    lengths used to choose it and within 1.07x for each of the 80 other lengths, on a Ryzen 9 3900X.
    With it the worst of four placements got faster by a median of 1.12x and up to 2.6x, and the
    best by a median of 1.1x (mixed radix up to 1.5x), because the fixed offset also beats the best
    of four random placements.
*   **Rejected:** moving the input (not ours: the caller owns it); one offset per length (the plan
    does not know `x`, and the table would be per CPU); allocating the buffer at a fixed page offset
    (the input moves relative to it); changing the loop order of the passes (a code change for each
    class and not needed).
*   **Limit:** measured on one CPU (Ryzen 9 3900X, GCC 15.2.0, AVX2, one thread). The bad offsets
    are those of 4 KB aliasing and cache sets on this CPU; **1728 is not known to be good on
    another CPU** (the Intel notebook was not measured; `docs/benchmark-data/2026-11-25-ryzen3900x-linux/work-buffer-placement/experiment-env-offset.patch`
    and `scanoff.sh` repeat the scan). The twiddle table and the buffers of the real FFT and the DCT are not
    placed: the power-of-two FFT of N = 16,384 still varies by 1.43x between placements and the real FFT
    of N = 16,384 lost its lucky best case (31.5 us, now 40.6 us; the worst case 43.8 to 42.2 us). The cause of the
    sensitivity (4 KB aliasing, L1 cache sets) was not isolated.
*   **Revisit when:** another CPU gives a different best offset (then it would be chosen at run time or
    per backend), or the passes are changed to use streams that do not alias.

D32: an opt-in AVX-512 backend, built from the AVX2 code, never chosen automatically
-------------------------------------------------------------------------------------
*   **What:** `-DOTFFT_WITH_AVX512=ON` (default OFF) adds a fourth backend library `otfft_avx512`, built
    from the same sources as the others with `-mavx2 -mfma -mavx512f -mavx512dq -mavx512vl`
    (`/arch:AVX512` for MSVC) and `OTFFT_NAMESPACE=OTFFT_AVX512` (`src/otfft_avx512.h`).
    `OptimizationType::OPTIMIZED_FFT_AVX512` exists only then. `sysinfo` detects it from CPUID leaf 7
    (AVX512F bit 16, DQ bit 17, VL bit 31), AVX2 with FMA, and XCR0 bits 1, 2, 5, 6 and 7 (the operating system saves
    the SSE, AVX, opmask and ZMM state). A request that the CPU cannot serve throws `std::domain_error`
    like the other backends; `OPTIMIZED_FFT_AUTO` does not consider it. The tuning file accepts the
    backend name `avx512` (its own tables). Roadmap R2.1, spec FAC-14, FAC-15, BLD-10.
*   **Why:** it is the part of R2.1 that can be built and tested on a machine without AVX-512 (the
    Ryzen 9 3900X, where this was written): the build, the detection, the selection and the failure
    path. The 512-bit kernels need AVX-512 hardware to be written and checked, and upstream 11.6e has
    none to port (only helper functions in `otfft_misc.h`).
*   **Rejected:** letting `AUTO` choose it now (the code is the AVX2 code, so there is nothing to gain and
    on some Intel CPUs heavy 512-bit use lowers the clock; to be decided with measurements); writing the
    512-bit kernels without being able to run them; ON by default (a fourth backend library and
    more build time for no benefit yet); support for the Intel compiler (not available to us).
*   **Limit:** **nothing in this backend has run on AVX-512 hardware.** The compiler is free to emit
    EVEX encodings of the 256-bit code; whether that changes the speed, or the results in the last bit,
    is not known. Only GCC 15.2 was used for building; the Clang and MSVC branches are untested. The
    detection reads CPUID and XGETBV directly; it was written from the Intel documentation and has not
    been checked on a CPU where the bits are set (the test uses `__builtin_cpu_supports` as a second opinion on
    GCC and Clang, and fails if the two disagree on such a CPU).
*   **Update 2026-11-26:** the run on a Ryzen 9 9950X exists (GCC 15.2): the whole suite passes, the CPUID
    detection and `__builtin_cpu_supports` agree, and the speed is that of AVX2 within about 15%
    (`docs/benchmarks.md`). FAC-15 is `[done]`. The pinned `otfft_bench` run of the same day (`OTFFT-avx512`) shows
    it a median 3% faster than AVX2 on one thread (up to 20% from 2^18) and equal with 16 threads; that is
    not yet a reason to let `AUTO` choose it. The limits above that concern Clang, MSVC and Intel CPUs stand.
*   **Update 2026-12-19:** a run on an Intel CPU with AVX-512 exists (Core i7-1165G7, Tiger Lake-U, Windows 11, MSVC 2022):
    the MSVC branch builds, the whole suite passes (147 of 147 test cases, `otfft_avx512_test` with the AVX-512 plans
    run). Pinned `otfft_bench`, 7 rounds: on one thread a median 7% faster than AVX2, 25% to 30% faster at 2^20 and 2^22
    in every round, no case reliably slower, so no sign of a clock penalty (none expected without 512-bit vectors)
    (`docs/benchmarks.md`, section "AVX-512 backend on an Intel CPU (Core i7-1165G7)"). `AUTO` is still not changed; that
    is a decision of its own. The limit on Clang stands.
*   **Revisit when:** a run on AVX-512 hardware exists (then FAC-15 can become `[done]` and `AUTO` can be
    decided), or the 512-bit kernels are written.
*   **Superseded in part** by D93: `OPTIMIZED_FFT_AUTO` now chooses this backend on a CPU that can run it, and the
    MSVC build does use 512-bit vectors (see the correction there).
*   **Corrected by D95:** "no 512-bit kernels" is wrong for every compiler. The radix-8 and radix-16 kernels use the 512-bit
    helpers of `otfft_misc.h`, which are real `__m512d` code as soon as AVX512F and AVX512DQ are enabled.


D33: switch off the instruction sets a backend must not use
-----------------------------------------------------------
*   **What:** on GCC and Clang the SSE2 backend is built with `-mno-avx -msse2`, the AVX backend with
    `-mno-avx2 -mno-fma -mavx`, and the AVX2 backend with `-mno-avx512f -mavx2 -mfma`. Spec BLD-10 is unchanged.
*   **Why:** `-msse2` and `-mavx` only add features. The GCC 15.2 of the Ubuntu 26.04 GitHub runner defines
    `__AVX2__`, `__AVX__` and `__FMA__` with no `-m` flag at all, so CI built the SSE2 and AVX backends with AVX2
    and FMA (found with a diagnostic run that dumped the predefined macros). The backend test of D21 failed on
    Linux CI since 2026-11-24 and passed on every machine whose compiler targets plain x86-64. A backend built
    that way would also fault with an illegal instruction on a CPU without AVX2, which is what the SSE2 backend
    exists for.
*   **Rejected:** setting `-march=x86-64` for everything (the AVX2 and AVX-512 backends need their own flags
    anyway, and the order of `-march` and `-m` flags is easy to get wrong).
*   **Limit:** the Clang and Intel compiler branches use the same or no flags; only GCC was checked. MSVC selects the
    instruction set with `/arch` and is not affected.

D34: build on Windows with clang-cl as well, because MSVC needs 80 minutes
--------------------------------------------------------------------------
*   **What:** the CMake branch for GCC and Clang excludes clang-cl (`AND NOT MSVC`), which takes the MSVC branch
    and adds `-mfma` (AVX2, AVX-512) and `-msse3` (SSE2). The CI has a job "windows-latest, clang-cl"
    (`-T ClangCL`, Clang 22.1.3, `libomp` given by hand). The MSVC job stays. Spec BLD-11.
*   **Why:** the MSVC job of 2026-11-26 took 79 minutes to build (tests: 1 minute); the heaviest files are
    `otfft_algo_mixed.cpp` and `otfft_algo_sixstep.cpp` at 20 to 25 minutes each, once per backend. The clang-cl job
    builds in about 5 minutes and passes all 5 tests (79 cases, the backend flag test included).
*   **Rejected:** replacing the MSVC job right away (MSVC is what Windows users build with, and nothing here shows
    that the code behaves the same under both); `clang++` with Ninja (not needed, clang-cl runs inside the
    existing generator); dropping OpenMP for clang-cl (the thresholds are part of the tests).
*   **Limit:** one run of one clang-cl version; the speed of the code it builds was not measured (the tests
    prove results, not speed); `/favor:INTEL64` is ignored with a warning; the same SSE3 problem exists for
    Clang on Linux with `-msse2` and was not touched; the path of `libomp` belongs to the Visual Studio 18 image
    and will move when the image does.
*   **Revisit when:** the MSVC job should become optional (run on request or on `master` only; done in D36), or the
    speed of the clang-cl build is compared with GCC and MSVC.

D35: a two-phase threaded FFT (TwoPhase) for 2^16 to 2^22, chosen by default with AVX2 and AVX-512
--------------------------------------------------------------------------------------------------
*   **What:** a new algorithm class `TwoPhase` (number 8; `src/otfft_twophase.h`, `src/otfft_algo_twophase.cpp`)
    for the lengths 2^16 to 2^22: N = R x M, the R child FFTs of size M run as strips in cache-resident tiles on
    their own thread (kernels of the DIF8 class), then one combining pass with the twiddle factors and the R-point FFTs
    of strips of columns; one parallel region, one barrier. It is named `TwoPhase` in tuning files and in `ffttune`
    (which has 8 candidates now). The built-in table gives it to the AVX2 and AVX-512 backends with more than one thread
    from 2^18, and from 2^16 with 8 or more threads (spec CFFT-17 to CFFT-19). Roadmap R1.6.
*   **Why:** the plans FFTW prints for 16 threads have this shape, and OTFFT's six-step code needs about 6.6 sweeps
    over memory at N = 4,194,304 against 2.7 for FFTW (estimated from the bandwidth). With it OTFFT needs 0.60 to 0.83 of
    its time from 2^20 for 2 to 16 threads (Ryzen 9 9950X, AVX2). In the prototype the time at 16 threads is 1.0x to 2.1x
    that of FFTW instead of 2.4x to 3.4x (OTFFT without the input copy); the library was not compared with FFTW again
    (`docs/benchmarks.md`, "Two-phase FFT for several threads").
*   **Rejected:** FFTW's approach in detail (its source and codelets are GPL; only the structure that its plans show was
    used, and the code is written from the existing OTFFT kernels); a new set of kernels (the Stockham kernels with
    `n` and `s` already do the strided work); padding the rows of the work array (3% to 15%, but the work buffer has N
    values and the placement of it is fixed by D31); one default for all backends (only AVX2 was measured); lengths
    outside 2^16 to 2^22 (the kernels and the tile sizes were measured only there; 2^23 and 2^24 stay with SixStep).
*   **Limit:** the default rule rests on **one CPU** (a Ryzen 9 9950X) and the AVX2 backend; the AVX-512 backend gets the
    same rule unmeasured, the SSE2 and AVX backends were not measured with TwoPhase at all (the benchmark run was
    interrupted) and keep the old table. Other CPUs may want other thresholds: `ffttune --threads T --out` finds them.
    Only the forward complex transform was timed in the library. At 2^16 and 2^17 with fewer than 8 threads, and at 2^19
    with 6 threads, it is slower or equal. It is about 1.2x to 2.2x slower than the existing code on one thread (prototype),
    so it is never used with one thread (from 2^20 to 2^22 replaced by D43). FFTW is still faster with 16 threads at
    most lengths.
*   **Revisit when:** a measurement on another CPU (3900X, Intel) or with the SSE2, AVX and AVX-512 backends disagrees
    with the rule; or the work buffer can be padded (D31); or the tile movement (the strided 64-byte pieces cost about twice the
    bandwidth bound) is reworked.

D36: the MSVC job runs after a merge and on request, not on pull requests
-------------------------------------------------------------------------
*   **What:** in `.github/workflows/cmake.yml` the MSVC build is its own job (`msvc`, "windows-latest, MSVC") with
    `if: github.event_name != 'pull_request'`: it runs on every push to `master` and when started by hand
    (`workflow_dispatch`: "Run workflow", or `gh workflow run CMake --ref <branch>`). The Linux jobs and the clang-cl job
    (D34) still run on every pull request.
*   **Why:** the MSVC build took 79 and 42 minutes in two runs of 2026-11-26 (about 5 minutes with clang-cl), so every
    pull request waited up to an hour and a quarter for the slowest job. Nothing requires the check (the repository
    has no branch protection or ruleset).
*   **Rejected:** dropping the MSVC build (MSVC is what Windows users build with and code that only MSVC rejects must
    still be found); running it on pull requests that touch some paths (a path list that misses a case gives false
    confidence; the build breaks on headers that most pull requests touch); a `labeled` trigger (every label change
    would start all jobs again); a matrix entry with skipped steps (it would report success without testing anything).
*   **Limit:** a change that only MSVC rejects is found after the merge, not before. The step is cheap to repeat: start
    the job by hand on the branch before merging when the change touches Windows-specific code, intrinsics or the
    CMake flags of the MSVC branch. The job is not required, so a merge does not wait for it, and a failure on
    `master` has to be fixed by a follow-up pull request.
*   **Revisit when:** MSVC builds get much faster, an MSVC-only break reaches `master` more than once (then run it on pull
    requests again), or a required-checks rule is added to the repository (it would need the job name to be listed).

D37: the benchmark treats the input of every library the same way and does not limit FFTW's planning
---------------------------------------------------------------------------------------------------
*   **What:** `otfft_bench` has two input modes and measures both by default (`--input`, CSV column `input`). `fresh`:
    before each run the calling thread copies the input into the buffer that the library reads, for every library; the
    time includes the copy, `copy_ns` is its own time, and `report.py --no-copy` takes it off every library.
    `resident`: the input is not written between runs; a transform in place (OTFFT complex and DCT) is refilled once
    every 64 runs. FFTW plans without a time limit (`--fftw-time-limit` sets one) and each plan starts from an empty
    wisdom. The harness stops with an error if values overflow between two refills or if a library that is not marked as
    in place changes its input.
*   **Why:** three flaws of the harness before, found on 2026-11-30 on a Ryzen 9 3900X. (1) Only OTFFT's input was
    rewritten before each run. With 12 threads a write of the input by one thread slows an FFT by more than the time
    of the copy, and FFTW suffers from it too: with a fresh input (copy taken off) FFTW needed 3.0x its resident time at
    N = 65,536 and 262,144, OTFFT 1.4x and 1.9x. (2) With the 10 s limit FFTW chose slower plans for some large cases
    (real 2^20: 7.5 ms against 5.0 ms; complex 2^22: 81 ms against 56 ms; DCT 2^22: 259 ms against 74 ms), which made
    OTFFT look better than it is. (3) Wisdom was never cleared, so `FFTW-estimate`, planned after `FFTW-measure`, got
    the measured plan (checked for N = 1,024, 65,536, 262,144 and 100,000): that column did not show estimate mode.
    Data: `docs/benchmarks.md`, "Input handling, FFTW planning limit and wisdom (D37)".
*   **Rejected:** one mode only (`fresh` is what a caller sees whose data is new for each transform, `resident` shows
    the transform itself; with threads they rank the libraries differently); a copy by all threads in `fresh` (a
    parallel copy before OTFFT's complex FFT helped only in part, and who writes the data depends on the caller);
    `resident` for transforms in place through `fwdu`, which is unitary and could repeat for ever (it times another
    function than the `fresh` mode does, and there is no unitary DCT); a forward and inverse pair (that is the
    `roundtrip` kind); keeping a higher time limit (any limit can bind on another machine or length; the option is
    there for a quick run).
*   **Limit:** the results are not comparable with CSV files from before, in either mode: `fresh` is closest to the
    old method for OTFFT, but now the other libraries copy too. In `resident` mode a transform in place pays up to 1/64
    of a copy per run, and its data is not the same from run to run. With no time limit the run takes longer
    (planning one case took up to 57 s at 2^22 on this machine), more with threads or at 2^24; the full run with the
    default sizes took 7.4 minutes with 1 thread and 7.3 with 12.
*   **Revisit when:** a caller's real data flow is known and differs from both modes (for example data written by
    several threads), or planning without a limit makes runs impractical.

D38: the complex FFT inside the real FFT gets TwoPhase from 2^18 only
---------------------------------------------------------------------
*   **What:** `FFT0::setup` takes a flag `realInner`, set by `RFFT::setup` for its complex FFT of length N/2. With it
    the default rule of D35 gives TwoPhase from 2^18 only: at 2^16 and 2^17 that FFT gets the threaded table (DIF4,
    D25) also with 8 or more threads. The complex FFT and a loaded tuning file are unchanged; the DCT follows the rule
    through its real FFT. Spec RFFT-8.
*   **Why:** with 8 and 12 threads on a Ryzen 9 3900X (AVX2 backend) the real FFT of 131,072 and 262,144 was slower
    than with 2 to 6 threads (12 threads: 505 against 267 us and 868 against 573 us, resident input): exactly where
    D35's rule switches the inner FFT to TwoPhase. Its input is written by one thread just before (the copy in
    `RFFT::fwd0`), the case in which TwoPhase loses to DIF4 on this CPU (complex 2^16 fresh: 0.61x with DIF4). In the
    library, 3 alternating rounds, the new time over the old: real 131,072 0.55 to 0.61, real 262,144 0.71 to 0.79,
    DCT 131,072 0.58 to 0.65, DCT 262,144 0.81 to 0.93 (8 and 12 threads, both input modes). Against FFTW (12 threads)
    the real FFT of 262,144 is now 1.9x with a resident input (was about 2.7x to 3.1x) and 0.91x with a fresh one.
    Data: `docs/benchmarks.md`, "Real FFT: TwoPhase for the inner FFT from 2^18 only (D38)". The idea came from the plan
    FFTW 3.3.10 prints for this case (`rdft/ct-hc2c.c`: independent sub-FFTs per thread); no FFTW code was used.
*   **Rejected:** DIF4 at 2^16 and 2^17 for the complex FFT too (on this CPU it costs 12% at 2^17 with a resident
    input, and D35 measured TwoPhase as faster there on a 9950X); threading the split and mirror of `RFFT` from 2^17
    (perf loop iteration 1: 8 to 16% faster with 12 threads, up to 1.68x slower with 2 threads; a threshold per thread
    count was rejected in D30).
*   **Limit:** one CPU (the 3900X); the 9950X, on which D35 was measured, and the Intel notebook were not measured with
    the real FFT. With 1 to 6 threads nothing changes (DIF4 was already chosen there). Lengths whose code did not change
    moved by up to 17% between runs in one process (complex 2^20, bimodal) and were equal when run on their own.
*   **Revisit when:** the 9950X or another CPU with 8 or more threads shows TwoPhase faster for the real FFT of 2^17 or
    2^18; or `RFFT::fwd0` stops copying its input on one thread (then the inner FFT no longer gets data written by one
    thread).
D39: TwoPhase at 2^16 uses child FFTs of 256 values in strips of 4
------------------------------------------------------------------
*   **What:** the shape of TwoPhase (D35) at N = 2^16 is (log2 M, C) = (8, 4), was (9, 16) (`Shape<16>` in
    `src/otfft_twophase.h`). Phase 1 now has 64 strips instead of 8, phase 2 64 instead of 32. Other lengths are
    unchanged. Spec CFFT-17.
*   **Why:** with (9, 16) phase 1 had 8 work items, so with 12 threads 4 threads had nothing to do, and with 16 threads
    8. Sweep of 6 shapes on a Ryzen 9 3900X (AVX2 backend, complex forward, 3 rounds): (8, 4) needed 0.54 to 0.65 of
    the time with a resident input and 0.80 to 0.84 with a fresh one, with 8, 12 and 16 threads. In the library
    (`master` against this change, 3 alternating rounds): complex 65,536 0.75 / 0.56 (fresh / resident) with 12
    threads and 0.82 / 0.59 with 8; against FFTW (12 threads, resident 107 us) that is 1.26x instead of 2.2x. The
    real FFT and the DCT of 131,072 use this length inside (without D38): 0.70 to 0.94. FFTW 3.3.10 splits 2^16 into
    64 sub-FFTs of 1,024 values for 12 threads (`dft-thr-ct-dit-x12/64`); no FFTW code was used. Data:
    `docs/benchmarks.md`, "TwoPhase shape at 2^16 (D39)".
*   **Rejected:** (10, 4) at 2^17 (0.90 to 0.97 with 8 and 12 threads, but 1.03 to 1.12 with 16, the thread count D35
    was tuned for); (7, 4), (7, 8) at 2^16 (0.77 to 0.89, less than (8, 4)); C = 2 (the DIF8 kernel stops with an
    error for s = 2).
*   **Limit:** one CPU (the 3900X, 12 cores; 16 threads use SMT). The 9950X, on which D35 chose (9, 16) from a sweep of
    ten shapes with 16 threads, was not measured again; with 16 threads (9, 16) leaves half of the threads idle in
    phase 1 there too. TwoPhase gets 2^16 only from 8 threads (D35), so fewer threads are not affected. Lengths whose
    code did not change moved by -9% to +7% between runs.
*   **Revisit when:** a measurement on the 9950X or an Intel CPU with 8 or more threads shows (9, 16) faster at 2^16.
D40: TwoPhaseMixed, a two-phase threaded FFT for lengths that are not a power of two
------------------------------------------------------------------------------------
*   **What:** a new algorithm class `TwoPhaseMixed` (`src/otfft_algo_twophasemixed.cpp`). N = R x M with M the largest
    divisor of N up to sqrt(N): the R child FFTs of size M on strided input, then the M FFTs of size R after the twiddle
    factors W_N^(r*k), both done by OTFFT's own plans of the factors (`FFT0`, mixed radix or power of two, serial at
    these sizes), in strips of 4 values (one cache line per load and store), one parallel region, one barrier. The
    plans of the factors are shared by the threads; each thread has its own tile and work area. `FFT0::setup` gives it
    to lengths that are not a power of two with the AVX2 and AVX-512 backends, from 250,000 with 4 or more threads and
    from 500,000 with 2 or more, if the length has a factor pair (M at least 32, R at most 16 M). The real FFT and the
    DCT get it through their complex FFT of N/2. Spec CFFT-20 to CFFT-22.
*   **Why:** the mixed radix class runs on one thread below 2^19 (D30) and gains only 1.9x with 12 threads above it,
    so the real FFT of 1,000,000 (inner FFT 500,000) ran on one thread (6.5 ms with 1 thread, 6.3 ms with 12) and was
    2.2x / 3.0x (fresh / resident) slower than FFTW. FFTW 3.3.10 splits these lengths into independent sub-FFTs per
    thread (`rdft2-ct-dit/32`, 16 DFTs of 31,250, `dft-thr-vrank>=1-x8`); no FFTW code was used, and the structure is
    that of TwoPhase (D35). Ryzen 9 3900X, library, new over old, 3 alternating rounds (fresh / resident): complex
    1,000,000 0.32 / 0.17 with 12 threads, 0.48 / 0.34 with 4, 0.73 / 0.62 with 2; real 1,000,000 0.69 / 0.66 with 12;
    DCT 1,000,000 0.79 / 0.78 with 12. Against FFTW with 12 threads: complex 1,000,000 0.67x / 0.48x (was 1.9x /
    2.6x), real 1.32x / 1.93x (was 2.2x / 3.0x), DCT 1.11x / 1.15x (was 1.5x). Data: `docs/benchmarks.md`,
    "TwoPhaseMixed for lengths that are not a power of two (D40)".
*   **Rejected:** lowering the mixed radix threshold (its threaded passes scale badly: 1.9x with 12 threads); one rule
    for all thread counts (with 2 threads the prototype lost up to 1.9x from 200,000 to 400,000, with 4 threads up to
    1.1x at 100,000 to 200,000); `M` near sqrt(N) but `R` < `M` (500,000 as 500 x 1,000 was 8% slower than 1,000 x
    500 in the prototype); the SSE2 and AVX backends (not measured; D35 did the same).
*   **Limit:** one CPU (the 3900X) and the AVX2 backend. Only the smooth lengths of the benchmark (1,000,000) and the
    prototype lengths 200,000 to 1,000,000 were timed. The twiddle multiply and the gathers are scalar code; the
    prototype was 2x slower than the library at 3,000 and break-even at 10,080. With 2 threads the real FFT and the DCT
    of 1,000,000 are unchanged (1.00 / 1.02). A length with a large prime factor keeps the mixed radix class (or
    Bluestein, CFFT-7).
*   **Revisit when:** another CPU or backend is measured; the rule's limits move with the thread count, so a CPU with
    other core groups may want others; or the twiddle pass is vectorized (then shorter lengths may gain).
D41: Bluestein makes the spectrum of its chirp kernel once, in setup
--------------------------------------------------------------------
*   **What:** `Bluestein::setup` stores the chirp c[p] = W_2N^(p^2) (N values) and the FFT of the kernel conj(c[|p|]),
    padded to L and scaled by 1/L (L values). Each call multiplies by the chirp, does one forward FFT of length L,
    multiplies by the stored spectrum (the inverse transform reads it mirrored and conjugated, which is the spectrum of
    its kernel c[|p|]), does one unscaled inverse FFT, and multiplies by the chirp and the scale. The eight functions
    share one implementation. Before, every call built the kernel again, transformed it (three FFTs of length L instead
    of two), normalized with `invn` (one more pass) and computed `p*p % 2N` in 64 bits for every value. Memory is the
    same (the kernel's spectrum replaces the second work array; the chirp table of N values replaces the table of 2N+1).
    Spec BLU-7.
*   **Why:** the complex FFT of the prime lengths 10,007 and 100,003 was 1.8x to 2.5x slower than FFTW (D37). Ryzen 9
    3900X, AVX2, new over old, 3 alternating rounds, fresh / resident: 1 thread 1,009 0.60 / 0.59, 10,007 0.64 / 0.63,
    100,003 0.58 / 0.61; 12 threads 0.58 to 0.63. Against FFTW: 1 thread 0.57x (1,009), 0.62x (10,007), 1.31x / 1.42x
    (100,003); 12 threads 0.19x, 1.00x, 1.05x / 0.98x. This is the usual form of Bluestein's algorithm; it is not taken
    from FFTW (which uses Rader's algorithm for primes). Data: `docs/benchmarks.md`, "Bluestein: the kernel's spectrum
    made in setup (D41)".
*   **Rejected:** a second stored spectrum for the inverse (the mirrored read gives it without L more values); keeping
    the `invn` of the convolution (the 1/L goes into the stored spectrum for free).
*   **Limit:** one CPU. The padded length is still the next power of two at or above 2N-1 (up to 2x the needed length; a
    smooth length, for example 200,704 instead of 262,144 for 100,003, was not tried). `setup` does one more FFT of
    length L.
*   **Revisit when:** a smooth padded length is tried (Rader for primes is the other option).

D42: Bluestein pads to a smooth length, not always to a power of two
--------------------------------------------------------------------
*   **What:** the length L of Bluestein's convolution (`Bluestein::paddedLength`) is the smallest 2^a 3^b 5^c with
    b <= 3 and c <= 2 at or above 2N-1, which is done by the mixed radix code. With 4 or more OpenMP threads when the
    plan is made it is the next power of two if that is 2^19 or more, or if it is 2^18 and the smooth length is more
    than 3/4 of it. Spec BLU-8.
*   **Why:** the next power of two is up to 2x the needed length (262,144 for N = 100,003, which needs 200,005). On a
    Ryzen 9 3900X the mixed radix code takes 3.0 to 3.8 ns per value for these forms (2^a times 1, 3, 5, 9, 15, 25,
    27, 45, 49; 2^2 3^4 5^4 4.5) from 2^15 to 2^18, the power-of-two code 2.6 to 2.9 ns at 2^15 and 2^16 and 4.0 to 6.0
    ns from 2^17 with one thread (FFT of 262,144: 1,519 us, of 204,800: 790 us). With 4 and 12 threads the power-of-two
    code is threaded and the mixed radix code is not below 2^19 (D30): 262,144 took 811 / 645 us, 204,800 829 / 773
    us, 163,840 569 / 557 us, and from 2^19 the power of two wins (524,288 1,792 / 1,503 us against 409,600 2,146 /
    2,144 us). In the library against D41 (3 alternating rounds, fresh / resident): 10,007 0.63 to 0.67 with 1, 4 and
    12 threads; 100,003 0.57 / 0.56 with 1 thread; 1,009 and 100,003 with 4 or 12 threads keep their length (0.97 to
    1.05, and 0.995 to 0.998 when run on their own). Against FFTW: 1 thread 0.39x (10,007), 0.72x (100,003; was 1.31x
    / 1.42x); 12 threads 0.62x (10,007), about 1.0x (100,003). Data: `docs/benchmarks.md`, "Bluestein: a smooth padded
    length (D42)".
*   **Rejected:** a factor 7 (2^12 7^2 = 200,704 was as fast as 204,800, but 7 is a slower radix in general and was
    not needed for these lengths); 3^4 and 5^3 or more (202,500 was 4.5 ns per value); timing both lengths in `setup`
    (OTFFT plans do not measure).
*   **Limit:** one CPU; the rule for 4 or more threads rests on lengths 2^15 to 2^19 measured with 1, 2, 4 and 12
    threads. With D40 (TwoPhaseMixed) a smooth length from 250,000 with 4 or more threads is threaded, so the rule may
    want to keep the smooth length there too. The plan's length depends on the thread count when it is made.
*   **Revisit when:** D40 is merged (measure Bluestein from N = 125,000 with 4 or more threads), or another CPU is
    measured.
D43: TwoPhase with one thread from 2^20 to 2^22 (AVX2, AVX-512)
--------------------------------------------------------------
*   **What:** the built-in table gives TwoPhase (D35) to the AVX2 and AVX-512 backends with one OpenMP thread for the
    lengths 2^20 to 2^22 (`SERIAL_TWOPHASE_MIN_LOG` in `src/otfft_algo.cpp`). Before it was DIF8 at 2^20 and 2^21
    and DIF16 at 2^22. The real FFT and the DCT get it for their inner complex FFT, at 2^21 to 2^23. Spec CFFT-19.
    This replaces the part of D35 that never used TwoPhase with one thread.
*   **Why:** on a Ryzen 9 3900X (AVX2 backend, GCC) the one-thread complex FFT was 1.10 to 1.49x slower than FFTW
    from 2^20 (perf loop, gap 7). With TwoPhase it needs 0.65 to 0.79 of the time from 2^20 to 2^22, and 0.85 to 0.97 of
    FFTW's; the real FFT and DCT at 2^21 to 2^23 need 0.78 to 0.90 of the time. The radix-8 and radix-16 Stockham
    code makes one pass over the whole array (16 MiB at 2^20, more than the 3900X's L3 slice) per step; TwoPhase
    makes two, with child FFTs that fit in the cache. FFTW 3.3.10's one-thread plans (`FFTW_MEASURE`) split the same
    way: at 2^20 a tiled transposition, 128 sub-transforms of 8,192 values and one buffered radix-128 step
    (`dft-ct-dit/128`, `dftw-genericbuf/64-128-8192`, `dft-indirect-before`); at 2^22 radix 512 over 8,192
    (`dft/ct.c`, `dft/dftw-genericbuf.c`, `dft/indirect.c`; the idea only, no code).
    Data: `docs/benchmarks.md`, "TwoPhase with one thread (D43)".
*   **Rejected:** TwoPhase with one thread from 2^17 to 2^19 (1.15 to 1.9x slower than DIF8 there: the whole array
    fits in the L3 and the extra twiddle pass costs more than it saves); SixStep with one thread (0.80 to 0.91 of DIF8
    only at 2^21 and 2^22, 1.14 to 1.68x slower below); a new tile shape for one thread (not needed for the gain, and
    each shape is another case to test); 2^23 and 2^24 (TwoPhase exists only up to 2^22).
*   **Limit:** measured on **one CPU** (Ryzen 9 3900X) and the AVX2 backend only. The one-thread table was tuned on an
    Intel Core Ultra 7 268V and a Ryzen 9 9950X, and D35's prototype on the 9950X found TwoPhase 1.2 to 2.2x slower with
    one thread (lengths not recorded); the AVX-512 backend gets the rule unmeasured. A tuning file restores the old
    choice (`avx2 serial 20 DIF8`, FAC-9). 2^23 and 2^24 stay 1.25 to 1.43x slower than FFTW.
*   **Revisit when:** a measurement on the 9950X or an Intel CPU disagrees (run `ffttune --threads 1`); or TwoPhase
    is extended to 2^23 and 2^24.
D44: the real FFT's split writes the mirrored half, and runs threaded when the inner FFT is TwoPhase
---------------------------------------------------------------------------------------------------
*   **What:** in `RFFT::fwd`, `fwd0` and `fwdu` (`src/otfft_algo.cpp`) step k of the split writes y[k] and
    y[N/2-k] and also their conjugates y[N-k] and y[N/2+k]. Those two are z[N/2-k] and z[k], the inputs that step
    has just read and that no other step reads, so the loop stays in place and race free; the separate mirror
    loop over y[1..N/2-1] is gone. The split runs on all threads from 2^20 as before (D30), and below that when
    the plan's complex FFT of length N/2 is TwoPhase with more than one thread (`RFFT::parallelSplit`, set in
    `setup`). Spec RFFT-7, RFFT-9.
*   **Why:** perf loop gap 3, the real FFT of 2^22 with 12 threads, was 1.16 / 1.22x slower than FFTW (fresh /
    resident) on a Ryzen 9 3900X. Of its 16.8 ms the inner FFT took about 7.5 ms; the copy, the split and the
    mirror (one more read and write of 32 MiB) the rest. FFTW's real FFT has no mirror pass at all (`rdft/ct-hc2c.c`
    does the split inside the last pass and writes N/2+1 values; the idea of fewer passes only, no code); OTFFT's
    API writes all N values, so the mirror is folded into the split instead. A first version kept the split on
    one thread below 2^20: with 12 threads that made real 2^17 to 2^19 1.15 to 1.39x slower, because TwoPhase leaves
    its output and the work buffer (the lower half of y) in the caches of all cores. With the threaded split
    those lengths need 0.69 to 0.80 of the time of master.
    Result, against master (2 rounds): with 12 threads real 0.69 to 0.92 from 2^17 (2^22: 0.87, against FFTW
    1.02 / 1.06), DCT 0.83 to 0.97; with 4 and 2 threads 0.76 to 1.02; with 1 thread real and DCT 0.90 to 1.00
    (single cases at 1.0 to 1.05 were noise when run on their own). Data: `docs/benchmarks.md`, "Real FFT: the
    split writes the mirrored half (D44)".
*   **Rejected:** the merged loop on one thread below 2^20 whatever the inner FFT (the slowdown above); the
    threshold 2^17 for all thread counts (iteration 1 of the perf loop: 2 threads up to 1.68x slower with the old
    two loops); a threaded input copy (no gain in the prototype, iteration 3); writing only N/2+1 values as FFTW
    does (an API change: RFFT-1 promises the whole spectrum).
    Extended by D66: the same split, two values of k at once in 256-bit registers.
*   **Limit:** one CPU (Ryzen 9 3900X, AVX2). The rule for the threaded split follows the table's choice of
    TwoPhase (D35), so a tuning file that gives TwoPhase changes it too. Only powers of two get the exception;
    other lengths below 2^20 keep the split on one thread. The inverse functions are unchanged (they have no
    mirror). N = 2 crashes, as before.
*   **Revisit when:** the copy of the input (3.3 to 3.7 ms of the 2^22 case) is folded into the inner FFT's first
    pass; or the real FFT gets a TwoPhase of its own with the split in phase 2, as FFTW's hc2c.

D45: from 2^20 the real FFT's inner TwoPhase reads the input directly
--------------------------------------------------------------------
*   **What:** the internal interface `FFT_IF` gets `fwd0From(in, x, y)`: an FFT of the values at `in` into `x`,
    `in` only read. Algorithms return `false` by default; TwoPhase implements it by gathering phase 1's strips
    from `in` (`Pass::run` has a separate input pointer, `nullptr` for in place). `FFT0::fwd0From` falls back to
    the copy and `fwd0`. `RFFT::inner` (`src/otfft_algo.cpp`) uses it from `OMP_THRESHOLD` = 2^20 in `fwd`,
    `fwd0` and `fwdu`; below that it copies as before. Spec RFFT-10. Stacked on D44.
*   **Why:** the real FFT first copied its input (N doubles) into the upper half of the output, and TwoPhase then
    gathered from there: a whole extra read and write of the data, 3.3 to 3.7 ms of 16.8 ms at 2^22 with 12
    threads. TwoPhase reads its input only in phase 1, so it can read the caller's array. FFTW's rdft2 solvers
    also read the real input directly in their first pass (`rdft/rdft2-*.c`, `rdft/ct-hc2c.c`; the idea only).
    Against D44 (Ryzen 9 3900X, 2 rounds): 2^20 to 2^23 with 12 threads real 0.62 to 0.90, DCT 0.66 to 0.91; with
    4 and 2 threads 0.71 to 0.96; with 1 thread no change (TwoPhase is not used there on this branch). Against FFTW
    with 12 threads: real 2^22 0.94 / 0.92 (D44: 1.02 / 1.06). Data: `docs/benchmarks.md`, "Real FFT: TwoPhase reads
    the input directly (D45)".
*   **Rejected:** reading the input directly at every length (with 12 threads real 2^17 to 2^19 with a fresh input
    1.05 to 1.08x slower and DCT 2^17 to 2^19 1.08 to 1.22x: input just written by one thread is slower to gather
    from all cores than to copy once on that thread); `memcpy` for the fallback copy (glibc's large copies bypass
    the cache: real and DCT 2^24 with 2 threads 1.08x slower); the same for the other algorithms (their first
    pass is a Stockham pass over the whole array that also writes it; it would need an out-of-place first pass in
    every kernel class).
*   **Limit:** one CPU (Ryzen 9 3900X, AVX2). Only TwoPhase reads directly, so the gain is where the real FFT's
    inner FFT is TwoPhase (from 2^20 with 2 or more threads; with D43 also with 1 thread). With D40, TwoPhaseMixed
    could do the same (not done). `in` must not overlap the output.
*   **Revisit when:** TwoPhaseMixed (D40) is merged; or a measurement shows the 2^20 threshold wrong on another CPU.
D46: TwoPhase for 2^23 and 2^24
-------------------------------
*   **What:** the TwoPhase class (D35) also takes the lengths 2^23 (M = 2^11) and 2^24 (M = 2^12), C = 4
    (`Shape<23>`, `Shape<24>` in `src/otfft_twophase.h`; `Tuning::TWOPHASE_MAX_LOG` = 24). The built-in table gives it
    to the AVX2 and AVX-512 backends with 2 or more threads there, as from 2^18 (before: SixStep). Tuning files may name
    TwoPhase up to 2^24. Spec CFFT-17, CFFT-19, FAC-10. This replaces D35's upper limit of 2^22.
*   **Why:** perf loop: with 12 threads the complex FFT of 2^23 and 2^24 was 1.36 to 1.74x slower than FFTW, and the real
    FFT of 2^24 (inner 2^23) 1.48 / 1.55x after D44 and D45. SixStep moves the data through memory more often (D35).
    Ryzen 9 3900X, against master (2 rounds): complex 2^23 and 2^24 0.37 to 0.53 with 12 threads, 0.48 to 0.56 with 4,
    0.59 to 0.68 with 2; real 2^24 0.63 to 0.79; DCT 2^24 0.83 to 0.91; other lengths unchanged. Against FFTW with 12
    threads: complex 2^23 0.72 / 0.67, 2^24 0.69 / 0.64 (were 1.36 / 1.46 and 1.59 / 1.74). Forced with one thread
    through a tuning file it needed 0.72 to 0.81 of DIF16's time. Data: `docs/benchmarks.md`, "TwoPhase for 2^23 and
    2^24 (D46)".
*   **Rejected:** M = 2^11 at 2^24 (one thread 0.06 slower, R*C tile of 2^15 values) and M = 2^12 at 2^23 (within 0.02).
    Larger lengths: the library's tables stop at 2^24.
*   **Limit:** one CPU (Ryzen 9 3900X, AVX2); the AVX-512 backend gets the rule unmeasured. The tiles are 2^13 and 2^14
    values (128 and 256 KiB): a CPU with less than 512 KiB of L2 per core may prefer other shapes. **With D43 merged**,
    whose one-thread rule ends at `TWOPHASE_MAX_LOG`, TwoPhase is also used with one thread at 2^23 and 2^24; that was
    measured only through the tuning file (0.72 to 0.81 of DIF16), not as the merged default.
*   **Revisit when:** D43 is merged (check the one-thread case), or another CPU disagrees.
*   **Superseded in part** by D52: with one thread 2^23 and 2^24 get DIF16 again.

D47: the real FFT's split runs threaded when the inner FFT is TwoPhaseMixed
--------------------------------------------------------------------------
*   **What:** `RFFT::parallelSplit` (D44) is also set for lengths that are not a power of two when the complex FFT of
    length N/2 gets TwoPhaseMixed (D40: AVX2/AVX-512, N/2 >= 250,000 with 4 or more threads, >= 500,000 with 2 or
    more). Spec RFFT-7. Needs D40 and D44 (developed on the local integration branch of D38-D46).
*   **Why:** the real FFT of 1,000,000 with 12 threads was 1.43 / 2.06x slower than FFTW with D40 and D44 merged: its
    inner FFT of 500,000 runs on all threads, but N < 2^20 kept the split on one thread, which then fetched the
    inner FFT's output from all cores' caches (the case D44 fixed for powers of two). Ryzen 9 3900X, against the
    integration branch (3 rounds): real 1,000,000 0.58 (12 threads), 0.68 (4), 0.81-0.83 (2); DCT 1,000,000 0.74-0.83,
    0.83-0.85, 0.91-0.92; 100,000 unchanged. Against FFTW with 12 threads: real 0.84 / 1.20, DCT 1.05 / 1.16. Data:
    `docs/benchmarks.md`, "Real FFT: threaded split for TwoPhaseMixed (D47)".
*   **Rejected:** a threshold by length alone (the inner algorithm decides where the data lies, D44).
*   **Limit:** one CPU (Ryzen 9 3900X, AVX2). The input copy is still not skipped for TwoPhaseMixed (D45 covers
    TwoPhase only).
*   **Revisit when:** its thresholds change. (TwoPhaseMixed reads the input directly since D48.)

D48: TwoPhaseMixed reads the real FFT's input directly
-----------------------------------------------------
*   **What:** TwoPhaseMixed (D40) implements `FFT_IF::fwd0From` (D45): its first phase gathers the columns from the
    separate input instead of from `x`. `RFFT::inner` calls it, and so skips the copy of the input into the output,
    also below 2^20 when the length is not a power of two and the split is threaded (D47), which is exactly when the
    inner FFT is TwoPhaseMixed. Spec CFFT-23, RFFT-10. Needs D40, D45 and D47 (developed on D47's branch).
*   **Why:** perf loop: after D47 the real FFT of 1,000,000 with 12 threads was still 0.87 / 1.22x of FFTW and the
    DCT 1.06 / 1.10x. The copy ran on one thread and left the data in one core's cache for a threaded phase 1. Ryzen
    9 3900X, against D47 (3 rounds), fresh / resident: real 1,000,000 0.87 / 0.64 (12 threads), 0.87 / 0.68 (4),
    0.89 / 0.78 (2); DCT 1,000,000 0.88 to 0.92; 100,000 (code unchanged) 0.96 to 1.03. Against FFTW with 12
    threads: real 0.76 / 0.78, DCT 0.95 / 0.96. Data: `docs/benchmarks.md`, "TwoPhaseMixed reads the real input
    directly (D48)".
*   **Rejected:** a length threshold as in D45 (2^20): TwoPhaseMixed only runs from N/2 = 250,000, where reading the
    input directly already wins.
*   **Limit:** one CPU (Ryzen 9 3900X, AVX2). `in` must not overlap the output (as D45).
*   **Revisit when:** TwoPhaseMixed's thresholds change, or the real FFT's inner FFT gets another algorithm.

D49: TwoPhaseMixed from 100,000 with 8 or more threads
------------------------------------------------------
*   **What:** the default rule of D40 gets a third case: a length that is not a power of two gets TwoPhaseMixed from
    N = 100,000 when 8 or more OpenMP threads are available (AVX2/AVX-512, factor pair required as before). The cases
    of D40 (250,000 with 4 threads, 500,000 with 2) stay. The real FFT and the DCT follow for their inner FFT of N/2,
    and with it D47's threaded split and D48's direct input. Spec CFFT-22.
*   **Why:** perf loop: with 12 threads the complex FFT of 100,000 was 2.44x slower than FFTW with the input in the
    cache (386 vs 158 us): the mixed radix class runs on one thread below 2^19 (D30), so OTFFT gained nothing from
    cached data. Ryzen 9 3900X, same binary with the rule switched by an environment variable (scratch only), 3
    rounds, new over old, fresh / resident: complex 100,000 0.97-1.03 / 0.75-0.77 (8 threads), 0.95-1.00 / 0.71-0.75
    (12); with a scratch program on the public API, complex 150,000 and 200,000 0.63-0.68 (8 and 12 threads), real
    200,000 0.83-0.86 / 0.69-0.72; real and DCT 100,000 (inner 50,000, unchanged) and 1,000,000 0.98-1.01. Against
    FFTW with 12 threads: complex 100,000 0.82 / about 1.8 (was 0.83 / 2.44). Data: `docs/benchmarks.md`,
    "TwoPhaseMixed from 100,000 with 8 or more threads (D49)".
*   **Rejected:** the same lower bound with 4 threads (complex 100,000 fresh 1.27, resident 1.03-1.04 slower); a
    bound of 50,000, which also gives TwoPhaseMixed to the real FFT and the DCT of 100,000 (real fresh 1.13-1.33,
    DCT 1.35-1.53 slower, with 4 and 12 threads).
*   **Limit:** one CPU (Ryzen 9 3900X, 12 cores, AVX2); 9 to 11 threads and other CPUs are not measured. The complex
    prime 100,003 looked 1.04-1.20 slower in a run after other lengths, but alone it is unchanged (0.99 / 1.00): with
    4 or more threads its Bluestein FFT pads to 2^18 (D42), which the rule does not touch; the difference was the
    process state the bench leaves behind.
*   **Revisit when:** a CPU with fewer cores per L3 than the 3900X is measured, or the mixed radix class gets threaded
    passes that scale (D30).

D50: The real FFT by decimation in time with one thread at 2^20 to 2^22
-----------------------------------------------------------------------
*   **What:** new class `RealDIT` (`src/otfft_algo_realdit.cpp`). With the AVX2 and AVX-512 backends and one OpenMP
    thread, `RFFT`'s forward functions for N = 2^20, 2^21 and 2^22 read the input as h = N/2 complex values, gather
    them into P = 8 sequences of m = h/8 (padded by 4 values against cache-set conflicts), transform each with a plan
    of length m made for one thread (new `oneThread` flag of `FFT0::setup`), and then make one pass over the column
    pairs k1, m-k1 that does the twiddles, a radix-8 DFT and the real/complex split and writes all N bins, buffered
    in runs of 32 values per output stream, with streaming stores. The inverse functions keep the inner complex FFT.
    The idea is FFTW's `rdft2` with a hc2c combining pass (`rdft/ct-hc2c.c`, `rdft/ct-hc2c-direct.c`, FFTW 3.3.10);
    the code is OTFFT's own. Spec RFFT-11.
*   **Why:** perf loop (iterations 20 to 22): the one-thread real FFT was 1.3 to 1.6x slower than FFTW at 2^20 to
    2^22: its inner complex FFT of N/2 and the split each pass over the whole array. Ryzen 9 3900X, against master
    (3 alternating rounds), fresh / resident: real 2^20 0.83 / 0.77, 2^21 0.87 / 0.88, 2^22 0.84 / 0.84; DCT 0.87 /
    0.87, 0.91 / 0.91, 0.91 / 0.91. Against FFTW-measure: real 2^20 1.51 / 1.56 -> 1.25 / 1.21, 2^21 1.32 / 1.35 ->
    1.15 / 1.18, 2^22 1.41 / 1.44 -> 1.19 / 1.21. Data: `docs/benchmarks.md`, "Real FFT by decimation in time with
    one thread (D50)".
*   **Rejected:** with several threads at 2^15 to 2^19 (perf-loop iteration 21): 0.74 to 0.93 with the input in the
    cache, but up to 2.0x slower when the input was just written by one thread, and the DCT 1.2 to 2.5x slower (the
    gather moves the input across the CCXs). With one thread: 2^19 (real 1.21 to 1.26), 1,000,000 (1.16 to 1.28),
    2^23 and 2^24 (real 1.03 to 1.13; the DCT gained 0.76 to 0.85 there, but a rule per kind was not worth it).
*   **Limit:** measured on two CPUs: Ryzen 9 3900X (above) and Core Ultra 7 268V (Lunar Lake, GCC under WSL and
    MSVC, 2026-12-08): 2^21 0.83 to 0.86, 2^22 0.66 to 0.76, but 2^20 0.95 to 1.04 there (`docs/benchmarks.md`,
    "Second CPU"). AVX-512 unmeasured. A plan of these lengths holds about 16N bytes
    more (work array and twiddle table). The output must be 16-byte aligned (as everywhere in OTFFT).
*   **Revisit when:** sub-FFTs that read the input with a stride (no gather) or a radix-16 combining pass are tried,
    or another CPU is measured; then also 2^23, 2^24 and the DCT. If 2^20 does not gain on a third CPU either, drop
    it from the rule or tie it to the L3 size.
*   **Superseded in part** by D60: 2^22 uses the inner complex FFT again.

D51: The benchmark measures with scattered and with contiguous physical memory
------------------------------------------------------------------------------
*   **What:** two new options of `otfft_bench` (Linux only; elsewhere they stop with an error). `--fragment GIB`
    touches GIB of memory before the runs and gives back every other 4 KB page (`madvise(MADV_DONTNEED)`); the other
    half stays allocated until the process ends, so the pages given back cannot merge, and the arrays the runs allocate
    afterwards are made of single scattered pages, as in a program that has run for a long time. `--contiguous` does the
    opposite: it allocates and keeps as much memory as `/proc/buddyinfo` lists in free blocks below 2 MiB, so the
    arrays come from large, physically contiguous blocks. Both mappings are `MADV_NOHUGEPAGE`. Without either option the
    state is whatever the machine has.
*   **Why:** on 2026-12-08 the same build measured the one-thread complex FFT of 2^24 at 262 ms in a small test program
    and at 480 to 736 ms in `otfft_bench` (Ryzen 9 3900X). The difference was the physical memory: TwoPhase (D35) and
    SixStep read and write columns 32 to 64 KB apart, one cache line per 4 KB page and visit, which is cheap only while
    the pages are contiguous (the CPU then holds several pages in one TLB entry). On scattered pages (a test program that
    first scattered 2 GiB) TwoPhase took 3.9 times as long at 2^22 and 1.8 times at 2^24, FFTW 1.0 to 1.1 times (its
    strided passes work on 64 columns at a time through a buffer); in the benchmark grid DIF16 took 0.8 to 1.0 times its
    time with contiguous memory. Whether a benchmark saw the fast or the slow case depended on what had run before on the machine, also inside the same `otfft_bench` run
    (setup and the PocketFFT reference scatter memory). With one thread and scattered memory OTFFT was 2.3 to 5.1 times
    slower than FFTW from 2^22. Data: `docs/benchmarks.md`, "Scattered and contiguous physical memory (D51)".
*   **Rejected:** dropping the page cache or compacting memory (`/proc/sys/vm/compact_memory`; needs root, and the
    scattered case is the one to measure); huge pages for the benchmark's arrays (a caller's buffers are usually not
    on huge pages, and they would hide the effect).
*   **Limit:** `--contiguous` does not give back the state of a freshly started machine: complex 2^22 with one thread
    took 87 to 131 ms with it after a day of use, 57 ms in the morning. Measured on one CPU (Ryzen 9 3900X, AMD, which
    merges the TLB entries of contiguous pages); Intel CPUs may be less sensitive to the difference.
*   **Revisit when:** a TwoPhase with wider strided passes (batches of columns through a buffer) is tried; on another CPU;
    if a way to compact memory without root is found.
*   **Superseded in part** by D53: the cause is not the TLB but L2 cache-set conflicts, and contiguous pages are the bad
    case, not the good one. `--contiguous` does not model a freshly started machine, and `--fragment` (every other page)
    is a bad case of its own; `--scatter` models mixed free memory. The options stay as described above.

D52: DIF16 with one thread at 2^23 and 2^24
-------------------------------------------
*   **What:** with one OpenMP thread the AVX2 and AVX-512 backends use DIF16 for the complex FFT of 2^23 and 2^24
    (`SERIAL_TWOPHASE_MAX_LOG` = 22 in `src/otfft_algo.cpp`); TwoPhase stays at 2^20 to 2^22 with one thread (D43) and
    at all its lengths with several threads. The complex FFT inside the real FFT follows the same rule, so the real FFT
    of 2^24 with one thread gets an inner DIF16. Spec CFFT-19. Supersedes D46 for one thread.
*   **Why:** with D43 and D46 merged, TwoPhase also ran with one thread at 2^23 and 2^24, measured only through a tuning
    file on a machine with contiguous memory. With scattered physical memory (D51) it needs about twice its time there,
    DIF16 does not. Ryzen 9 3900X, one thread pinned, against master (3 alternating rounds, `--contiguous` /
    `--fragment 8`), fresh / resident: complex 2^23 0.67 / 0.65 and 0.34 / 0.33, 2^24 0.69 / 0.68 and 0.27 / 0.26; real
    2^24 0.56 / 0.55 and 0.34 / 0.33; DCT 2^24 1.01 / 1.01 and 0.52 / 0.51. Data: `docs/benchmarks.md`, "DIF16 with
    one thread at 2^23 and 2^24 (D52)".
*   **Rejected:** DIF16 at 2^22 as well (with scattered memory 0.45 of TwoPhase, but on a freshly started machine TwoPhase
    needed only 0.61 to 0.63 of DIF16 there, D43; kept for now); changing
    `ALGORITHM_SERIAL` (it also serves the SSE2 and AVX backends, which were not measured; it has DIF8 at 2^24).
*   **Limit:** one CPU (Ryzen 9 3900X, AVX2); the AVX-512 backend gets the rule unmeasured. The real FFT of 2^23 (inner
    2^22, code unchanged) came out at 1.05 / 1.06 with contiguous memory in all three rounds, 0.97 / 0.98 with
    scattered memory: a difference of the binaries, not of the rule.
*   **Revisit when:** TwoPhase gets wider strided passes (batches of columns through a buffer, D51), or on another CPU.
*   **Evidence revisited** by D53: the A/B above used only the two states that are bad for TwoPhase. With pages in random
    order (`--scatter`, and a freshly started machine) TwoPhase needs only 0.69 to 0.71 of DIF16's time at 2^23 and 2^24.
    D52 is kept for now: DIF16 takes about the same time in every state, TwoPhase between 0.7 and 3.8 times DIF16's.
    Revisit when TwoPhase no longer depends on the page layout.
*   **Superseded in part** by D63: with one thread the AVX2 and AVX-512 backends now give FourStep, not DIF16, to
    the complex FFT of 2^23 and 2^24. The rest of D52 (TwoPhase stays at 2^20 to 2^22 with one thread) stands.

D53: TwoPhase depends on the physical page layout through L2 cache-set conflicts; `otfft_bench --scatter`
---------------------------------------------------------------------------------------------------------
*   **What:** (1) The explanation of D51 is corrected: TwoPhase's slowdown with some physical page layouts comes from L2
    cache-set conflicts, not from TLB misses, and physically contiguous memory is a bad case, not the good one. (2) New
    option `otfft_bench --scatter GIB` (Linux only): touches GIB of memory and gives back a random half of its 4 KB pages
    (fixed seed), so the arrays the runs allocate get pages of all page colours in random order, as on a machine whose
    free memory is mixed. The comments of `--fragment` and `--contiguous` say what they model. (3) D52 is kept, with its
    evidence revisited.
*   **Why:** after a reboot on 2026-12-08 the one-thread complex FFT of 2^22 (TwoPhase) took 54 ms without an option,
    129 ms with `--contiguous` and 263 ms with `--fragment 8`: `--contiguous` was the slow case on a fresh machine,
    which contradicts D51. Counters per transform at 2^22 (one thread, Ryzen 9 3900X; a test program that prepares the
    free memory like the options): TLB misses 3.2 M in all four states; L2 misses 4.5 M without preparation, 5.7 M with
    the random half, 8.9 M contiguous, 14.5 M every other page; the cycles follow the L2 misses (224, 258, 456, 839 M).
    The L2 cache is indexed by physical address. TwoPhase reads and writes columns 32 to 64 KB apart, a power of two:
    on contiguous memory every access of a column lands in the same few sets, and with every other page given back only
    half of the page colours are left. Pages in random order spread the accesses over all sets. Four states, one thread,
    resident: complex 2^22 50 / 108 / 159 to 174 / 48 ms (none / contiguous / every other / random), 2^21 25 / 78 / 97 to
    110 / 25 ms; DIF16 at 2^23 153 to 164 ms in all four. With 12 threads: complex 2^22 15 / 20 / 22 to 51 / 15 ms. With
    random pages OTFFT / FFTW with one thread: 0.92 to 0.99 at 2^20 to 2^22, 1.39 to 1.43 at 2^23 and 2^24 (DIF16, D52);
    with TwoPhase forced there it needs 0.69 to 0.71 of DIF16's time. Data: `docs/benchmarks.md`, "Physical page layout:
    the cause and a random state (D53)".
*   **Rejected:** renaming `--contiguous` and `--fragment` (they do what their names say; their meaning for TwoPhase is
    corrected here); reverting D52 now (30% faster with random pages, but 1.5 to 3.8 times slower with contiguous or
    every-other pages; DIF16 hardly depends on the layout).
*   **Limit:** one CPU (Ryzen 9 3900X: 512 KiB L2 per core, 8 ways). Which layout a caller's arrays get depends on the
    machine: large allocations on a machine with much free memory come from large contiguous blocks, mixed free memory
    gives pages in random order. The fragment state's 12-thread runs varied up to 2.6 times between two rounds.
*   **Revisit when:** TwoPhase is changed to avoid the conflicts (padding of its own work array, wider strips); then D52
    with `--scatter` and `--contiguous`.

D54: The complex FFT of length 1 is the identity; the real FFT and the DCT of length 2 work
------------------------------------------------------------------------------------------
*   **What:** the complex FFT class keeps no plan for N = 1 (and N = 0); its forward and inverse functions now return
    without touching the value, and `fwd0From` copies it, instead of calling through the missing plan. With that the
    real FFT of length 2, whose complex FFT has length 1, and the DCT of length 2 work. Spec CFFT-24, RFFT-12, DCT-7.
*   **Why:** `createComplexFFT(1)`, `createRealFFT(2)` and `createDCT(2)` crashed with a segmentation fault in the first
    transform (found on 2026-11-30, `docs/benchmarks.md`, "Problems found", 6). `otfft_bench --sizes pow2all` with the
    real FFT and the DCT stopped at N = 2 and needed `--min-n 4`. The DFT of one value is that value, and every
    normalisation (1/N, 1/sqrt(N)) is 1 there, so there is nothing to compute.
*   **Rejected:** rejecting N = 1 in `setup` with an exception (the public functions have no error path, and other
    lengths work without one); a special case in the real FFT for N = 2 only (the complex FFT of length 1 would still
    crash).
*   **Limit:** odd N for the real FFT and the DCT is unchanged (asserted in debug builds, not defined).

D55: Benchmark A/B over many fresh processes, `benchmarks/ab.py`
----------------------------------------------------------------
*   **What:** a script that compares variants of `otfft_bench` (two builds, or one build with other options) over K
    fresh processes per variant, in each page-layout state of D51 / D53 (none, `--scatter`, `--contiguous`,
    `--fragment`). Order: K rounds, every state in each round, the variants of a state in a random order (fixed seed).
    Optional pinning (`taskset`) and a wait for a load average below a limit. Per state, kind, length, input mode and
    library it reports the ratio of the medians of the per-process times, a 95% bootstrap interval (processes
    resampled), the chance that a process of the variant is faster, the spread of each variant, the processes needed
    for an interval of about +-gain/2, and a verdict with the keep rule's limits (faster, slower, same, unclear).
    `--resume` and `--summarize` for long runs. Standard library only. Usage: `docs/benchmarks.md`, "Reproduce".
*   **Why:** the A/B of iteration 27 (`docs/perf-loop.md`) used 3 alternating rounds per state, as all A/Bs of the
    loop before it. At 2^21 to 2^24 with one thread the same binary in the same state moved by up to 3x between
    processes (D53: the physical pages a process gets decide its L2 set conflicts), so the rounds decided more than
    the change, and the result was inconclusive. A decision needs the distribution over many processes, and a way to
    see how many are enough: the column `needed` scales the interval measured to one of +-2.5% (its width goes with
    1/sqrt(K); a first estimate from the standard deviation of the log times was rejected, because a few outlying
    processes inflated it tenfold while the interval of the median stayed narrow).
*   **Validated** by an A/A run on 2026-12-09 (one binary of master `46979b6` as both variants, Ryzen 9 3900X, a
    freshly started machine, one thread pinned, complex 2^21 to 2^24 resident, 20 processes per variant and state,
    60 minutes). With `--scatter` and `--contiguous` every row came out "same", ratios 0.998 to 1.005, intervals
    within 0.992 to 1.011, spreads mostly 1.01 to 1.05 (up to 1.55 with `--contiguous` at 2^24). Without an option two
    rows stayed "unclear" (2^22: 0.966 to 1.052; 2^24: 0.844 to 1.126): there the machine drifted during the run,
    2^24 took either about 330 or about 455 ms, more often 330 in the later rounds, after many processes had mixed the
    free memory. Both variants drifted alike (ratio 1.016 and 0.988), as the random order intends. Data:
    `docs/benchmarks.md`, "A/A run of the A/B harness (D55)".
*   **Rejected:** more rounds by hand (no interval, no record of the order); one process running both variants (two
    builds of the library cannot share a process, and in one process the same arrays would favour one variant);
    t-tests on the times (the per-process times are skewed: medians and a bootstrap need no distribution).
*   **Limit:** Linux for the states other than `none` (the options of D51 / D53); the processes of one run leave the
    free memory more mixed for the next ones, so `none` means "what the machine gives at that point" and drifts; decide
    on `--scatter` and `--contiguous` (20 processes per variant gave +-1% there), and read `none` as a check. One CPU;
    the 3x spread of iteration 27 came from a machine after a day of fragmenting runs and was not seen here.
*   **Revisit when:** a run on a used machine needs far more processes than this one; then fix the layout of the
    arrays instead (huge pages) or measure in one process with fresh arrays per sample.

D56: TwoPhase with strips of 16 for one thread at 2^21 and 2^22
---------------------------------------------------------------
*   **What:** a TwoPhase plan of 2^21 or 2^22 made with one OpenMP thread uses strips of C = 16 columns instead of 4
    (`SerialShape`, `SERIAL_WIDE_MIN_LOG` / `SERIAL_WIDE_MAX_LOG` in `src/otfft_twophase.h`); the tiles keep their M.
    Plans made with several threads, and the other lengths, keep `Shape`. D52 (DIF16 with one thread at 2^23 and
    2^24) stays. Spec CFFT-25.
*   **Why:** TwoPhase reads and writes rows 32 to 64 KB apart, one 64-byte line per row with C = 4; depending on the
    physical page layout these accesses meet in a few L2 sets (D53). With C = 16 each row access covers 256 bytes,
    so a strip needs a quarter of the passes over the strided rows. A/B with `benchmarks/ab.py` (D55), Ryzen 9 3900X,
    one thread pinned, resident, 20 fresh processes per variant and state, against master `a573267`; ratio of the
    medians, `--scatter` / `--contiguous`: complex 2^21 0.896 / 0.400, 2^22 0.872 / 0.655, all intervals within
    +-2%; real and DCT at the lengths whose inner complex FFT is 2^22: real 2^23 0.936 / 0.671, DCT 2^23 0.912 /
    0.541; every other row (2^20 to 2^24, complex, real, DCT) "same" except DCT 2^24 contiguous "unclear" (0.997,
    0.942 to 0.999). Data: `docs/benchmarks.md`, "TwoPhase with strips of 16 for one thread (D56)".
*   **Rejected:** strips of 16 from 2^21 with TwoPhase again at 2^23 and 2^24 (iteration 27; with the harness on
    2026-12-10: 1.55 and 2.16 times slower than DIF16 at 2^23 and 2^24 with `--scatter`, real 2^24 1.42, though 0.62
    to 0.70 with `--contiguous`); strips of 16 with several threads (1.0 to 1.06 of C = 4 in the prototype of
    iteration 27: tiles of 0.5 to 1 MiB per thread crowd the L3); C = 8 (the prototype had it within a few percent of
    16 at 2^21 and slower at 2^22); padding the work array's rows (no gain in the prototype).
*   **Limit:** one CPU (Ryzen 9 3900X, AVX2); the AVX-512 backend gets it unmeasured. The forward real FFT of 2^20
    to 2^22 with one thread uses RealDIT (D50), so of the real FFT only 2^23 (inner 2^22) was measured to gain; the
    inverse real FFT of 2^22 (inner 2^21) and of 2^23 also gets the wider strips, not measured (the benchmark times
    the forward functions).
    12 threads were not re-measured: their code path is unchanged.
*   **Revisit when:** TwoPhase avoids power-of-two strides on the caller's array (then D52 as well), or on another CPU.
*   **Re-checked** with D57 on 2026-12-12 (the first A/B ran before `otfft_bench` fixed glibc's mmap threshold, so
    each variant's arrays could sit in memory of its earlier lengths). Master `8c0d97b` (with D58) against the same
    source with strips of 4, 16 processes per variant and state, otherwise as above; `--scatter` / `--contiguous`:
    complex 2^21 0.886 / 1.078 (unclear, 0.44 to 1.31), 2^22 0.859 / 0.847, real 2^23 0.887 / 0.926, DCT 2^23 0.937
    / 0.544; every other row "same" or "unclear", none slower. The gain with pages in random order holds; the large
    gain with contiguous pages at 2^21 cannot be confirmed: with fresh mappings (D57) the processes there spread 2.8
    times. Data: `docs/benchmarks.md`, "TwoPhase with strips of 16 for one thread (D56)".

D57: `otfft_bench` fixes glibc's mmap threshold
-----------------------------------------------
*   **What:** `otfft_bench` calls `mallopt(M_MMAP_THRESHOLD, 128 KiB)` at the start (glibc only). Every array of
    128 KiB or more, the bench's and the library's, then gets its own fresh mapping.
*   **Why:** glibc raises the mmap threshold when a mapped block is freed, up to 32 MiB. After the 2^20 runs, the
    arrays of 2^21 (32 MiB) and the library's tiles and tables came from the heap, in memory of the earlier lengths,
    and which pages they got depended on everything the process had allocated before. In an A/B on 2026-12-12 (one
    thread, `--scatter`) one binary gave complex 2^21 / 2^22 in 26.0 / 64.7 ms with one command line and 20.4 / 37.3
    ms with another that differed only in `--kinds`; a longer `--csv` name or a tuning file was enough. Each variant
    was consistent over its 12 processes (spread 1.01 to 1.07), so the A/B compared heap histories, not code. A
    different `--scatter` seed changed nothing (six seeds within 2%); with the threshold fixed both command lines gave
    22.9 / 23.0 ms at 2^21.
*   **Rejected:** a seed for `--scatter` per round (no effect, see above); `MALLOC_MMAP_THRESHOLD_` in `ab.py` (other
    callers of the bench would still get the history).
*   **Limit:** glibc only. With fresh mappings `--contiguous` gives each process its own layout: spreads up to 3.4
    times between processes (before: 1.01 to 1.3), so decisions with `--contiguous` need wide intervals read as
    unclear. A/Bs before this one (D55, D56) ran without it.

D58: TwoPhase with one thread writes its strided rows with non-temporal stores
------------------------------------------------------------------------------
*   **What:** a TwoPhase plan made with one OpenMP thread for 2^20 or more writes the strided rows of both phases (the
    work array y in phase 1, x in phase 2) with `_mm_stream_pd` when that array is 64-byte aligned, then a fence
    before the barrier between the phases. Several threads, shorter lengths and unaligned arrays keep plain stores.
    The table is unchanged: one thread keeps DIF16 at 2^23 and 2^24 (D52). Spec CFFT-26.
*   **Why:** each row of a strip is C*16 bytes, whole 64-byte lines that this phase does not read again. A plain
    store reads the line first and keeps it in the L2, where the power-of-two stride puts all rows into a few sets
    (D53) and evicts the tile. A/B with `benchmarks/ab.py` (D55) and the bench of D57, Ryzen 9 3900X, one thread
    pinned, resident, 12 processes per variant and state, against the same binary with plain stores; ratio of the
    medians, `--scatter` / `--contiguous`: complex 2^20 0.852 / 0.647, 2^21 0.892 / 0.976 (unclear), 2^22 0.879 /
    0.902, real 2^23 (inner 2^22) 0.876 / 0.881; every other row "same" or "unclear" (medians 0.97 to 1.04), none
    slower. Data: `docs/benchmarks.md`, "TwoPhase with non-temporal stores for one thread (D58)". RealDIT (D50)
    uses streaming stores in its combining pass for the same reason.
*   **Rejected:** TwoPhase again at 2^23 and 2^24 with one thread (with streamed stores and a tuning file:
    `--scatter` 0.650 / 0.660 of DIF16, real 2^24 0.656, DCT 2^24 0.809, but `--contiguous` 2^23 1.351, slower, and
    2^24 0.990, interval 0.922 to 1.066); streamed stores with several threads (not measured; below 2^20 the arrays
    fit in the L3, where the next pass would find them); streaming only the full lines of unaligned rows (with C = 4
    an unaligned row has none).
*   **Limit:** one CPU (Ryzen 9 3900X, AVX2). Only for 64-byte aligned arrays: large `std::vector`s are 16-byte
    aligned and OTFFT's own `simd_array` 32-byte aligned with the AVX backends; the work array of `ComplexFFT`
    follows x (D31). The A/B's arrays were 64-byte aligned. The output x is not in the cache afterwards; at 2^20 and
    more with one thread it did not fit in the L2 anyway.
*   **Revisit when:** 2^24 alone with TwoPhase and streamed stores (more processes on `--contiguous`), several
    threads from 2^20, or another CPU.
*   **Extended** by D59 to plans made with several threads, from 2^21.

D59: TwoPhase with several threads streams its strided rows from 2^21
---------------------------------------------------------------------
*   **What:** TwoPhase plans made with several OpenMP threads for 2^21 or more write their strided rows with
    non-temporal stores, as D58 does for one thread from 2^20 (`STREAM_MIN_LOG_THREADED` in `src/otfft_twophase.h`;
    64-byte aligned arrays only; each thread fences its stores before the barrier between the phases). Spec CFFT-26.
*   **Why:** A/B with `benchmarks/ab.py`, Ryzen 9 3900X, 12 threads (not pinned), 20 processes per variant and state,
    master `4e0320c` against the same source streaming from 2^20 with every thread count; ratio of the medians, fresh
    / resident: with `--scatter` complex 2^20 1.174 / 1.743 (slower), 2^21 0.936 / 0.882, 2^22 0.819 / 0.706, 2^23
    0.807 / 0.731, 2^24 0.805 / 0.738; real 2^22 to 2^24 0.85 to 0.92; with `--contiguous` complex 2^21 to 2^24 0.70
    to 0.89, real 2^22 to 2^24 0.79 to 0.90, 2^20 unclear; DCT "same" everywhere. At 2^20 the array and the work
    array (16 MiB each) fit in the L3 of the four CCXs that 12 threads use, so the next pass finds them there; from
    2^21 they do not. Data: `docs/benchmarks.md`, "TwoPhase with non-temporal stores for several threads (D59)".
*   **Rejected:** streaming from 2^20 with several threads (above).
*   **Limit:** measured with 12 threads only; 2 to 8 threads get the same rule unmeasured (with fewer threads less L3
    is in use, which may move the limit). One CPU (Ryzen 9 3900X: 4 CCXs of 16 MiB L3), AVX2 backend. The real FFT
    of 2^21 (inner 2^20) is unchanged (unclear in the A/B, 0.97 to 1.06).
*   **Revisit when:** another CPU or L3 size, or a thread count other than 12 matters.

D60: The real FFT of 2^22 with one thread leaves RealDIT
--------------------------------------------------------
*   **What:** `RealDIT::selected` (`src/otfft_algo_realdit.cpp`) takes N = 2^20 and 2^21 only; with one thread the
    forward real FFT of 2^22 runs the inner complex FFT of 2^21 (TwoPhase with D56 and D58) and the split again.
    Spec RFFT-11.
*   **Why:** D50 compared RealDIT with the inner FFT before D56 and D58 made TwoPhase faster at 2^21. A/B with
    `benchmarks/ab.py`, Ryzen 9 3900X, one thread pinned to CPU 2, 20 processes per variant and state, master
    `45021e2` with RealDIT against the same binary with RealDIT switched off (a prototype environment switch, not
    in the library); ratio of the medians inner / RealDIT, fresh / resident: real 2^22 0.901 / 0.884 with
    `--scatter`, 0.727 / 0.700 with `--contiguous`; DCT 2^22 0.992 / 0.989 (same) and 0.858 / 0.850. Data:
    `docs/benchmarks.md`, "The real FFT of 2^22 with one thread: RealDIT against the inner TwoPhase (D60)".
*   **Rejected:** leaving RealDIT at 2^20 (inner FFT 1.15 / 1.17 slower with `--scatter`, 1.37 / 1.48 with
    `--contiguous`; DCT 1.07 to 1.12) and at 2^21 (real "same" with `--scatter`, 0.89 / 0.86 with `--contiguous`,
    but the DCT 1.045 / 1.046 slower with `--scatter`, over the 3% limit).
*   **Limit:** one CPU (Ryzen 9 3900X), AVX2 backend. On the Core Ultra 7 268V D50 measured RealDIT at 2^22 at 0.66
    to 0.76 of the then inner FFT, before D56 and D58; unmeasured since. 2^23 and 2^24 were "same" (no change).
*   **Revisit when:** another CPU is measured, or the inner TwoPhase at 2^20 changes (then 2^21 again).

D61: TwoPhaseMixed with one thread above 2^19 up to 2,500,000
-------------------------------------------------------------
*   **What:** with the AVX2 and AVX-512 backends and one OpenMP thread, a complex FFT whose length N is not a power
    of two and has a factor pair (CFFT-20) gets TwoPhaseMixed (D40) instead of the mixed radix class for
    2^19 < N <= 2,500,000 (`useTwoPhaseMixed` in `src/otfft_algo.cpp`). The real FFT and the DCT get it for their
    complex FFT of N/2 by the same rule; their split stays on one thread (the threaded split of D47 now needs
    several threads). Spec CFFT-22.
*   **Why:** above 2^19 the mixed radix class's array and work array (32 N bytes) no longer fit in a 16 MiB L3 (one
    CCX of the Ryzen 9 3900X); TwoPhaseMixed transforms factors of about sqrt(N) in the cache. A/B with
    `benchmarks/ab.py`, one thread pinned, 20 processes per variant and state, master `b014b48` against the same
    binary with the one-thread rule switched on (a prototype environment switch): complex 1,000,000 0.793 / 0.799
    (fresh / resident) with `--scatter`, 0.772 / 0.763 with `--contiguous`; everything else unchanged ("same", two
    one-sided outliers of unchanged code, 0.92 and 1.03). Probes of single processes (`probe.cpp`, resident):
    TwoPhaseMixed / mixed radix 1.15 to 1.82 at 250,000 to 512,000, 0.62 to 0.91 at 540,000 to 2,500,000, 1.03 to
    1.16 at 2,880,000 to 8,000,000. Data: `docs/benchmarks.md`, "TwoPhaseMixed with one thread (D61)".
*   **Rejected:** TwoPhaseMixed with one thread from 1,000 (slower up to 512,000; the real FFT and the DCT of
    1,000,000, inner 500,000, 1.11 to 1.21 slower) and without an upper limit (slower from 2,880,000).
*   **Limit:** one CPU (Ryzen 9 3900X), AVX2 backend. Of the benchmark's lengths only complex 1,000,000 lies in the
    range; the edges come from the single-process probes, and the real FFT and the DCT of 1,080,000 to 5,000,000
    (inner FFT in the range) are unmeasured. The cause of the upper edge is not known; strided rows as in D53 and
    D58 are a guess. The lower edge is tied to a 16 MiB L3.
*   **Revisit when:** another CPU or L3 size is measured, or TwoPhaseMixed gets non-temporal stores (D58), which may
    move the upper edge.

D62: TwoPhaseMixed with several threads streams its work rows
-------------------------------------------------------------
*   **What:** a TwoPhaseMixed plan (D40) made with several OpenMP threads writes phase 1's rows of the work array y
    with non-temporal stores, if R is a multiple of 4 (each row of a strip is one cache line) and y is 64-byte
    aligned at run time; each thread fences its stores before the barrier between the phases (`streamsWork` in
    `src/otfft_algo_twophasemixed.cpp`). Phase 2 and plans made with one thread keep plain stores. Spec CFFT-27.
*   **Why:** A/B with `benchmarks/ab.py`, Ryzen 9 3900X, 20 processes per variant and state, master `847b3cc` against
    the same binary streaming y (a prototype environment switch); ratio of the medians, resident input, `--scatter`
    / `--contiguous`: 12 threads (not pinned) complex 100,000 0.881 / 0.876, complex 1,000,000 0.918 / 0.895, real
    1,000,000 (inner 500,000) 0.927 / 0.926; with a fresh input "same"; DCT "same" or "unclear"; nothing slower.
    Data: `docs/benchmarks.md`, "TwoPhaseMixed with non-temporal stores (D62)".
*   **Rejected:**
    *   Streaming y with one thread. The A/B gave complex 1,000,000 0.894 / 0.923 (resident), but single-process
        probes gave 1.07 at 600,000, 0.88 at 750,000 and 1,000,000, and 0.97 to 1.02 from 1,500,000 to 2,500,000:
        a rule that gains would have to fit the benchmark's length.
    *   Streaming phase 2's rows into x: with one thread 1.16 to 1.18 at 540,000; with 12 threads 2.1 times slower
        at 250,000 and 1,000,000 with a resident input, where x otherwise stays in the caches for the next call.
        With 12 threads it helped from 3,000,000 (0.83 to 0.85), a length the benchmark does not have.
*   **Limit:** measured with 1 and 12 threads only (2 to 8 threads get the rule unmeasured); one CPU, AVX2 backend.
    The work array is aligned to 32 bytes by `simd_array` in the AVX2 backend, so whether it streams depends on the
    allocation; in the benchmark it did. The upper edge of D61 is not explained by stores (neutral from 1,500,000).
*   **Revisit when:** lengths above 2,500,000 with several threads matter (phase 2 streaming), or `simd_array`
    gets 64-byte alignment.

D63: FourStep with one thread at 2^23 and 2^24
----------------------------------------------
*   **What:** a new complex FFT class, FourStep (algorithm 9, `src/otfft_algo_fourstep.cpp`), for 2^16 to 2^24 values
    without threads. N = M x R with M = 2^10 from 2^20: phase 1 gathers strips of 16 columns of stride R into a tile
    of 16 x M values (256 KB), transforms each row with OTFFT's serial plan of size M, multiplies by W_N^(r k1) and the
    scale, and writes 256-byte rows of the work array y; phase 2 transforms blocks of 4 contiguous rows of y (R values,
    128 or 256 KB at 2^23 and 2^24) in place with the serial plan of size R and interleaves them into x, one 64-byte
    line per row. The strided side of both phases moves whole cache lines; rows of y and lines of x are written with
    non-temporal stores when the array is 64-byte aligned. With one OpenMP thread the AVX2 and AVX-512 backends' table
    gives it to 2^23 and 2^24, also as the complex FFT inside the real FFT and the DCT of 2^24. It has `fwd0From`.
    Spec CFFT-19, CFFT-28. Supersedes D52 in part. The idea is the textbook four-step FFT (Bailey, 1990); no FFTW
    code.
*   **Why:** with one thread at 2^23 and 2^24 OTFFT was about 1.4 times FFTW's time (DIF16, iteration 37), and
    TwoPhase could not replace DIF16 because its power-of-two strided accesses meet in a few L2 sets on contiguous
    pages (D53). FourStep keeps the long FFTs on contiguous rows and the strided pass short. A/B with
    `benchmarks/ab.py`, Ryzen 9 3900X, one thread pinned, 20 processes per variant and state, master `25ce363`
    against the branch; ratio of the medians, fresh / resident, `--scatter` and `--contiguous`: complex 2^23
    0.666 / 0.641 and 0.751 / 0.735, 2^24 0.653 / 0.627 and 0.570 / 0.551; real 2^24 0.744 / 0.728 and 0.602 /
    0.585; DCT 2^24 0.843 / 0.837 and 0.594 / 0.586; every other row (2^22, real and DCT 2^23) "same" or, once,
    "unclear" (complex 2^22, code unchanged). Error at 2^23 and 2^24 7.0e-16 and 7.5e-16 (DIF16 1.1e-15 and 1.3e-15).
    Data: `docs/benchmarks.md`, "FourStep with one thread at 2^23 and 2^24 (D63)".
*   **Rejected:** TwoPhase with streamed stores at 2^23 and 2^24 (iteration 30: 1.35 times slower at 2^23 with
    contiguous pages).
*   **Limit:** one CPU (Ryzen 9 3900X, AVX2 backend); the AVX-512 backend gets the rule unmeasured, the SSE2 and AVX
    backends do not get it (their tables are unchanged). Lengths 2^16 to 2^22 are only tested, not measured. Plans
    with several threads keep TwoPhase. The real FFT of 2^24 is still about 1.13 times FFTW's (estimate from the
    iteration 37 snapshot, not measured against FFTW): its split pass (iteration 38).
*   **Revisit when:** another CPU is measured, a threaded FourStep is wanted for 2^23 and 2^24 with several threads,
    or the real FFT's split is folded into the last pass.

D64: AVX versions of the last pass of radix 3, 5 and 7 in the mixed radix code
-------------------------------------------------------------------------------
*   **What:** `fwdend3`, `fwdend5`, `fwdend7`, `invend3`, `invend5`, `invend7` and their OpenMP versions (`...p`)
    in `src/otfft_mixedradix.h` call a 256-bit version (`endPassY`, `endPassYp`) when `s` is even and the file is
    compiled with AVX (`OTFFT_MIXED_YMM`), as D28 did for the core passes: two values of `q` at once, the butterflies
    of `BflyY`, no twiddle factors. The SSE2 backend and an odd `s` are unchanged. Spec CFFT-14.
*   **Why:** D28 left the last pass scalar. A profile of complex 1,000 with one thread (8 x 5 x 5 x 5) put 25% of
    the time in `fwdend5`, of complex 3,000 15% in `fwdend3`; these lengths were 1.24 to 1.33 times FFTW's time
    (iteration 37). A/B with `benchmarks/ab.py`, Ryzen 9 3900X, 20 processes per variant and state, master `4fea1e3`
    against the branch, `--sizes smooth`; ratio of the medians, resident, `--scatter` (contiguous within 0.01):
    *   one thread: complex 480 0.891, 1,000 0.871, 3,000 0.926, 10,080 0.876, 100,000 0.914, 1,000,000 0.946;
        real 1,000 0.891, 3,000 0.942, 10,080 0.905, 100,000 0.932; DCT 1,000 0.922, 10,080 0.927, 100,000 0.945;
        real 480 (0.954), DCT 480, 3,000 and 1,000,000, real 1,000,000 "same" or "unclear"
    *   12 threads: complex 480 to 10,080 0.871 to 0.933, real 1,000 to 100,000 0.893 to 0.947, DCT 1,000, 10,080
        and 100,000 0.917 to 0.942; complex 100,000 and 1,000,000 (TwoPhaseMixed) "same"
    *   one row "slower": 12 threads, complex 100,000, fresh input, contiguous pages, 1.033. A re-check with 30
        processes per variant gave 1.004 / 0.992 (scatter) and 1.017 / 0.987 (contiguous), "same" or "unclear".
    Data: `docs/benchmarks.md`, "AVX last pass of radix 3, 5 and 7 (D64)".
*   **Limit:** one CPU (Ryzen 9 3900X, AVX2 backend); the AVX and AVX-512 backends get it unmeasured. Lengths without
    a factor 2 (odd `s`) still use the scalar passes, also in the core passes (D28).
*   **Revisit when:** odd lengths matter (two values of `q` would need a different pairing), or the radix-8 first
    pass (33% of complex 1,000) is looked at again (D29).

D65: The first pass of the mixed radix code: paired stores, and twiddle factors from the table below 2^14
--------------------------------------------------------------------------------------------------------
*   **What:** in the AVX first pass (`s` = 1) of radix 8 and 4 (`core8s1Y`, `core4s1Y` in `src/otfft_mixedradix.h`,
    D29) outputs k and k+1 of p and p+1 are paired with `catlo` / `cathi` into one 256-bit store each (8 or 4
    stores instead of 16 or 8 of 128 bits). Below N = 2^14 (`FIRST_PASS_TABLE_MAX`) radix 8 loads w4 to w7 from
    the table as well instead of computing them; the choice is a template parameter, made once per call. Spec
    CFFT-14. Supersedes D29 in part.
*   **Why:** after D64 the radix-8 first pass was 33% of complex 1,000 with one thread, about 0.8 ns per value
    against about 0.43 ns for a pass of the power-of-two code at 1,024, which stores whole lines and loads its
    twiddles. Probes (one thread, `probe.cpp`): paired stores alone 0.95 at 480 to 1,000, 0.98 at 100,000;
    all seven twiddles from the table 0.92 at 480, 0.96 at 1,000 and 3,000, neutral from 16,000 to 64,000,
    1.02 to 1.06 at 100,000. A/B with `benchmarks/ab.py`, Ryzen 9 3900X, 20 processes per variant and state,
    master `4c3e393` against the branch, `--sizes smooth`; ratio of the medians, resident, `--scatter` /
    `--contiguous`: one thread complex 480 0.882 / 0.890, 1,000 0.920 / 0.927, 3,000 0.935 / 0.941, 10,080
    0.947 / 0.950; real and DCT 0.95 to 1.00 ("same" or "unclear"); 12 threads complex 480 to 3,000 0.88 to 0.95; nothing
    slower. 12-thread real 1,000,000 came out 1.109 "unclear" (interval 0.994 to 1.143); a re-check with 30
    processes per variant gave 0.995 to 0.999 ("same"). Data: `docs/benchmarks.md`, "First pass of the mixed
    radix code (D65)".
*   **Rejected:** deciding the table per call inside the pass (a run-time flag): slower than both variants
    (complex 1,000 1.03, 1,000,000 1.04 against master).
*   **Limit:** one CPU (Ryzen 9 3900X, AVX2 backend); the AVX and AVX-512 backends get it unmeasured. The radix-4
    first pass keeps w1 to w3 from the table (it has no products). The threshold 2^14 is from probes at 10,080,
    16,000 and 20,160, not an A/B.
*   **Revisit when:** another CPU is measured, or the radix-2 first pass and odd `s` are vectorised.

D66: The real FFT's forward split takes two values of k at once
---------------------------------------------------------------
*   **What:** the split of `RFFT::fwd`, `fwd0` and `fwdu` (`src/otfft_algo.cpp`, D44) handles k and k+1 in one
    256-bit register (`splitPair`): z[k], z[k+1] and U[k], U[k+1] with one unaligned load each, z[N/2-k-1],
    z[N/2-k] with one load and a swap of the halves, and the four outputs y[k], y[N/2-k], y[N-k] and y[N/2+k]
    as four 256-bit stores (two of them swapped). Pairs run up to k + 1 < N/4, the rest one k at a time
    (`splitScalar`). The serial and the threaded loop are separate functions (`splitForward<SCALE, PARALLEL>`),
    and the pair loop is kept out of line (`OTFFT_NOINLINE`); below N = 64 (`SPLIT_PAIRS_MIN`) the forward
    functions call the scalar split directly. The inverse split is unchanged. Spec RFFT-13. Extends D44.
*   **Why:** a profile of the real FFT of 1,000 and 4,096 with one thread put about 28% of the time in the split
    (`RFFT::fwd0`), which handled one complex value per step with 128-bit loads and stores. OTFFT's real FFT took
    about 1.58 times its complex FFT of N/2, FFTW's about 1.41 times. A/B with `benchmarks/ab.py`, Ryzen 9 3900X,
    12 processes per variant and state, master `dbac944` against the branch, `--kinds real,dct --sizes
    pow2all,smooth`; ratio of the medians, resident, one thread `--scatter` / `--contiguous`:
    *   real 64 0.934 / 0.937, 256 0.905 / 0.905, 480 0.930 / 0.928, 1,000 0.933 / 0.928, 1,024 0.911 / 0.914,
        4,096 0.943 / 0.945, 10,080 and 16,384 0.96; DCT 256 0.927, 480 0.942, 512 0.939, 1,024 0.944, 2,048 to
        100,000 0.96 to 0.98 ("same"); from 2^18 up 0.97 to 1.00
    *   12 threads: the same picture, real 256 to 4,096 0.89 to 0.95
    *   rows "slower": the fresh input of N = 2 to 8, DCT 2 1.040 to 1.057 in all four runs, real 4 and 8 and
        DCT 4 1.03 to 1.04 in single runs, 0.6 to 0.7 ns of about 15 to 25 ns. Those N run the same scalar code as
        before; with resident input the same N came out 0.94 to 1.02, DCT 2 0.94 to 0.96 faster. Kept despite the
        3% limit of the keep rule: below 1 ns, with the sign depending on the input mode, this is code
        placement, not work.
    Data: `docs/benchmarks.md`, "The real FFT's split, two values of k at once (D66)".
*   **Rejected:** one loop with `#pragma omp parallel for if(PARALLEL)`: it opens a parallel region on the
    serial path too (real 1,000 1.17x slower in a probe). The pair loop inlined into the forward functions: a
    first A/B (stopped after 37 of 48 one-thread processes, not filed) showed real N = 2 to 16 1.18 to 1.25x and
    DCT up to 1.16x slower, although those N never reach the pairs.
*   **Limit:** one CPU (Ryzen 9 3900X, AVX2 backend); the AVX and AVX-512 backends get it unmeasured. 12
    processes per variant, so rows between 0.95 and 0.97 stay "unclear" or "same". Large N gain little (the
    split is limited by memory there, iteration 38).
*   **Revisit when:** the inverse split is looked at (it is still one k at a time), or the input copy of the
    real FFT below 2^20 (6 to 9% of real 1,000 and 4,096) is removed.
*   **Extended by D71:** the inverse functions take two values of k at once in their pre-split.

D67: The real FFT's inner FFT reads the input itself below 2^15
---------------------------------------------------------------
*   **What:** the serial DIF4, DIF8 and DIF16 classes (`fwdfftFrom` in `src/otfft_avxdif4.h`, `otfft_avxdif8.h`,
    `otfft_avxdif16.h`) and the mixed radix class (`fwdfftFrom` in `src/otfft_mixedradix.h`) implement
    `FFT_IF::fwd0From` below N = 2^14 (`FWD0_FROM_MAX` in `src/otfft_if.h`): their first pass, which only reads
    its input, reads the separate input instead of x; the rest is `fwd0`. They return false when the first pass
    would also be the last, from 2^14, and when the input is not aligned to the register width of the backend
    (`FWD0_FROM_ALIGN_MASK`: their loads are aligned). `RFFT::inner` (`src/otfft_algo.cpp`) calls `fwd0From`
    from N = 32 (`RFFT_FROM_MIN`); below it copies as before, in a helper kept out of line and away from GCC's
    interprocedural analysis (`noipa`). `otfft_bench` got `--max-n N`. Spec CFFT-29, RFFT-14. Extends D45.
*   **Why:** a profile of the real FFT of 1,000 and 4,096 with one thread put 6 to 9% of the time in the copy of
    the input into the output (`memmove`). A/B with `benchmarks/ab.py`, Ryzen 9 3900X, 20 processes per variant
    and state, master `660369e` against the branch, `--kinds real,dct --sizes pow2all,smooth --max-n 65536`;
    ratio of the medians, resident, one thread `--scatter` / `--contiguous`:
    *   real 32 0.907 / 0.911, 128 0.916, 256 0.925, 480 0.941, 512 0.934, 1,000 0.957, 1,024 0.949, 2,048 0.934,
        3,000 0.937, 4,096 0.871, 10,080 0.934 / 0.930, 16,384 0.888 / 0.885; DCT 32 to 4,096 and 10,080 0.94 to
        0.98, 16,384 0.852; real and DCT 64, 8,192 (DIT8), 32,768 and 65,536 unchanged
    *   12 threads: the same (all these lengths run serial classes)
    *   fresh input gains more at some lengths: real 128 0.83, DCT 8 and 16 0.81, DCT 32 and 128 0.86
    *   one row "slower": DCT 2, resident, 1.09 to 1.14 in all four runs (16.9 to 18.9 ns with one thread), while
        DCT 2 with fresh input came out 0.97 to 0.98 and real 2 0.85 to 0.88. DCT 2 runs the old copy path; kept
        despite the 3% limit of the keep rule, as code placement (as D66 at the same length).
    Data: `docs/benchmarks.md`, "The real FFT's inner FFT reads the input itself (D67)".
*   **Rejected:** `fwd0From` at every length: below N = 32 the call into it and its fallback made real 8 1.12 to
    1.14x and DCT 16 1.21x slower (first A/B). The copy below 32 inlined into `RFFT::inner`: GCC knows Nh < 16 there
    and turns the loop into `rep movsq`, whose start made real 2 to 16 1.33 to 1.49x slower (second A/B); kept out
    of line with `noinline` only, GCC still saw the range through the single caller. `fwd0From` from 2^14:
    probes put real 16,384 to 65,536 at 1.00 to 1.02 (the copy brings the input into the cache for the first pass).
*   **Limit:** one CPU (Ryzen 9 3900X, AVX2 backend); the AVX and AVX-512 backends get it unmeasured. DIT4 and DIT8
    (real 4, 16, 64 and 8,192 with the default table) read their input in their last pass and keep the copy. An
    input that is not aligned to the register width (a `std::vector`) keeps the copy. With clang and MSVC the copy
    helper is only `noinline`; its code there was not checked.
*   **Revisit when:** the DIT classes are looked at, or another compiler is measured at N = 2 to 16.

D68: The twiddle factor first in the multiply of the AVX radix-3, 5 and 7 core passes
-------------------------------------------------------------------------------------
*   **What:** `coreY` in `src/otfft_mixedradix.h` (D28), used by the serial and the OpenMP core passes of radix 3,
    5 and 7, multiplies `mulpz2(w[k], r[k])` instead of `mulpz2(r[k], w[k])`. `mulpz2` duplicates the real and the
    imaginary part of its first operand; w[k] is the same for every q of the inner loop, so those two shuffles
    leave the loop, and one shuffle of the data remains (4 fewer per radix-5 butterfly). Every other 256-bit
    multiply of the mixed radix code already had the twiddle factor first. With FMA the other product of the
    two is the rounded one, so the result changes in the last bits, not in accuracy. Spec CFFT-14. Extends D28.
*   **Why:** a profile of complex 3,000 (8 x 5 x 5 x 5 x 3) with one thread put 66% of the time in the three
    radix-5 core passes, about 0.5 ns per value each; complex 3,000 was about 1.12 times FFTW's time (D65's
    estimate). A/B with `benchmarks/ab.py`, Ryzen 9 3900X, 20 processes per variant and state, master `9bce26d`
    against the branch, `--kinds complex,real,dct --sizes smooth`; ratio of the medians, resident, one thread
    `--scatter` / `--contiguous`:
    *   complex 480 0.958 / 0.958, 1,000 0.936 / 0.932, 3,000 0.915 / 0.916, 10,080 0.928 / 0.928, 100,000
        0.915 / 0.919, 1,000,000 0.976 / 0.989 (TwoPhaseMixed, D61)
    *   real 1,000 to 100,000 0.94 to 0.95, 480 0.968; DCT 100,000 0.946, 480 to 10,080 0.96 to 0.99
    *   12 threads: complex 480 to 10,080 0.92 to 0.96, real and DCT 0.93 to 0.98; complex 100,000 and the
        lengths of 1,000,000 (TwoPhaseMixed) 0.99 to 1.02, "same" or "unclear"
    *   nothing slower; the mutation of the line (a conjugated twiddle) failed 812 checks of the four
        `TestAvxPasses*` tests
    Data: `docs/benchmarks.md`, "The twiddle factor first in the radix-3, 5 and 7 passes (D68)".
*   **Limit:** one CPU (Ryzen 9 3900X, AVX2 backend); the AVX and AVX-512 backends get it unmeasured. The scalar
    passes (odd s, SSE2) are unchanged.
*   **Revisit when:** the radix-5 butterfly itself is looked at (its `jxpz2` could fold into the sine constants).

D69: The AVX-512 backend is compiled with `-mprefer-vector-width=256`
---------------------------------------------------------------------
*   **What:** `AVX512_FLAGS` in `CMakeLists.txt` (GCC and Clang) gets `-mprefer-vector-width=256`. The
    tests that call the AVX-512 classes directly (`otfft_fwd0from_test.cpp`, `otfft_twophase_test.cpp`,
    `otfft_twophasemixed_test.cpp`) run them only if the CPU has AVX512F, AVX512DQ, AVX512VL, AVX2 and FMA
    (`OTFFT::test::runsAvx512`); they ran them unconditionally before, and the CI job passed or failed with the
    CPU of the runner it got. Spec BLD-10.
*   **Why:** on a CPU without AVX-512 (the GitHub Ubuntu runners, a Core Ultra 7 268V) `otfft.test` died with SIGILL
    in `TestPowerOfTwoOneThread` at 2^20, in `std::vector<OTFFT::complex_t>::_M_default_append` called from
    `OTFFT_AVX2::OTFFT_TwoPhase::FFT0::setup2`. That instantiation has the same mangled name in every backend
    (`OTFFT::complex_t` is shared); the AVX-512 object file's copy used `vmovupd %zmm0` (GCC 15 prefers 512-bit
    vectors with `-mavx512f`), and the linker kept that copy for all backends. With 256-bit vectors the copy is
    harmless on AVX2 hardware. The CI job AVX-512 backend failed from PR #93 on.
*   **Limit:** it relies on the compiler not using EVEX-only instructions in shared instantiations: 256-bit EVEX
    code with `-mavx512vl` can still use `vmovdqu64` and registers above ymm15 in principle. Not seen; the proper
    fix is internal linkage for the shared template instantiations, or a separate library per backend.
*   **Revisit when:** a SIGILL on a CPU without AVX-512 shows up again in a non-AVX-512 backend.
*   **Note (D95):** the flag limits only what the compiler vectorizes itself. The kernels' 512-bit intrinsics stay 512-bit
    with it.

D70: No 256-bit variable of the function inside the OpenMP loop of the real FFT split
-------------------------------------------------------------------------------------
*   **What:** in `splitForward` (`src/otfft_algo.cpp`, D66) the parallel loop makes the broadcast scale vector
    itself (`cmplx2(scale, scale, scale, scale)`) instead of using the variable `sc` of the function. The
    values are the same; the serial loop is unchanged.
*   **Why:** with D66 `cl.exe` of MSVC crashed with a stack overflow (0xC00000FD, 5 s) compiling
    `otfft_algo.cpp`, in the AVX2 backend of VS 2022 and the same file on the VS 2026 runners, where it showed up as
    `D8040` after 20 to 40 minutes. The MSVC CI job on master failed from PR #93 (D66) on. Found by compiling that
    file alone with the sources of #92 (fine) and of master (crash), then by cutting down the code: without
    the `#pragma omp parallel for` it compiles; with the pragma in a function that is not a template it still
    crashes; with the vector made inside the loop it compiles with the AVX2, AVX and SSE2 backends.
*   **Limit:** found with VS 2022 BuildTools here; the VS 2026 runner was not run with the change before the PR.
*   **Revisit when:** a newer MSVC no longer needs it.

D71: The inverse real FFT's pre-split and copy take two values at once
-----------------------------------------------------------------------
*   **What:** `RFFT::inv`, `inv0`, `invu` and `invn` (`src/otfft_algo.cpp`) compute the values z[k] = x[N/2 + k]
    for the complex FFT of N/2 from x[k] and x[N/2 - k] two at a time from N = 64, k and k+1 in one 256-bit
    register (`invSplitPair`, the mirrored pair from one load swapped, as in D66); with N/2 odd the last k alone.
    Pair k reads x[N/2-k-1], x[N/2-k] and writes x[N/2+k], x[N/2+k+1], so the only value read that is also
    written is x[N/2] = z[0], by the pair k = 0, which reads it first; the pairs are independent, also with
    threads. The copy of the result into `y` takes two values at once too (`copyOutput`). Both loops are out of
    line (`splitInverse`, `copyOutput`), serial below OMP_THRESHOLD and threaded from it as before; the threaded
    pair loop makes its scale vector inside the loop, for MSVC (D70). Below N = 64
    the scalar code stays, and its copy is a separate function with `noipa` (`copyOutputSmall`): inline, with
    N < 64 known, GCC made it a `rep movsq`, 3 to 6 ns slower at N = 2 to 32 (the same as D67's input copy). The
    arithmetic is that of the scalar code, operation by operation. The DCT's `inv` and `invn` run these
    functions. Spec RFFT-15. Extends D66.
*   **Why:** after D66 the inverse still took one k at a time. `otfft_bench` times only the forward functions,
    so the decision rests on a probe A/B: `probe2.cpp` (best time of a process, 0.2 s, of `invn` of the real FFT
    and of the DCT), master `2533b64` against the branch, 10 alternating processes per variant, one thread pinned
    to a core and 12 threads not pinned, Ryzen 9 3900X; ratio of the medians new / master:
    *   real 64 to 4,096: 0.82 to 0.88 with one thread, 0.81 to 0.88 with 12; 10,080 and 16,384 0.91 to 0.93;
        65,536 and 262,144 0.93 (one thread), 0.97 (12)
    *   DCT 64 to 4,096: 0.89 to 0.92 (one thread), 0.88 to 0.93 (12); 10,080 and 16,384 0.93 to 0.94; 65,536
        and 262,144 0.96 to 0.98
    *   N = 8 and 2^20: 0.98 to 1.02; no median above 1.015
    *   the forward real FFT of 1,000 (unchanged code) 1.01 in the first probe
    The new test with the swap of the pair left out failed 48 of its 160 checks (every N from 64), with the last
    k skipped 16 (N = 66, 70, 98, 1,002).
    Data: `docs/benchmarks.md`, "The inverse real FFT's pre-split, two values at once (D71)".
*   **Limit:** one CPU (Ryzen 9 3900X, AVX2 backend), probe processes instead of `benchmarks/ab.py` and
    `otfft_bench`, which have no inverse; no page-layout states. The AVX and AVX-512 backends get it unmeasured.
*   **Revisit when:** `otfft_bench` times the inverse functions; or the copy of the result into `y` is folded
    into the last pass of the complex FFT, as D67 did for the forward input.
D72: DIF8 at 2^15 with several threads (AVX2, AVX-512)
------------------------------------------------------
*   **What:** with more than one OpenMP thread the AVX2 and AVX-512 backends give the complex FFT of 2^15 DIF8
    (`selectAlgorithm` in `src/otfft_algo.cpp`), also as the inner FFT of the real FFT of 2^16; the threaded table
    (upstream) has DIT8 there. DIF8 runs on one thread at 2^15 (its OMP_THRESHOLD is 2^16), so with any thread
    count the plan is the one of the serial table. A tuning file still wins. The SSE2 and AVX backends keep the
    table. Spec CFFT-8.
*   **Why:** the gap snapshot after D63 to D71 put complex 32,768 with 12 threads at 2.66 times FFTW (resident),
    with OTFFT slower than its own one-thread plan (169 against 113 us). A probe (`probe.cpp`, tuning files, Ryzen
    9 3900X, AVX2) at 2^15: DIT8 160 to 168 us with 2 to 24 threads and 165 us with one, DIF8 80 to 89 us, DIF4 91
    to 101, SixStep 128 to 169. From 2^16 to 2^19 TwoPhase is already the fastest (130 to 1,257 us against 203 to
    2,843 for the next). DIT8's time depends on where the array lies: over 64 input offsets of 64 bytes within a
    page, one thread, DIT8 took 86 to 101 us at 63 of them and 164 us at one (64 bytes past a page start, which
    is where `otfft_bench` and a 64-byte aligned `_mm_malloc` put it); DIF8 73 to 94 us at all 64, mean 78
    against 91. A/B with `benchmarks/ab.py`, master `2350449` against the branch, 20 processes per variant and
    state, `--states scatter,contiguous`, `--kinds complex,real,dct --sizes pow2all --min-n 16384 --max-n 131072
    --input fresh,resident`; ratio of the medians new / master:
    *   12 threads: complex 32,768 0.518 to 0.547, real 65,536 0.605 to 0.639
    *   4 threads: complex 32,768 0.525 to 0.546, real 65,536 0.611 to 0.636
    *   every other length and kind "same" or "unclear", medians 0.987 to 1.028, no "slower"
    The DCT of 65,536 (its real FFT of 65,536 gets DIF8 too) is unchanged: in the DCT the arrays lie where DIT8
    was fast already. The new test with the rule switched off failed its 10 threaded checks.
    Data: `docs/benchmarks.md`, "DIF8 at 2^15 with several threads (D72)".
*   **Limit:** one CPU (Ryzen 9 3900X, AVX2 backend). The AVX-512 backend gets it unmeasured; SSE2 and AVX not
    measured, so unchanged. DIT8's slow placement was not explained (its work buffer against the input is the
    likely cause, not checked); the serial table has DIT8 at 2^12, not looked at.
*   **Revisit when:** the threaded table is tuned again (`tools/ffttune`), or DIT8's slow placement is understood.
D73: DIF16 and DIT16 instantiate only the lengths that reach each dispatcher
------------------------------------------------------------------------------
*   **What:** the `omp` dispatchers (`otfft_avxdif16omp.h`, `otfft_avxdit16omp.h`) have cases for 2^15 to 2^17
    (DIT16: 2^14 to 2^17) and the `exp` dispatchers (`otfft_avxdif16exp.h`, `otfft_avxdit16exp.h`) for 2^18 to 2^24.
    Before, each of them had a case for every length from 2^1 to 2^24. `static_assert`s in
    `otfft_algo_dif16.cpp` and `otfft_algo_dit16.cpp` fail the build if `EXP_THRESHOLD` is not 2^18 or `OMP_THRESHOLD`
    is below the first omp case. No result changes: the removed cases could not be reached.
*   **Why:** the MSVC job on master took 95 minutes (run 49330862908). Compiled one at a time (VS 2026, SSE2 backend),
    `otfft_algo_dif16.cpp` and `otfft_algo_dit16.cpp` needed 563 s and 486 s of wall time and 2,201 s and 1,897 s of
    CPU time, 86% of the CPU time of all the algorithm files of that backend. `cl /Bt+ /d2cgsummary`: 1.5 s in the
    front end, 543 s in the code generator, 1,678 functions, the slowest `OTFFT_AVXDIF16exp::fwdcore<N,16>` and
    `invcore<N,16>` at about 25 s each (36,000 instructions) for lengths that never reach them.
*   **Result:** `dif16` 1,282 s and `dit16` 1,056 s of CPU time (336 s and 277 s of wall time), 42% and 44% less.
    Tried and not kept: splitting the member functions of each file over three translation units (each part took
    545 s, the shared kernels were generated again in every part), and cutting the cases of the serial switches from
    2^15 (DIT16: 2^14) up, which are reachable only with `DO_SINGLE_THREAD` (A/B, idle machine, `dif16`, two rounds:
    1,258 s against 1,310 to 1,320 s of CPU time, 4 to 5%, not worth the `#ifdef`s). The 95-minute CI job is the
    check: the runner was not run with the change before merging.
*   **Limit:** only SSE2 was timed, on one machine with VS 2026; AVX and AVX2 were not. Tests:
    `TestRadix16LowLengthsOneThread` and `TestRadix16LowLengthsFourThreads` (`otfft_exp_test.cpp`, 2^1 to 2^17 for DIF16
    and DIT16 on SSE2, AVX and AVX2); with the case for 2^16 removed from the DIF16 omp dispatcher, two test cases
    failed (36 checks).
*   **Revisit when:** a threshold changes (the `static_assert`s say so), or the MSVC job is slow again: DIF8 and DIT8
    (about 80 s each) have the same all-lengths dispatchers.

D74: DIF8 and DIT8 instantiate only the lengths that reach each dispatcher
-----------------------------------------------------------------------------
*   **What:** as D73 for the radix-8 classes: the `omp` dispatchers (`otfft_avxdif8omp.h`, `otfft_avxdit8omp.h`) have
    cases for 2^16 and 2^17 (`OMP_THRESHOLD` 2^16, `EXP_THRESHOLD` 2^18), the `exp` dispatchers
    (`otfft_avxdif8exp.h`, `otfft_avxdit8exp.h`) for 2^18 to 2^24, where each had a case for every length from 2^1.
    `static_assert`s in `otfft_algo_dif8.cpp` and `otfft_algo_dit8.cpp` fail the build if `EXP_THRESHOLD` is not
    2^18 or `OMP_THRESHOLD` is below 2^16. No result changes. The `fwdend` structs that the radix-16 headers take
    from `OTFFT_AVXDIF8omp` and `OTFFT_AVXDIT8omp` are not dispatchers and stay.
*   **Why:** D73 left them: after it the MSVC job took 43 minutes (run 49479483296, against 67 to 96 before), and
    these two files were the next largest of the SSE2 backend, about 80 s of wall time each.
*   **Result:** VS 2026, SSE2 backend, each file compiled alone, master against branch, two rounds on an idle machine:
    `dif8` 322 and 329 s of CPU time (85 and 86 s of wall time) against 171 and 186 s (46 and 50 s); `dit8` 304 and
    313 s (80 and 83 s) against 163 and 171 s (44 and 46 s): 46% less CPU time. The serial switches were not cut
    (D73: 4 to 5% for DIF16, not worth the `#ifdef`s).
*   **Limit:** only SSE2 was timed, on one machine with VS 2026; AVX and AVX2 were not. Tests:
    `TestRadix8LowLengthsOneThread` and `TestRadix8LowLengthsFourThreads` (`otfft_exp_test.cpp`, 2^1 to 2^17 for DIF8
    and DIT8 on SSE2, AVX and AVX2; 2^18 to 2^21 by the existing exp tests); with the case for 2^17 removed from the
    DIT8 omp dispatcher two test cases failed (36 checks). The effect on the CI job was not measured before merging.
*   **Revisit when:** a threshold changes (the `static_assert`s say so), or the MSVC job is slow again.

D75: SSE2 radix-16 exp stages take n and s at run time
-----------------------------------------------------------------------------
*   **What:** on the SSE2 backend (`USE_SSE2`) the generic stages of the radix-16 exp kernels (`s` of 16 and more) of
    DIF16 and DIT16, forward and inverse, run through `fwdcore_rt` and `invcore_rt` (`otfft_avxdif16exp.h`,
    `otfft_avxdit16exp.h`): the body of `fwdcore<n,s>` and `invcore<n,s>` with `n` and `s` as members and the offsets
    computed at run time from the same expressions. `fwdcore_sel` and `invcore_sel` pick the kernel; `s == 1` keeps the
    compile-time `fwdcore<N,1>` and `invcore<N,1>`. AVX, AVX2 and AVX-512 are unchanged. No result changes
    (the expressions are the same, in the same order).
*   **Why:** after D73 and D74 the SSE2 `otfft_algo_dif16.cpp` and `otfft_algo_dit16.cpp` were still 1,303 s and
    1,062 s of CPU time, 85% of the SSE2 backend. The 64 exp stage instantiations (32 per direction, per class) are
    about 36,000 instructions each and made up most of that; a profile of the 20 slowest functions showed them.
*   **Result:** VS 2026, SSE2 backend, each file alone, one run on an idle machine: `dif16` 117 s of CPU time (42 s wall)
    against 1,303 s (341 s); `dit16` 115 s (40 s) against 1,062 s (277 s). Run time, GCC 15 in WSL, `otfft_bench`
    complex, one thread, DIF16 and DIT16 forced by a tuning file at 2^18, 2^20 and 2^22 (4 runs each): within about
    +-3%, in both directions.
*   **Limit:** the run-time cost was measured with GCC on one CPU, not with MSVC. Only SSE2 was changed. The CI job
    time was not measured before merging. Tests: `TestSse2RuntimeKernelsLargeOneThread` and `...FourThreads`
    (`otfft_exp_test.cpp`, 2^22 and 2^23; 2^18 to 2^21 are in the existing exp tests); a change of the inverse DIT16
    theta by 0.5% fails them (a change of 1 in N does not: below the tolerance).
*   **Revisit when:** a run-time loss shows on MSVC, or the same is wanted for AVX (there the compile time is
    about 330 s per file and not the limit).

D76: AVX and AVX2 DIF16 take n and s at run time too
-----------------------------------------------------------------------------
*   **What:** the run-time kernels of D75 (`fwdcore_rt`, `invcore_rt`, `fwdcore_sel`, `invcore_sel`) are used by DIF16 on
    the AVX and AVX2 backends as well as SSE2; `otfft_avxdif16exp.h` selects them with `OTFFT_DIF16_RT_EXP`, set for
    `USE_SSE2`, `USE_AVX` and `USE_AVX2`. DIT16 stays as in D75 (SSE2 only) and AVX-512 keeps the compile-time kernels.
    No result changes.
*   **Why:** D75 left AVX and AVX2 `dif16` at 328 s and 350 s of CPU time, the largest files after the SSE2 ones.
*   **Result:** VS 2026, each file alone, one run on an idle machine: AVX `dif16` 24 s of CPU time (12 s wall) against
    328 s; AVX2 24 s (12 s) against 350 s. Run time, GCC 15 in WSL, `otfft_bench` complex, one thread, DIF16 forced by a
    tuning file at 2^18, 2^20 and 2^22 (3 runs each): AVX about 3 to 5% slower, AVX2 within the noise.
*   **Limit:** the run-time cost was measured with GCC on one CPU, not with MSVC, and the AVX loss is real but small.
    The CI job time was not measured before merging. Tests: `TestAvxRuntimeDif16LargeOneThread` and `...FourThreads`
    (`otfft_exp_test.cpp`, AVX and AVX2 at 2^22 and 2^23; 2^18 to 2^21 are in the existing exp tests).
*   **Revisit when:** the AVX loss matters (keep AVX2 only by dropping `USE_AVX` from the macro), or DIT16 is wanted
    the same way (about 385 s and 437 s for AVX and AVX2).

D77: AVX and AVX2 DIT16 take n and s at run time too
-----------------------------------------------------------------------------
*   **What:** as D76 for DIT16: `otfft_avxdit16exp.h` uses `fwdcore_rt`, `invcore_rt` and the `*core_sel` selectors when
    `OTFFT_DIT16_RT_EXP` is set, for `USE_SSE2`, `USE_AVX` and `USE_AVX2`. AVX-512 keeps the compile-time kernels.
    No result changes.
*   **Why:** after D76 AVX and AVX2 `dit16` were the largest files left of those two backends, 385 s and 437 s of CPU
    time.
*   **Result:** VS 2026, each file alone, one run on an idle machine: AVX `dit16` 24 s of CPU time (12 s wall) against
    385 s; AVX2 28 s (14 s) against 437 s. Run time, GCC 15 in WSL, `otfft_bench` complex, one thread, DIT16 forced by a
    tuning file at 2^18, 2^20 and 2^22 (3 runs each): no difference beyond the noise on AVX or AVX2.
*   **Limit:** the run-time cost was measured with GCC on one CPU, not with MSVC. The CI job time was not measured
    before merging. Tests: `TestAvxRuntimeDit16LargeOneThread` and `...FourThreads` (`otfft_exp_test.cpp`, AVX and
    AVX2 at 2^22 and 2^23; 2^18 to 2^21 are in the existing exp tests). No mutation check was done for the AVX path.
*   **Revisit when:** a run-time loss shows on MSVC.

D78: DIF8 and DIT8 take n and s at run time on SSE2, AVX and AVX2
-----------------------------------------------------------------------------
*   **What:** as D75 to D77 for the radix-8 classes: the generic exp stages (`s` of 8 and more) of DIF8 and DIT8, forward
    and inverse, run through `fwdcore_rt` and `invcore_rt` (`otfft_avxdif8exp.h`, `otfft_avxdit8exp.h`), selected by
    `fwdcore_sel` and `invcore_sel` when `OTFFT_DIF8_RT_EXP` or `OTFFT_DIT8_RT_EXP` is set, for `USE_SSE2`, `USE_AVX`
    and `USE_AVX2`. `s == 1` keeps the compile-time kernel; AVX-512 keeps the compile-time kernels. No result changes.
*   **Why:** after D77 these were the largest files left (SSE2 171 s and 155 s of CPU time). A profile with
    `/d2cgsummary` showed 2,000 functions per file, the 20 slowest all exp cores (about 2 s and 7,200 instructions
    each), 44 `fwdcore` and 44 `invcore` per file.
*   **Result:** VS 2026, each file alone, one run on an idle machine, CPU time (wall) before and after: SSE2 `dif8`
    171 s (46 s) to 41 s (14 s), `dit8` 155 s (44 s) to 35 s (12 s); AVX and AVX2, `dif8` and `dit8`, about 35 s to 11 s
    (6 s wall) each. Run time, GCC 15 in WSL, `otfft_bench` complex, one thread, DIF8 and DIT8 forced by a tuning file
    at 2^18, 2^20 and 2^22 on each of the three backends (3 runs each, best of each): between -10% and +3%, mixed in
    sign; DIT8 mostly faster.
*   **Limit:** the run-time cost was measured with GCC on one CPU, not with MSVC. The CI job time was not measured
    before merging. Tests: `TestRadix8LargeOneThread` and `...FourThreads` (`otfft_exp_test.cpp`, DIF8 and DIT8 on the
    three backends at 2^22 and 2^23; 2^18 to 2^21 are in the existing exp tests). No mutation check was done.
*   **Revisit when:** a run-time loss shows on MSVC.

D79: a C interface of our own, over the factory
-----------------------------------------------------------------------------
*   **What:** `c_api/otfft_c.h` and `otfft_c.cpp` give a C ABI for the complex FFT and the real FFT (spec
    `capi.md`), built as the optional target `otfft_c` (`-DOTFFT_BUILD_C_API=ON`, shared by default, static with
    `-DOTFFT_C_SHARED=OFF`). Opaque plan handles, status codes instead of exceptions, interleaved `double`
    data, 64-byte aligned buffers (`otfft_c_alloc`), the six scale variants as six functions, the backend a
    plan really uses, an ABI version number that is 1 and changes only on a break. The real plan keeps the
    library's N-bin output (RFFT-1). The library exports exactly the functions of the header
    (`__declspec(dllexport)`, a GNU version script, a macOS export list). The wrapper finds the backend by
    asking the factory for an empty plan of each backend, so the C++ library did not change.
*   **Why:** otfft-rs wants to benchmark against OTFFT from a desktop program and needs a stable C ABI
    (issue #111). This is the user D27 waited for ("reopen when a user needs a C interface"). Supersedes the
    C part of D27; the Fortran interface and the upstream benchmark programs stay out.
*   **Rejected:** upstream's `C99/otfft_c.h` (wraps classes the fork keeps internal, D27); one function with a
    scale argument (the issue and the C++ class name the six); `fwdn` and `inv0` (repeat `fwd` and `inv`);
    N/2+1 bins for the real plan (the library writes N, a mirror of the lower half; a copy of N/2+1 would cost
    time and memory for a benchmark; the header says N); the DCT and Bluestein plans (not needed first); a
    thread count per plan in ABI 1 (the issue says optional; added later, D84); a C interface always on (it makes the static libraries position
    independent, and the CI jobs do not need it).
*   **Limit:** built and tested with GCC 15.2 on Linux and MSVC on Windows; not with clang-cl, macOS or
    AVX-512 (no AVX-512 CPU used). The CI jobs do not build it. `otfft_c_version()` reports the version of
    `version_info/MajorVersion.h` (11.4), which the fork did not change (D26).
*   **Revisit when:** the ABI has to break, a thread count or the DCT is wanted, or the CI should build it.

D80: release assets are the shared C library, per platform, with a manifest
-----------------------------------------------------------------------------
*   **What:** `.github/workflows/release.yml` builds `otfft_c` (D79) for Windows x86-64 (MSVC) and Linux x86-64
    (GCC), runs the whole test suite on each, and only then publishes a release with the libraries, the debug
    symbols as a separate asset, `LICENSE.txt` (from `NOTICE`: the notices of OK Ojisan and of DEWETRON), a
    `manifest.json` and `SHA256SUMS`. The manifest names the OS, architecture, versions, backends, compiler,
    commit, checksum and run-time dependencies of every file, so `tools/release/otfft_fetch.py` (and any
    other client) picks the file from the manifest alone. Asset names carry the target
    (`libotfft_c-linux-x86_64.so`) so that more architectures fit in one flat release; `install_name` says what to
    save it as. The tools are Python with the standard library only.
*   **Why:** issue #112: the pre-release `v11.5.0-bench1` ships static C++ libraries, which a program in another
    language cannot load. Windows uses MSVC, not clang-cl: the OpenMP runtime of clang-cl (`libomp.dll`) would
    have to be shipped with its own licence, while MSVC's `vcomp140.dll` comes with the Visual C++
    Redistributable; the C ABI makes the compiler of no concern to the caller. The publish job creates the
    release as a draft and publishes it when all files are up, so no one sees half a release.
*   **Rejected:** a static OpenMP and C++ runtime in the library (not tried; changes the build for every user);
    macOS in the first version (no macOS build in CI so far, `find_package(OpenMP)` needs a libomp that Apple's
    compiler does not bring, and the export list `otfft_c.exp` is untested: a job nobody has run should not
    be the one that blocks a release); AArch64 (no NEON backend, R2.2: the code does not build there);
    one zip per platform (the issue wants the 101 MB of the pre-release avoided and files named in the manifest);
    parsing names in the client (the issue forbids it).
*   **Limit:** the workflow was not run on GitHub before merging; the tools were run on Windows and Linux.
    The libraries need the OpenMP runtime on the target machine (`requires` in the manifest). The licence
    text `NOTICE` was assembled from the notices in the source headers, and should be read by someone who knows
    the history of the fork. Debug symbols exist only for Windows (the Linux build has none).
*   **Revisit when:** the ARM64 backend exists (add Linux AArch64 and macOS arm64, then macOS universal), a client
    needs a static runtime, or the licence text is corrected.

D81: macOS builds use Homebrew's libomp, and one architecture per build
-----------------------------------------------------------------------
*   **What:** `cmake/OtfftTargetArch.cmake` asks the compiler which architecture it builds for;
    `CMakeLists.txt` stops for a target that is not x86, and for several `CMAKE_OSX_ARCHITECTURES`.
    `cmake/AppleOpenMP.cmake` finds `libomp` (Homebrew's, or `OpenMP_ROOT`) for Apple's compiler and sets the
    variables `find_package(OpenMP)` reads, unless they are given; on macOS `otfft` links the runtime publicly.
    `--enable-new-dtags` is no longer passed to Apple's linker, and no `-msse` flags are passed for ARM64.
    Roadmap R2.2, spec BLD-14, BLD-15.
*   **Why:** nothing configured on a Mac: `find_package(OpenMP)` does not look in Homebrew's directory, and
    Apple's clang does not link a runtime by itself. On an ARM64 Mac the x86 backends were then switched on and
    every file failed with an unsupported option. This is the part of R2.2 that does not need the NEON code.
*   **Rejected:** `CMAKE_SYSTEM_PROCESSOR` (names the build machine when another target is selected); making
    OpenMP optional on macOS (a second, single-threaded configuration to test); universal builds in one step
    (the backends need different flags per architecture; `lipo` joins two builds); downloading `libomp`.
*   **Limit:** cross-built for x86-64 on an Apple M4 (Apple clang 21) against a stub of the x86-64 `libomp`, so
    that build links but was not run. The ARM64 half was checked with a prototype of the NEON code that is not
    in the repository: the test suite passes with these build files. MacPorts is found only through
    `OpenMP_ROOT`. The library depends on the absolute path of Homebrew's `libomp`, which a release must change.
    Linux and Windows were not rebuilt locally; CI builds them.
*   **Revisit when:** the NEON backend exists (the stop for ARM64 goes), or a macOS release is made.

D82: a NEON backend from the 128-bit helpers, the only backend on ARM64
-----------------------------------------------------------------------
*   **What:** `src/otfft_misc.h` has a NEON version of the 128-bit helpers (`xmm`); the 256-bit and wider ones are
    the existing emulation, two halves each. The algorithm code is shared with the other backends
    (`OTFFT_NAMESPACE=OTFFT_NEON`, `src/otfft_neon.h`). `OPTIMIZED_FFT_NEON` exists only on ARM64, where `AUTO` means
    the same; the CPUID code is not compiled there. The complex multiply uses FCMA when the compiler's target has it.
    Non-temporal stores go through `streampz` and `streamfence`; without SSE2 `HAS_STREAM_STORES` is false and the
    callers take their plain path. The tuning file accepts `neon`. ARM64 is accepted on macOS only.
    Roadmap R2.2, spec FAC-16, BLD-16, CFFT-30.
*   **Why:** the kernels already use only these helpers, and the emulated 256-bit type keeps two values in flight,
    which suits a CPU with several 128-bit units. In a prototype on an Apple M4 (ffttune, one thread, the best algorithm
    per length, 2^4 to 2^22, one short run) NEON took 0.60 to 0.84 of the time of the scalar helpers, and FCMA
    0.80 to 1.00 of the time of NEON without it.
*   **Rejected:** a translation header (sse2neon, SIMDe: a dependency, and it cannot use FCMA for our complex
    multiply); separate NEON and FCMA backends (every Mac with ARM64 has FCMA); leaving ARM64 to the scalar helpers;
    `stnp` as a non-temporal store (only a hint, not measured); turning on the AVX2 backend's algorithm rules
    (TwoPhase and others) unmeasured.
*   **Limit:** one CPU (Apple M4), Apple clang 21 and GCC 15. The algorithm tables, the thread thresholds and the
    buffer distance of D31 come from x86 CPUs; the prototype run suggests that DIF4 and DIT4 are 1.3x to 1.7x
    faster than the table's choice from 2^17 with one thread. Linux AArch64 was not tried: FCMA is not certain there,
    and a build with it would fault on older CPUs. The C interface stops in `cmake` on ARM64.
*   **Revisit when:** the tables are tuned for Apple CPUs, or Linux AArch64 is added.

D83: the NEON backend has its own algorithm tables and buffer distance
----------------------------------------------------------------------
*   **Superseded in part by D92 and D94:** the two tables for several threads (D92) and the TwoPhaseMixed rule (D94); the table for
    one thread and the buffer distance stay.
*   **What:** with the NEON backend `selectAlgorithm` uses three tables of its own: one thread, 2 to 5 threads, 6 or more.
    `useTwoPhaseMixed` has a NEON rule (2 threads: 60,000 up to 2^19; 3 to 5: from 30,000 without 2^19 to 1,000,000;
    6 or more: from 49,152; never with one thread). The work buffer is 9920 bytes from the input modulo 16384, and the
    plan allocates 16 KB for it instead of 4 KB. The other backends are unchanged. Roadmap R1.8, R2.2, spec CFFT-16,
    CFFT-30, CFFT-31. Replaces D82's use of the SSE2 backend's tables.
*   **Why:** on an Apple M4 the x86 tables were up to 1.9x from the fastest class with one thread and D31's distance up
    to 1.34x from the best. The complex FFT now takes 0.75 to 0.82 of the time (geometric mean over 22 lengths, per
    thread count), the real FFT 0.79 to 0.88, the DCT 0.87 to 0.92 (`docs/benchmarks.md`, "Algorithm tables of the NEON
    backend"). Apple CPUs have 16 KB pages, which fits a distance that counts modulo 16 KB; the cause was not examined.
*   **Rejected:** one threaded table (the best class at 2^15, 2^16 and from 2^20 depends on the thread count); a table per
    thread count (at most 1.13x to gain, measured on one CPU); TwoPhase and FourStep with one thread (1.6 to 2.4 times
    as long); 5824 bytes (1.22x from the best at 2^17 with 10 threads); limiting the threads to the performance cores
    inside the library (the caller sets the thread count; the README says what to set).
*   **Limit:** one CPU. 5 threads were not measured, nor Apple CPUs with more performance cores, where the boundary of 6
    threads may be wrong. The `OMP_THRESHOLD` values of the classes are still the x86 ones. Bluestein of 100,000 with 2
    threads is 1.08x slower. The real FFT and the DCT of 2^17 with one thread vary by 1.3x between processes before
    and after, and may be slower more often with the new distance. Not compared with FFTW.
*   **Revisit when:** another Apple CPU is measured, the thresholds are tuned, or Linux AArch64 is added (page size).

D84: the thread count of a C plan is set around its calls
-----------------------------------------------------------------------------
*   **What:** `otfft_c_complex_create_threads` and `otfft_c_real_create_threads` (CAPI-9) give a plan its own thread
    count. The wrapper sets OpenMP's `nthreads` for the calling thread (`omp_set_num_threads`) while the plan is
    made and during every transform, and restores the caller's value afterwards (`ThreadScope` in
    `c_api/otfft_c.cpp`). The C++ library did not change. The count 0 means "as before", so `create` is
    `create_threads(..., 0, ...)`.
*   **Why:** issue #113: a benchmark program needs one and N threads per run without changing the process
    environment. The library reads `omp_get_max_threads()` when a plan is made (the algorithm table, the number of
    TwoPhase buffers) and in the transforms (at most the buffers, at most what the user allows now), and the plain
    `omp parallel for` loops follow the same setting, so setting it for the duration of each call gives a plan one
    count at plan time and at call time. The setting belongs to the calling thread, so plans on different threads
    do not disturb each other, and the caller's own OpenMP code sees its value unchanged.
*   **Rejected:** a thread argument in the C++ classes (changes `inc/otfft.h` and every algorithm class: a large
    change for one caller); a process-wide `otfft_c_set_threads` (the caller's setting would change under it, and
    two plans could not differ); guarding every `omp parallel` with `if (threads > 1)` so that one thread makes no
    OpenMP call at all (104 regions; the observable effect, no worker thread, is the same, and it is tested);
    reading the count from an environment variable the caller would have to set.
*   **Limit:** a one-thread plan still enters OpenMP regions of one thread, so the library needs the OpenMP runtime
    to load (issue #113, point 2, is not solved by this). The count is a ceiling: transforms below the thresholds
    of CFFT-11 use one thread with any count. The thread count of a process was checked on Windows (MSVC, vcomp) and
    Linux (GCC, libgomp), not with Clang/libomp or on macOS. The plan holds a count made on one thread; if a plan
    is used from another thread the scoping still applies to that thread.
*   **Revisit when:** the C++ classes get a thread argument, or a caller needs to change a plan's count after it
    is made (today: make a new plan).

D85: NEON in the C interface, and a macOS ARM64 release with its own OpenMP runtime
-----------------------------------------------------------------------------------
*   **What:** `OTFFT_C_NEON = 5` in `otfft_c.h`; the ABI version stays 1, and CAPI-2 says that added backend values do not
    change it. `-DOTFFT_BUILD_C_API=ON` works on macOS ARM64. The release workflow has the target `macos-aarch64`.
    `release_tool.py package` copies the `libomp.dylib` the library was linked with, makes the library load it from its
    own directory (`@loader_path`), and signs both again; LLVM's licence (`third_party/libomp/LICENSE.TXT`) is an
    asset of its own. `selftest.py` now loads the fetched library on every platform and transforms with it.
    `otfft_c_threads_test` (D84) counts the threads of the process on macOS too, so D84 is checked with libomp.
    Roadmap R1.15, R2.2, spec CAPI-2, CAPI-5, CAPI-9, BLD-12, BLD-13, BLD-17. Adds to D80, which left macOS out.
*   **Why:** D80's reasons against macOS are gone: there is a macOS CI job, a NEON backend, and the export list is
    checked. No program built for x86 can meet the new value, because NEON exists only on ARM64, where there was no
    library before. The library as built names `/opt/homebrew/opt/libomp`, which only a Mac with Homebrew has.
*   **Rejected:** asking the user to install Homebrew's libomp (a program that ships the library would depend on it);
    linking `libomp.a` into the library (a program's own runtime could then not be used instead); building LLVM's
    runtime from source for older macOS versions (more to maintain, nobody asked); `@rpath` for the runtime (which copy is
    loaded would depend on the program); a universal library (Intel Macs are not tested); `macos-latest` (the minimum
    macOS version would rise when GitHub moves the label).
*   **Limit:** macOS 15 or newer. The runtime's version is the one Homebrew has on the day of the release; the manifest
    names it. A second LLVM OpenMP runtime in the same process aborts it (tested; a link to the program's own
    runtime helps). The signature is ad hoc, not notarised: a file downloaded with a browser may be blocked by macOS.
    No debug symbols. The licence text is of LLVM 21.1.7.
*   **Revisit when:** a user needs an older macOS, an Intel Mac or a notarised library, or Linux AArch64 is added.

D86: the x86-64 release libraries contain the AVX-512 backend, opt-in only
--------------------------------------------------------------------------
*   **What:** `release.yml` configures with `-DOTFFT_WITH_AVX512=ON`. The manifest lists `avx512` in `backends`
    and the CPU features it needs in `avx512_cpu_flags`. `OTFFT_C_AUTO` and `OPTIMIZED_FFT_AUTO` never choose it
    (D32); `OTFFT_C_AVX512` does, and fails with `UNSUPPORTED_BACKEND` on a CPU that cannot run it.
*   **Why:** issue #114: otfft-rs plans AVX-512 kernels and wants to compare them with this backend on CPUs that
    have it. The backend is the AVX2 code compiled with AVX-512 (D69) in a library of its own, so a CPU without
    AVX-512 never runs one of its instructions: the choice is made by CPUID and XGETBV when a plan is made.
*   **Rejected:** a second set of assets with AVX-512 (twice the files, and the client must pick); a CPU check by
    the client alone (the library already refuses, FAC-14); the flag only for Linux.
*   **Limit:** the library grows by one backend. The AVX-512 backend is the AVX2 code, with no AVX-512 kernels of
    its own (D32, D69): on one thread it was a median 3% faster than AVX2 on a Ryzen 9 9950X (ROADMAP R2.1,
    docs/benchmarks.md), so it is there to be compared, not as a faster default.
*   **Revisit when:** AVX-512 kernels exist (R2.1), or the size of the library matters.

D87: the library reports the version of the fork, 11.6
------------------------------------------------------
*   **What:** `version_info/MajorVersion.h` says 11.6 (was 11.4). `otfft_c_version()` and the `library_version` of the
    release manifest are read from it. It is the major and minor number of the release tag and is raised before the tag
    is set. The `Version 11.4xv` lines in the source files stay (D26). Spec CAPI-2.
*   **Why:** the file kept the number of the last upstream sync, so `v11.5.0` and `v11.6.0-rc1` both say 11.4. A program
    that loads the library could not tell which release it has.
*   **Rejected:** keeping 11.4 as the upstream version (several parts come from 11.6e and much is the fork's own; the
    file headers say it better); the patch number and "-rc1" in `otfft_c_version()` (callers may read two numbers; the
    manifest has the tag and the commit); taking the number from the git tag (a source archive has none).
*   **Limit:** 11.6 is the fork's number and not upstream's 11.6e; the README says what comes from there. Nothing checks
    that the tag and the file agree. Corrects D79, which names D26 as the reason for 11.4; D26 is about the file headers.
*   **Revisit when:** the fork needs a numbering that cannot be confused with upstream's.

D88: the OpenMP runtime is a stated requirement, and the thread thresholds are measured from outside
-----------------------------------------------------------------------------------------------------
*   **What:** the release libraries link OpenMP dynamically. The release page and the manifest name the runtime
    each one needs (`release_tool.py manifest --notes`, BLD-13); macOS ships it (D85). CFFT-11 holds one table of
    the lengths where threads start, measured with `unit_tests/otfft_c_threadprobe.c`: one process per length,
    `OMP_NUM_THREADS` set, the thread count of the process read from the operating system. Two lengths of it run
    in `ctest`.
*   **Why:** issue #113, points 2 and 3. The thresholds are constants in many classes, per backend, and the
    algorithm table (CFFT-8) chooses among them, so the code does not give "from which length" in one place; the
    behaviour seen from outside does, and it is what a caller needs.
*   **Rejected:** static linking. `vcomp` has no static form (Microsoft ships `VCOMP140.DLL` only); `libgomp` can
    be linked statically with GCC but that gives a different rule per platform and a larger file; LLVM's `libomp`
    is shipped on macOS only because Homebrew's cannot be assumed there. A load-time check with a friendly message
    (a loader stub that tests for the runtime first): a second library and a second ABI for one error message.
    A build without OpenMP as a second release asset: twice the files, and a client has to choose. Guarding every
    `omp parallel` in the library with `if (threads > 1)` so that one thread never calls OpenMP (D84).
*   **Limit:** a machine without the runtime cannot load the library, whatever the plan asks for; the "library
    must not fail to load when threads are not used" of the issue is **not** met. The table is for the AVX2, AVX
    and SSE2 backends on one Windows and one Linux build, with sampled lengths other than powers of two; the NEON
    and AVX-512 backends, and other CPUs, were not measured. The table does not say how many threads are used, only
    whether any start.
*   **Revisit when:** a client needs a library that loads without OpenMP (then a build without OpenMP, which the
    library has no option for today, as a second asset), or the thresholds are tuned for other CPUs.

D89: Accelerate is in the benchmark, in two variants
----------------------------------------------------
*   **What:** on Apple systems `otfft_bench` also runs Apple's Accelerate (vDSP): `Accelerate` with the data layout of
    the other libraries, conversions timed, and `Accelerate-split` with vDSP's own layout, the transform alone. An adapter can
    now replace the copy of the input (`load()`), which `Accelerate-split` uses to split it. CMake also finds FFTW without
    pkg-config (`CMAKE_PREFIX_PATH`). Adds to D37; results for the Apple M4 in `docs/benchmarks.md`.
*   **Why:** every Mac has Accelerate, so it is what OTFFT has to be compared with there. One variant alone would mislead:
    with the conversions it is the cost for interleaved data, without them the speed of the transform.
*   **Rejected:** only the interleaved interface of vDSP (`vDSP_DFT_Interleaved_*`): no setup for the powers of two tried from 2^14,
    and slower than the split one; timing the factor 1/2 of the real transform (callers fold it into
    their own scale); Accelerate in the library itself (OTFFT is the thing measured).
*   **Limit:** forward and round trip only, double precision. The array distance was chosen among three on one CPU.
*   **Revisit when:** vDSP gets a double precision DCT or threads.

D90: with the NEON backend the FFT inside the real FFT gets a work buffer of its own
------------------------------------------------------------------------------------
*   **Superseded in part by D92 and D94:** powers of two from 2^16 with several threads (D92) and other lengths with a factor pair
    (D94) have no such buffer any more.
*   **What:** for N from 2^14 that are a multiple of 2048, and from 2^20 only with 1 or 2 threads, an `RFFT` plan allocates N/2
    values plus 16 KB as the work area of its complex FFT, 9920 bytes from the data modulo 16 KB (D83). Forward and inverse
    functions use it, and so does the DCT. Other lengths and backends are unchanged. Spec RFFT-16.
*   **Why:** the data and the work area were the two halves of the spectrum array, 8N bytes apart, which for these N is the slow
    distance 0 of D83. On an Apple M4 with one thread the real FFT takes 0.90 of the time on average (0.79 at 2^18), the DCT
    0.94; with 4 to 10 threads 0.95 to 0.98. Data: `docs/benchmarks.md`, "NEON: a work buffer of its own for the FFT inside
    the real FFT (D90)".
*   **Rejected:** the buffer at every length (1.06x slower at 4,096, up to 1.1x at 1,000,000 and 2^20 with 4 or more threads);
    the data in a buffer too; `RealDIT` (D50) on NEON with one thread (its combining pass costs more than it saves).
*   **Limit:** one CPU. A plan holds about 8N bytes more. One real FFT plan used by several threads at the same time, which
    was never allowed, used to give right results with this backend at these lengths and now gives wrong ones. From 2^20 the rule was measured with 1, 2, 4, 8 and 10
    threads, not 3. The x86 backends have the same distance modulo 4 KB for every N that is a multiple of 512; not measured.
    The real FFT is still slower than FFTW's from 2^13 (1.07x to 1.27x).
*   **Revisit when:** `RealDIT` on NEON is added for several threads (a prototype took 0.64 to 0.75 of the time at 2^16 to
    2^18 with 4), another Apple CPU is measured, or the x86 backends are measured.

D91: the one-pass real FFT (RealDIT) with the NEON backend and several threads
------------------------------------------------------------------------------
*   **Superseded by D94:** first powers of two left the rule (D92), then all other lengths; the NEON kernel is removed.
*   **What:** `RealDIT` (D50) has a NEON kernel. The forward real FFT and the DCT use it for multiples of 32 with 2 threads for
    N = 48,000 to 2,000,000, with 3 to 5 up to 1,000,000, with 6 or more from 90,000 to 400,000. Multiples of 2048 (all powers
    of two here) stop at 400,000, and with 6 or more threads start at 150,000. Two things differ from the x86 kernel: each
    thread has a work area at the distance of D83, and at lengths that are not a multiple of 2048 the output is
    written directly instead of through a buffer. The x86 kernel compiles to the same machine code as before. Spec RFFT-17.
*   **Why:** the complex FFT of N/2 and the split each pass over the whole array; here the threads work on sequences that fit their
    caches. On an Apple M4 the real FFT takes 0.61 to 0.96 of the time at the lengths measured, the DCT 0.75 to 0.97. D50 rejected
    several threads on a Ryzen 9 3900X because the gather moves data between the CCXs; the performance cores of an M4 share
    one L2 cache, which is probably why it pays here. Data: `docs/benchmarks.md`, "NEON: the one-pass real FFT with several threads
    (D91)".
*   **Rejected:** one thread (1.04 to 1.6x slower almost everywhere); powers of two from 2^19 (mostly slower or equal); 2^17 with 6 or
    more threads (gains with the input in the cache, up to 1.07x slower if one thread just wrote it); always or never
    buffering the output; the output array as the work area (up to 1.15x slower).
*   **Limit:** one CPU; 5, 7 and 9 threads were not measured. A plan of these lengths holds up to about 24N bytes more (sequences and
    twiddle factors 8N each, the work areas N per thread for at most 8 threads). The inverse functions are unchanged. Still
    slower than FFTW's real FFT (1.02x to 1.6x).
*   **Revisit when:** another Apple CPU is measured (the boundary of 6 threads follows the 4 performance cores of this one), or the
    inverse real FFT gets a one-pass form.

D92: the NEON backend has a two-phase FFT of its own, for every power of two with several threads
------------------------------------------------------------------------------------------------
*   **What:** with the NEON backend the class TwoPhase is `src/otfft_twophase_neon.h` instead of `otfft_twophase.h` (D35). It has
    the same two phases, but no copying: the first pass of a phase reads the array where it is, the last one writes it where it
    belongs, and the factors between the phases are multiplied in the last pass of phase 1, with SIMD. Strips are 8 values wide,
    the passes are radix 8 and 4 on one value per step, and the threads take strips from a counter. With 2 or more threads it is
    used for every power of two from 2^15 to 2^24, with at most 4 threads up to 2^16. Two rules follow for powers of two with
    several threads: the real FFT uses it and the split instead of `RealDIT` (D91), and needs no work buffer of its own (D90).
    Spec CFFT-31, CFFT-32, RFFT-10, RFFT-16, RFFT-17. The other backends are unchanged.
*   **Why:** the complex FFT was up to 1.7x slower than FFTW with 4 threads. On an Apple M4 it now takes 0.51 to 0.73 of the time
    with 2 to 10 threads (geometric mean, 2^15 to 2^23), the real FFT 0.58 to 0.76, the DCT 0.72 to 0.81 (2^16 to 2^23), and the
    complex FFT is faster than FFTW's at each of these lengths up to 2^22. A cache line is 128 bytes on this CPU, two strips of 4
    values: strips of 8 took 0.74 to 0.98 of the time of strips of 4 (1.03 at 2^23 with 10 threads). Data: `docs/benchmarks.md`, "NEON: a two-phase FFT of its own for several
    threads (D92)".
*   **Rejected:** tuning the shared class (its passes work on 4 values per step, which is 32 registers for a radix-8
    butterfly on NEON, and it copies every strip twice per phase); a table of all N factors between the phases (up to 6%
    faster up to 2^18, up to 1.15x slower from 2^19, and 16 N bytes); static strips (up to 1.19x slower, mostly from 2^20,
    though up to 10% faster at 2^15 and 2^16 with 10 threads); strips of 16; more than 4 threads up to 2^16 (1.3x to 1.9x slower); starting threads at 2^14 (26 instead of
    38 us with 2 to 4 threads, but the spec promises callers one thread there and waking sleeping threads was not measured).
*   **Limit:** one CPU. The limit of 4 threads up to 2^16 fits its 4 performance cores; a CPU with more of them may gain from more.
    With one thread nothing changed, though the prototype was up to 1.2x faster than DIF4 at 2^15 and 2^16. Lengths that are not a
    power of two still use TwoPhaseMixed (100,000 is far from FFTW). Not tried on x86.
*   **Revisit when:** another Apple CPU or Linux AArch64 is measured, TwoPhaseMixed gets the same passes, or the one-thread table
    is measured again with this class.

D93: OPTIMIZED_FFT_AUTO chooses the AVX-512 backend when the CPU can run it
-------------------------------------------------------------------------
*   **What:** in a library built with `-DOTFFT_WITH_AVX512=ON`, `OPTIMIZED_FFT_AUTO` and `OTFFT_C_AUTO` take the AVX-512
    backend first, on a CPU that can run it (the same detection as D32); elsewhere they take AVX2, AVX or SSE2 as
    before. Explicit requests are unchanged, so a caller that wants the old choice asks for `OPTIMIZED_FFT_AVX2`
    (`OTFFT_C_AVX2`). Two follow from it: the AVX-512 backend uses the `avx2` entry of a tuning file for a length and table
    without an `avx512` entry, and `ffttune` has `--backend avx512`, which is its default on such a CPU (the default is now
    the first backend the CPU can run, as for `AUTO`, and a backend the CPU cannot run is refused). The build option stays
    OFF by default; the release libraries are built with it (D86), so their `AUTO` changes on AVX-512 CPUs.
    Spec FAC-10, FAC-14, BLD-7, BLD-10, CAPI-5.
*   **Why:** pinned `otfft_bench` runs on two CPUs found it faster than AVX2 on one thread and never reliably slower:
    Ryzen 9 9950X with GCC 15.2, a median 0.97 of the time over 51 cases (0.81 to 0.84 from 2^18); Core i7-1165G7
    (Tiger Lake-U) with MSVC 2022, 0.93 (0.70 to 0.75 at 2^20 and 2^22, in all 7 rounds). With several threads there was
    no difference on the Ryzen and a gain at the two largest sizes on the notebook (`docs/benchmarks.md`, sections
    "AVX-512 backend against AVX2 and FFTW" and "AVX-512 backend on an Intel CPU (Core i7-1165G7)"). The fallback keeps
    files tuned with `ffttune` for AVX2 working: the backend runs the same algorithm classes, and `ffttune` could not
    write `avx512` entries before.
*   **Rejected:** keeping `AUTO` off AVX-512 (D32: the gain is measured now); a switch to turn it off at run time
    (callers can name a backend already); copying the whole `avx2` table when there is no `avx512` table, rather than
    entry by entry (a file with both would mix them in the same way, and per entry is simpler); limiting the MSVC build
    to 256-bit vectors with `/vlen=256` (not measured, and the Tiger Lake gain was measured with the 512-bit code).
*   **Correction to D32 and to the section on the i7-1165G7:** they say the backend has no 512-bit code. That holds for
    GCC and Clang, which are told to prefer 256-bit vectors (D69). MSVC (`/arch:AVX512`) has no such limit: in
    `otfft_avx512.lib` about 147,000 lines of the disassembly use ZMM registers, many in the kernels
    (`OTFFT_AVXDIT16exp::fwdcore`). None of it leaks into the other backends: the functions outside the namespace
    `OTFFT_AVX512` that use ZMM are `static inline` helpers of `otfft_misc.h`, and no shared (external) function outside
    it has any EVEX-encoded instruction (checked with `dumpbin`, 2026-12-19).
*   **Limit:** two CPUs, two compilers, the forward transform. On CPUs that lower their clock for 512-bit work
    (Skylake-SP and Cascade Lake Xeons more than Tiger Lake) the MSVC build may be slower than AVX2, and slow other code
    on the same core for a moment; not measured. Results can differ from those of AVX2 in the last bits (FAC-15 compares
    them with a tolerance), so a program that compares its output bit for bit with an older run may see a change.
    `ffttune --backend avx512` was run on the i7-1165G7 only.
*   **Revisit when:** a CPU with a large AVX-512 clock penalty is measured, the 512-bit kernels are written, or the MSVC
    and GCC builds are made the same (`/vlen=256`, or 512-bit for both).
*   **Superseded in part** by D95: the correction above is wrong about GCC and Clang (they use 512-bit vectors in the same
    kernels), there are 512-bit kernels already, and a repeat run gave weaker gains than the numbers under "Why".

D94: the NEON backend's two-phase FFT also for lengths that are not a power of two, with any number of threads
--------------------------------------------------------------------------------------------------------------
*   **What:** with the NEON backend the class TwoPhaseMixed uses the passes of D92 instead of `otfft_twophasemixed.h` (D40), with
    butterflies for 3, 5 and 7 and a general pass for other primes. It is used from N = 300 for every length that splits into
    R * M with both from 8 up and at most a factor of 16 apart, also with one thread, where it skips the OpenMP region. Threads
    start at 2^15 (real FFT: 2^16), at most 4 up to 2^16. Two rules follow: the real FFT never uses `RealDIT` with this backend (D91,
    whose kernel is removed), and needs no work buffer of its own at these lengths (D90). Spec CFFT-11, CFFT-31, CFFT-33, RFFT-16,
    RFFT-17. The other backends are unchanged.
*   **Why:** the complex FFT of 100,000 was 1.7x slower than FFTW with 4 threads. On an Apple M4 these lengths now take 0.54 to 0.80 of the
    time from 48,000 (geometric means with 1 to 10 threads), the real FFT 0.64 to 0.78, the DCT 0.76 to 0.83, and the complex FFT is about as
    fast as FFTW's (0.88 to 0.96 on average). Data: `docs/benchmarks.md`, "NEON: lengths that are not a power of two (D94)".
*   **Rejected:** starting threads below 2^15 (20,000 with 4 threads: 30 instead of 44 us, but CFFT-11 and CAPI-9 promise callers one
    thread there, and waking sleeping threads was not measured; as in D92); the class below 300 (up to 1.36x slower than the mixed radix
    class); keeping `RealDIT` for some lengths (it lost at every one); the passes with odd radices first (no better than last).
*   **Limit:** one CPU. The real FFT of about 48,000 to 2^16 now keeps to one thread, as documented; with 4 threads 60,000 is 1.22x slower than
    before, when D91 broke that rule. 12,288 is up to 1.03x slower. Factors of 11 and 13 use the general pass: 360,360 takes half the
    time it did, but is up to 2x slower than FFTW.
*   **Revisit when:** another Apple CPU or Linux AArch64 is measured, lengths with 11 and 13 matter to a caller, or the thread
    thresholds of CFFT-11 are reconsidered with sleeping threads.

D95: the AVX-512 backend keeps its 512-bit vectors
--------------------------------------------------
*   **What:** the AVX-512 backend stays as it is. Its radix-8 and radix-16 kernels (`OTFFT_AVXDIF8exp`, `OTFFT_AVXDIT8exp`,
    `OTFFT_AVXDIF16exp`, `OTFFT_AVXDIT16exp`) work on the types `zmm`, `amm` and `bmm` of `src/otfft_misc.h`, which are
    `__m512d` (and two or four of them) whenever `__AVX512F__` and `__AVX512DQ__` are defined, and two 256-bit halves
    otherwise. So the backend has run 512-bit kernels from the start, with every compiler. A program that finds the backend
    slower than AVX2 on its CPU asks for `OPTIMIZED_FFT_AVX2` (`OTFFT_C_AVX2`); `ffttune` and the tuning file choose the
    algorithm within one backend, not between backends. Spec BLD-10.
*   **Why:** with 256-bit vectors the backend is slower on the Core i7-1165G7 and gains nothing elsewhere that was measured. The
    256-bit variant (`docs/benchmark-data/2026-12-19-i7-1165g7/avx512-256-vs-512/emulate-zmm.diff`: the emulated types and
    `/vlen=256`, still `/arch:AVX512`) against the 512-bit build, one thread, 7 rounds: a median 1.02 to 1.03 of the time
    over 51 cases, more than 2% slower in 33 to 34 and faster in at most 1. Most of the gain over AVX2 does not need 512
    bits: at 2^20 and 2^22 the 512-bit build took 0.79 to 0.84 of the time of AVX2 and the 256-bit one 0.81 to 0.88
    (`docs/benchmarks.md`, "AVX-512 backend: 512-bit against 256-bit vectors (D95)").
*   **Found on the way:** the 512-bit code does not come from the compiler's own vectorizing. GCC 15.2 with the flags of
    `CMakeLists.txt`, `-mprefer-vector-width=256` included, puts 57,601 lines with ZMM registers into the radix-16 kernel and
    14,208 into the radix-8 one; that flag (D69) and MSVC's `/vlen=256` (146,655 lines down to 139,538 in
    `otfft_avx512.lib`) limit only what the compiler vectorizes itself, not intrinsics. No shared function of another
    backend gets 512-bit or EVEX code: none outside the namespace `OTFFT_AVX512` in the MSVC library (D93), and in GCC's
    objects of these two kernels every weak symbol is inside it (`gcc-zmm.txt`).
*   **Rejected:** the 256-bit variant (2% to 3% slower here; its gain, no clock penalty on CPUs that lower the clock for 512-bit
    work, was not measured); a build option for it (a fifth variant to test and ship); relying on `ffttune` to avoid a slow
    AVX-512 backend (it cannot: it measures one backend's algorithms).
*   **Limit:** one CPU (Tiger Lake), MSVC for the timing, Clang not checked. The repeat of the AVX2 comparison in the same
    run gave weaker numbers than the one D93 cites: a median 0.99 instead of 0.93, 0.79 to 0.84 instead of 0.70 to 0.75 at
    2^20 and 2^22, and more than 2% slower than AVX2 in 12 to 14 of 51 cases instead of 4 to 5. On this notebook the gain
    varies from session to session; it held at the largest sizes in both. With 4 threads single rounds differed by up to 2x.
*   **Revisit when:** a CPU with a large AVX-512 clock penalty (Skylake-SP, Cascade Lake) is measured, or a user reports the
    backend slower than AVX2.

D96: a radix-32 pass for the AVX-512 DIT16 exp kernel
----------------------------------------------------
*   **What:** with `-DOTFFT_WITH_AVX512=ON` and AVX512F and DQ enabled (and `USE_INTRINSIC`), the DIT16 exp stages
    (`otfft_avxdit16exp.h`, lengths 2^18 to 2^24) run as radix-32 passes while the remaining length is at least 64
    (`fwdfft32`, `invfft32`, `core32_rt`, `core32_s1`); the tail (n = 32, 16, 8, 4, 2) is the radix-16 code as before. A pass
    takes 32 inputs of four columns each in `__m512d`, multiplies them by the powers w^0 .. w^31 of one twiddle factor
    (products of w, computed in registers, no table, as in the radix-16 pass) and applies a 32-point DFT; the first stage
    (s = 1) takes four values of p at a time. The DFT and the loads, twiddle products and stores are straight-line code made by
    `tools/gen_dft32.py` into `src/otfft_avx512dft32.h` (radix-2 decimation in time, the trivial and eighth-root twiddle
    factors with the helpers of `otfft_misc.h`, 20 general complex multiplications); the script checks its own output
    against a direct DFT (`--selftest`). The pass takes n and s at run time, one copy per direction (D75). Public API, the
    algorithm tables, tuning files and the other backends are unchanged. Spec CFFT-34.
*   **Why:** the 512-bit radix-16 code is built on `bmm`, 16 columns as eight `zmm`, so one butterfly holds 128 vectors and
    spills heavily (D95: 57,601 ZMM lines in one kernel); a radix-32 butterfly on single `zmm` columns is 32 vectors and is
    one pass less over memory for every five stages (3 passes for 2^15, 4 for 2^20, against 4 and 5), which is the point at
    these lengths where the time is memory bound.
*   **Checked:** the 32-point DFT in both directions against a direct DFT (error 3e-15); the pass indexing, the
    ping-pong buffers and the tails by a Python model of the whole chain against `numpy.fft` for 2^10 to 2^13 (error 5e-12,
    N = 2^13) in both directions; MSVC 2022 `/arch:AVX512` and GCC 15.2 compile `otfft_algo_dit16.cpp`; the whole suite
    passes on a CPU without AVX-512, where the new tests skip themselves.
*   **Not checked:** **no AVX-512 code of this change has run.** The development PC (Core Ultra 7 268V) has no AVX-512.
    The class tests `TestAvx512Radix32OneThread` and `TestAvx512Radix32FourThreads` (`OTFFT_AVXDIT16` of the AVX-512 backend
    for 2^18 to 2^24, all six transform functions, three bins against the direct sum) are written and have to run on an AVX-512
    CPU. There is **no speed measurement**: whether it is faster than the radix-16 code, which spills less than the count above
    suggests on 32 registers, is unknown. The register allocation of the compilers for the 32 + 32 live vectors was not
    inspected; a slower result is possible.
*   **Rejected:** a new algorithm class `DIT32` with its own id (tuning files, tables, tests and spec would all change for
    code that is not measured yet); a hand-written butterfly in the style of the radix-16 file (64 lines of names per
    direction, more error-prone than generated code); loops over arrays of vectors (GCC and Clang may not unroll them,
    MSVC has no pragma for it, and the arrays would stay in memory); a compile-time (n, s) kernel (more code to compile
    for nothing, D75).
*   **Revisit when:** the test has run and `otfft_bench` has numbers on an AVX-512 CPU (keep, drop, or lower the threshold below
    2^18), the DIF16 class gets the same pass, or the compilers' code for the pass is inspected.
