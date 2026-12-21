Complex FFT
===========

`ComplexFFT`: in-place discrete Fourier transform on `complex_vector`
(`complex_t`: two doubles, `Re` and `Im`).

Rules
-----

*   **CFFT-1** `[done]` Forward transforms replace `x` with its spectrum.
    A delta input gives a flat spectrum, a constant input gives a delta.
    (`otfft_transform_test: TestDeltaSpectrum, TestConstSpectrum`)
*   **CFFT-2** `[done]` Inverse transforms replace a spectrum with the signal.
    (`TestDeltaInverse, TestConstInverse`)
*   **CFFT-3** `[done]` Forward followed by inverse gives back the input, when
    the normalisations of the two match. (`TestIdentity`)
*   **CFFT-4** `[built]` Normalisation per method:

    | Method        | Direction | Scale     |
    | ------------- | --------- | --------- |
    | `fwd`, `fwdn` | forward   | 1/N       |
    | `fwd0`        | forward   | none      |
    | `fwdu`        | forward   | 1/sqrt(N) |
    | `inv`, `inv0` | inverse   | none      |
    | `invu`        | inverse   | 1/sqrt(N) |
    | `invn`        | inverse   | 1/N       |

*   **CFFT-5** `[done]` Any length N works, power of two or not (mixed radix).
    (`otfft_transform_test`, `otfft_optimization_test: TestComplex`)
*   **CFFT-7** `[done]` A length with a prime factor above 100 (for example a
    prime N) is computed with Bluestein's algorithm, also after `setup(n)` on
    an existing object, so it takes O(N log N) time and is correct for any N
    (issues #16 and #17). Results and normalisation are the same as for the
    other lengths. (`otfft_prime_test: TestComplexPrimeSmall,
    TestComplexLargePrimeFactor, TestComplexPrimeAboveIntOverflow,
    TestComplexPrimeIsFast, TestComplexSetupChangesPath`)
*   **CFFT-8** `[done]` For a power-of-two length the algorithm is chosen in
    `setup(n)` from a table per length. There are two tables: one for a
    configured OpenMP thread count of 1 (tuned with `tools/ffttune` on an
    Intel and an AMD CPU) and one for more than 1 thread (the upstream table
    except 2^16 and 2^17, which are DIF4, D25), used from length 2^15 up; below 2^15 the serial table is
    used also with several threads. With the AVX2 and AVX-512 backends 2^15 gets DIF8 instead of the
    table's DIT8 with several threads, also as the inner FFT of the real FFT of 2^16 (D72). With the AVX2 and AVX-512 backends TwoPhase replaces both tables for some
    lengths (CFFT-19). The NEON backend has tables of its own (CFFT-31). The thread count is read when the plan is made, so a plan
    keeps its algorithm if `omp_set_num_threads` is called later. The result
    does not depend on the table. (`otfft_algorithm_table_test:
    TestPowerOfTwoOneThread, TestPowerOfTwoSeveralThreads,
    TestPlanSurvivesThreadCountChange, TestThreadedLengthsWithDif4`; `otfft_twophase_test:
    TestThreadedTwoToTheFifteenIsDif8`)
*   **CFFT-9** `[done]` Lengths with a prime factor 7 (together with other small
    factors, or alone) are correct and as fast per point as lengths with 3 and 5.
    (`otfft_radix7_test: TestRadix7Only, TestRadix7WithOtherFactors,
    TestRadix7AboveOpenMpThreshold`)
*   **CFFT-10** `[done]` Lengths with the prime factors 3 and 5, alone or
    together with 2, 4, 8 and 7, are correct, also above the OpenMP threshold.
    (`otfft_radix35_test: TestRadix3Only, TestRadix5Only,
    TestRadix3And5WithOtherFactors, TestRadix3And5AboveOpenMpThreshold`)
*   **CFFT-11** `[done]` Where threads start. Each algorithm class runs on one thread below a length of its own
    (2^13 to 2^19, D17; the constants `OMP_THRESHOLD` in `src/`), the lengths where threads started to pay off on
    two CPUs, and CFFT-8 chooses the class. Seen from outside, with the process set to 2, 4 or 8 OpenMP threads
    and the plan following it (measured 2026-12-16 with `otfft_c_threadprobe`, one process per length, the
    thread count of the process read from the operating system; MSVC on Windows and GCC on Linux gave the same
    table for SSE2, AVX and AVX2):

    | transform                          | one thread (no worker thread starts)      | threads start from      |
    |------------------------------------|-------------------------------------------|-------------------------|
    | complex, N a power of two          | N <= 2^14 (16,384)                        | N = 2^15 (32,768)       |
    | real, N a power of two             | N <= 2^15 (32,768)                        | N = 2^16 (65,536)       |
    | complex, other lengths (sampled)   | 50,400, 10,080, 30,000                    | 100,000; 100,800        |
    | real, other even lengths (sampled) | 100,800, 100,000                          | 200,000; 300,000        |
    | complex, prime (Bluestein, sampled)| 1,009, 10,007                             | 100,003                 |

    The real FFT of N uses a complex FFT of N/2, which is why its row is one power of two later; Bluestein uses a
    power-of-two length of at least 2N - 1, so a prime N starts threads when that length does. The other lengths
    follow CFFT-22 (TwoPhaseMixed from 100,000 with 8 threads, later with fewer). The table is the same for 2, 4 and
    8 threads; the number of threads used is at most the number of OpenMP threads and the work buffers of the plan
    (CFFT-21). A plan with a thread count of 1 (CAPI-9) starts no worker thread at any length. Results do not depend
    on the thread count. (`otfft_algorithm_table_test` checks the results with 1 and 4 threads;
    `otfft_c_threadprobe_*` in `ctest`: complex of 1,024 and 30,000 and real of 1,024 and 60,000 start no thread and of 4,194,304 start threads,
    with `OMP_NUM_THREADS=8`; the other rows are the measurement above, not checked by a test; the speed is in
    `docs/benchmarks.md`.) The NEON backend starts threads at 2^15 for complex FFTs of every length with a factor pair (real: 2^16), at
    most 4 up to 2^16 (CFFT-32, CFFT-33); on macOS `ctest` checks that complex 30,000 and real 60,000 start none. Not measured with the
    probe: the AVX-512 backend (it uses the AVX2 tables, CFFT-8), other CPUs, other lengths than the samples.
*   **CFFT-12** `[done]` From length 2^18 the DIF8, DIT8, DIF16 and DIT16 classes of
    every backend (SSE2, AVX, AVX2, NEON) compute the twiddle factors in registers instead of
    reading a weight table (the exp kernels of upstream 11.6e, D19). The result is the
    same as for the table path: all six transform functions (`fwd`, `fwd0`, `fwdu`, `inv`,
    `invu`, `invn`) match the direct sum for lengths 2^18 to 2^21 with one and with four
    threads. (`otfft_exp_test: TestExpKernelsOneThread, TestExpKernelsFourThreads`) The AVX-512 backend's DIT16 class
    does it with radix-32 passes, CFFT-34.
*   **CFFT-13** `[done]` The SixStep class (six-step code for even log2 N, eight-step code
    for odd) gives the same result with any thread count, for every length from 2^12 to 2^22,
    on every backend and for all six transform functions, in all of its OpenMP variants: one
    thread below 2^14 (six-step) or 2^13 (eight-step), a static schedule from 2^14, a guided
    schedule from 2^18, `omp sections` for the eight-step code from 2^13 and one parallel
    region around the whole step from 2^19 (D20). (`otfft_sixstep_test:
    TestSixStepOneThread, TestSixStepThreeThreads, TestSixStepEightThreads`; with 3 and 8
    threads the eight sections and the guided chunks split unevenly.)
*   **CFFT-17** `[done]` The TwoPhase class (a threaded complex FFT in two parallel phases: child FFTs of
    size M in cache-resident tiles, then one combining pass; D35) exists for the lengths 2^16 to 2^24 (2^23 and 2^24
    since D46). The NEON backend has a class of its own with this name and these phases, from 2^15 (CFFT-32). On every
    backend (SSE2, AVX, AVX2, NEON, AVX-512 if built) it gives the same result as the DIF8 class at every point (relative
    error below 1e-13 in the 2-norm of the whole array) and matches the direct sum, for all six transform functions
    (`fwd`, `fwd0`, `fwdu`, `inv`, `invu`, `invn`), with 1, 3 and 8 threads (the strips split unevenly with 3 and 8),
    and at 2^16 also with 5 and 12 threads. At 2^16 the child FFTs have M = 256 values in strips of 4 (D39), so each
    phase has 64 strips (NEON: CFFT-32). (`otfft_twophase_test: TestTwoPhaseBinsOneThread, TestTwoPhaseBinsThreeThreads,
    TestTwoPhaseBinsEightThreads, TestTwoPhaseWholeArraySmallLengthsFiveThreads,
    TestTwoPhaseWholeArrayTwoToTheSixteenTwelveThreads, TestTwoPhaseWholeArrayLargestLengthEightThreads,
    TestTwoPhaseWholeArrayTwoToTheTwentyThreeEightThreads`; 2^24 in the bins test only)
*   **CFFT-18** `[done]` A TwoPhase plan keeps working when the thread count changes after the plan was made:
    it never runs more threads than the plan has tiles for or than `omp_get_max_threads()` allows at the call.
    For other lengths the class refuses: `setup` throws `std::domain_error`.
    (`TestTwoPhasePlanSurvivesThreadCountChange`, `TestTwoPhaseOtherLengthsAreRefused`)
*   **CFFT-19** `[done]` The built-in table gives TwoPhase to the AVX2 and AVX-512 backends when more than one
    OpenMP thread is configured: for 2^18 to 2^24 (2^23 and 2^24 since D46), and for 2^16 and 2^17 with 8 or more
    threads. With one thread it gives TwoPhase for 2^20 to 2^22 (D43) and FourStep for 2^23 and 2^24 (D63, CFFT-28;
    DIF16 from D52 until then). Never outside 2^16 to 2^24, never for the
    SSE2 and AVX backends. A tuning file wins over this rule. The rule comes from two CPUs (a Ryzen 9 9950X, AVX2
    backend, 2 to 16 threads; the one-thread part and 2^23 and 2^24 from a Ryzen 9 3900X). The complex FFT inside the
    real FFT has its own rule (RFFT-8, D38). (`TestTwoPhaseDefaultTable, TestOneThreadTwoToTheTwentyThreeThroughTheFactory, TestTwoPhaseTuningFileWinsOverDefaultTable,
    TestTwoPhaseWholeArrayOneThread`; the speed is in `docs/benchmarks.md`, not in a test)
*   **CFFT-20** `[done]` The TwoPhaseMixed class (D40) is a threaded complex FFT in two parallel phases for lengths
    that are not a power of two: N = R x M with M the largest divisor of N up to sqrt(N), the R child FFTs of size M and
    then the M FFTs of size R, both with OTFFT's own plans of the factors, in strips of 4 values. It refuses lengths
    below 1,024, with M below 32 or with R above 16 M (`std::domain_error`). On every backend it gives the result of
    the mixed radix class (relative error below 1e-13 in the 2-norm of the whole array) for all six transform
    functions, with 1, 3 and 12 threads, at N = 1,517, 2,940, 3,000, 10,080, 19,683, 30,030, 100,000, 231,636 and 1,000,000.
    The NEON backend has a class of its own with this name, which takes more lengths (CFFT-33).
    (`otfft_twophasemixed_test: TestTwoPhaseMixedMatchesMixedRadixOneThread, ...ThreeThreads, ...TwelveThreads,
    TestTwoPhaseMixedFactorChoice`)
*   **CFFT-21** `[done]` A TwoPhaseMixed plan keeps working when the thread count changes after the plan was made: it
    never runs more threads than it has buffers for (set at plan time) or than `omp_get_max_threads()` allows at the
    call. (`TestTwoPhaseMixedPlanSurvivesThreadCountChange`)
*   **CFFT-22** `[done]` With the AVX2 and AVX-512 backends a complex FFT whose length is not a power of two gets
    TwoPhaseMixed instead of the mixed radix class from N = 100,000 with 8 or more OpenMP threads (D49), from
    N = 250,000 with 4 or more and from N = 500,000 with 2 or more, if the length has a factor pair (CFFT-20). With
    one thread it gets TwoPhaseMixed for 2^19 < N <= 2,500,000 (D61); the real FFT's split then stays on one thread.
    Never for the SSE2 and AVX backends. The real FFT and the DCT get it for their complex FFT of N/2 by the same
    rule; the complex and the real FFT of 1,000,000 with 12 threads match the ones with one thread, and the complex
    results match the SSE2 mixed radix class. The rule comes from one CPU (a Ryzen 9 3900X).
    (`TestTwoPhaseMixedDefaultRule, TestTwoPhaseMixedThroughPublicApi`;
    `otfft_omp_threshold_test: TestRealFftWholeSpectrumAllForwardFunctions` at 200,000 with 8 threads; the speed is
    in `docs/benchmarks.md`)
*   **CFFT-23** `[done]` TwoPhaseMixed's internal `fwd0From(in, x, y)` (the interface D45 added) computes `fwd0` of
    `in` into `x` without changing `in`: its first phase gathers from `in` instead of `x`. `in` must not overlap `x`
    or `y`. The result is that of `fwd0` on a copy of `in`, bit for bit, on every backend with 1 and 12 threads at the
    lengths of CFFT-20 (D48). (`otfft_twophasemixed_test: TestTwoPhaseMixedFwd0FromSeparateInput`)
*   **CFFT-24** `[done]` N = 1 works: every forward and inverse function leaves the one value as it is (its DFT,
    and 1/N and 1/sqrt(N) are 1), on every backend. It used to crash (D54).
    (`otfft_transform_test: TestSmallestLengths`)
*   **CFFT-25** `[done]` A TwoPhase plan of 2^21 or 2^22 made with one OpenMP thread uses strips of C = 16 columns
    (D56; not NEON, CFFT-32); every other plan keeps the strips of D35, D39 and D46 (C = 8 at 2^20, else 4): several threads, and one
    thread at 2^16 to 2^20, 2^23 and 2^24 (one thread gets FourStep at 2^23 and 2^24 from the table, D63, and TwoPhase
    there only through a tuning file). The result is the same as with strips of 4 (CFFT-17).
    (`otfft_twophase_test: TestTwoPhaseStripWidth, TestTwoPhaseBinsOneThread, TestTwoPhaseWholeArrayOneThread`; the
    speed is in `docs/benchmarks.md`, not in a test)
*   **CFFT-26** `[done]` A TwoPhase plan made with one OpenMP thread for 2^20 or more (D58), or with several threads
    for 2^21 or more (D59), writes the strided rows of both phases with non-temporal stores when the array they go to
    (the work array in phase 1, x in phase 2) is 64-byte aligned; otherwise, and for shorter plans, with plain
    stores. The result is the same either way: every value against DIF8 for all six functions with aligned arrays,
    with one thread at 2^20 to 2^23 and with three threads (uneven strips) at 2^20 (plain stores), 2^21 and 2^22, and
    `fwd0From` equal to `fwd0` bit for bit. (`otfft_twophase_test: TestTwoPhaseStreamedStores,
    TestTwoPhaseStreamedStoresWholeArrayOneThread, TestTwoPhaseStreamedStoresOffWithThreeThreads,
    TestTwoPhaseStreamedStoresThreeThreads`; the speed is in `docs/benchmarks.md`, not in a test)
*   **CFFT-27** `[done]` (Not NEON, CFFT-33.) A TwoPhaseMixed plan made with several OpenMP threads, whose factor R is a multiple of 4,
    writes phase 1's rows of the work array with non-temporal stores when the work array is 64-byte aligned (D62);
    otherwise, with one thread, and in phase 2 it uses plain stores. The result is the same either way: all six
    functions match the mixed radix class with an aligned and with a shifted work array, with 1, 3 and 12 threads,
    and `fwd0From` equals `fwd0` bit for bit. (`otfft_twophasemixed_test: TestTwoPhaseMixedStreamedWorkRule,
    TestTwoPhaseMixedMatchesMixedRadixOneThread, ...ThreeThreads, ...TwelveThreads,
    TestTwoPhaseMixedFwd0FromSeparateInput`; the speed is in `docs/benchmarks.md`, not in a test)
*   **CFFT-28** `[done]` The FourStep class (D63) is a complex FFT of 2^16 to 2^24 values that uses no threads:
    N = M x R with M = 2^10 from 2^20 and M = 2^(n/2) below, R FFTs of size M on strips of 16 columns gathered into a
    tile, a twiddle, then M FFTs of size R on contiguous rows of the work array, both with OTFFT's own serial plans of
    the factors. It writes the rows of the work array and the lines of x with non-temporal stores when that array is
    64-byte aligned, otherwise with plain stores. Every forward and inverse function, with every scale, gives the DFT:
    three bins against the direct sum at 2^16 to 2^20 on every backend, and every value against DIF8 at 2^16 to 2^23
    with aligned and with unaligned arrays. `fwd0From` reads a separate input, leaves it unchanged and equals `fwd0`
    bit for bit. A plan made with one thread gives the same values when run with more threads. Other lengths are
    refused: `setup` throws `std::domain_error`. (`otfft_twophase_test: TestFourStepBins, TestFourStepWholeArray,
    TestFourStepFwd0FromSeparateInput, TestFourStepRunWithMoreThreads, TestFourStepRefusesOtherLengths`; the table
    rule in `TestTwoPhaseDefaultTable`; the speed is in `docs/benchmarks.md`, not in a test)
*   **CFFT-29** `[done]` Below N = 2^14 (`FWD0_FROM_MAX`) the DIF4 (from 8), DIF8 (from 16), DIF16 (from 32) and
    mixed radix classes offer `fwd0From`: their first pass reads the separate input instead of x, the rest is
    `fwd0`. The result equals `fwd0` of a copy bit for bit, and the input is not changed. They return false, and
    write nothing, when the first pass would also be the last (DIF4 at 4, DIF8 at 8, DIF16 at 16, mixed radix at
    a length of 2, 3, 4, 5, 7 or 8, or one with no factor up to 8), from 2^14, and when the input is not aligned
    to the register width of the backend (16, 32 or 64 bytes); the caller then copies (D67). (`otfft_fwd0from_test:
    TestSerialClassesFwd0FromSeparateInput`)
*   **CFFT-14** `[done]` In the AVX and AVX2 backends the radix-3, 5 and 7 core passes of the
    mixed radix code (a factor 3, 5 or 7 that is not the last one) work on two values of q at
    once when s is even, forward and inverse, serial and OpenMP (N >= 2^19, D30), and give the same
    result as the Bluestein transform of the same length, at every point. With an odd s (no
    factor 2 before) and in the SSE2 backend the scalar passes are used. (D28.) The same holds for the
    first pass (s = 1) of radix 8 and radix 4, which works on two values of p at once; with an odd
    number of p the last one uses the scalar code; it writes two outputs per 256-bit store, and radix 8
    takes all seven twiddle factors from the table below N = 2^14. (D29, D65.) The same holds for the last pass (n = 3, 5 or
    7, no twiddle factors) with an even s, forward and inverse, serial and OpenMP; it matches the scalar
    passes of the SSE2 backend. (D64.) In the core passes the twiddle factor is the first operand of the
    complex multiply (D68), which changes the rounding of the product, not its accuracy.
    (`otfft_mixed_avx_test: TestAvxPassesSerial, TestAvxPassesOddS,
    TestAvxPassesAboveOpenMpThreshold, TestAvxFirstPassSerial, TestAvxFirstPassAboveOpenMpThreshold`;
    `otfft_twophasemixed_test: TestMixedRadixAvxLastPass, TestMixedRadixAvxFirstPass`)
*   **CFFT-15** `[done]` The mixed radix code runs on one thread below N = 2^19 whatever the
    thread count, and on several threads from there on; the result does not depend on the thread count.
    (D30.) (`otfft_omp_threshold_test: TestMixedRadixAroundThreshold`; the speed is measured in
    `docs/benchmarks.md`, not by a test.)
*   **CFFT-16** `[done]` The work buffer of the complex FFT (every algorithm, and the real FFT, the DCT
    and Bluestein through it) is placed inside its allocation so that its distance to the input is
    1728 bytes modulo 4096, at each call; the plan allocates 4 KB more for it. With the NEON backend it is
    9920 bytes modulo 16384, the page size of Apple CPUs, and 16 KB more (D83). The result does not depend
    on where the input is. (D31.) (`otfft_placement_test: TestPowerOfTwoAtEveryPageOffset,
    TestMixedRadixAtEveryPageOffset, TestBluesteinPathAtEveryPageOffset,
    TestRealFftAndDctAtEveryPageOffset`: the input at every multiple of 32 bytes inside a page of
    4 KB, 16 KB with NEON; the speed is measured in `docs/benchmarks.md`, not by a test.)
*   **CFFT-6** `[built]` No leaks or out-of-bounds access for lengths up to 2^24.
    (`TestValgrind` exists, but is compiled only with
    `VALGRIND_MEM_LEAK_DETECTION`, which CI does not set.)
*   **CFFT-30** `[done]` The NEON backend follows the rules of the SSE2 backend wherever this file or `real.md`
    tells the backends apart, except for the choice of the algorithm (CFFT-31) and the distance of the work buffer
    (CFFT-16): the scalar passes of the mixed radix code (CFFT-14), and no RealDIT (RFFT-11, D94). It has no non-temporal
    stores: TwoPhase (CFFT-32), TwoPhaseMixed (CFFT-33) and FourStep write with plain stores whatever the alignment (CFFT-26 to CFFT-28),
    with the same result. (D82, D83.) (`otfft_realdit_test: TestRealDitDefaultRule`)
*   **CFFT-31** `[done]` The NEON backend chooses the algorithm by rules of its own (D83), measured on one CPU (an
    Apple M4). CFFT-19 and CFFT-22 do not apply to it. A tuning file wins over the tables. The complex FFT inside the
    real FFT and the DCT follows the same rules.

    | power of two | 1 thread | 2 or more threads |
    | --- | --- | --- |
    | 2^1 to 2^7 | the class that was fastest at each length | as with 1 thread |
    | 2^8 to 2^14 | DIF4 | as with 1 thread |
    | 2^15 to 2^21 | DIF4 | TwoPhase (CFFT-32, D92) |
    | 2^22 to 2^24 | DIT4 | TwoPhase (CFFT-32, D92) |

    Another length from N = 300 with a factor pair (CFFT-33) gets TwoPhaseMixed with any number of threads (D94); shorter
    ones and those without a pair get the mixed radix class. FourStep is not used. (`otfft_twophase_test: TestNeonDefaultTables`; `otfft_twophasemixed_test:
    TestTwoPhaseMixedNeonRule`; the results: `otfft_algorithm_table_test`; the speed is in `docs/benchmarks.md`)
*   **CFFT-32** `[done]` The TwoPhase class of the NEON backend (D92) exists for 2^15 to 2^24 and gives the results of
    CFFT-17, CFFT-18 and CFFT-23's `fwd0From` with passes of its own: strips of 8 values at every length, plain stores,
    strips handed out to the threads one at a time. It uses at most 4 threads up to 2^16 and as many as OpenMP allows
    above. Setup throws `std::domain_error` for other lengths; a tuning file may name it from 2^15 for `neon` only.
    (`otfft_twophase_test: TestNeonTwoPhaseTwoToTheFifteen, TestNeonTwoPhaseEveryShape, TestNeonTwoPhaseThreadLimit,
    TestTwoPhaseStripWidth, TestTwoPhaseOtherLengthsAreRefused`, and the tests of CFFT-17 and CFFT-18; the speed is in
    `docs/benchmarks.md`, not in a test)
*   **CFFT-33** `[done]` The TwoPhaseMixed class of the NEON backend (D94) uses the passes of CFFT-32 for lengths that are not a
    power of two: N = R x M, with M and R from 8 up and at most a factor of 16 apart, M near 0.7 sqrt(N) and both multiples of 8 if
    such a pair is near enough. Radices 2, 3, 4, 5, 7 and 8 have code of their own, any other prime factor a general pass. Setup throws
    `std::domain_error` if N has no such pair. It gives the results of CFFT-20, CFFT-21 and CFFT-23, and of the mixed radix
    class at every length it takes up to 1,500. It runs on one thread below 2^15, without an OpenMP region, on at most 4 up to 2^16, and
    on as many as OpenMP allows above. (`otfft_twophasemixed_test: TestTwoPhaseMixedNeonEveryLength,
    TestTwoPhaseMixedNeonFactors, TestTwoPhaseMixedNeonThreadLimit`, and the tests of CFFT-20, CFFT-21 and CFFT-23; the speed is in
    `docs/benchmarks.md`, not in a test)

*   **CFFT-34** `[built]` In a library built with `-DOTFFT_WITH_AVX512=ON` the DIT16 class of the AVX-512 backend computes the
    stages of the exp kernels (from 2^18, CFFT-12) as radix-32 passes on 512-bit vectors while the remaining length is at least
    64, and finishes with the radix-16, -8, -4 or -2 code of CFFT-12. All six transform functions give the same result as
    before, up to rounding, for every length 2^18 to 2^24, with one and with four threads. Other backends, other classes and
    other lengths are unchanged. The test needs a CPU with AVX512F, DQ and VL and skips itself on any other; it was
    **not run** on AVX-512 hardware (the development PC has none): the status stays `[built]` until it has been. What was
    run: the 32-point butterfly and the pass indexing against a direct DFT in Python (`tools/gen_dft32.py --selftest`), the
    build with MSVC and with GCC 15.2. (`otfft_exp_test: TestAvx512Radix32OneThread, TestAvx512Radix32FourThreads`; D96)

Seen in upstream
----------------

*   `fwd` scales by 1/N and `inv` does not: upstream's convention, kept.
    The doc comment of `fwd` says so; `fwdn` repeats it.

Decided
-------

*   D4: keep upstream's normalisation names.
*   D13: lengths with a prime factor above 100 use Bluestein.
*   D14: two algorithm tables, chosen by the thread count.
*   D15: radix-7 butterfly in the symmetric form (speed only, no change of results).
*   D16: radix-3 and radix-5 butterflies in the symmetric form (speed only).
*   D17: threading thresholds at the measured break-even.
*   D54: N = 1 is the identity, not a crash.
*   D82: the NEON backend.
*   D92: a TwoPhase of its own for the NEON backend.
*   D94: a TwoPhaseMixed of its own for the NEON backend, with any number of threads.
*   D96: radix-32 passes in the AVX-512 backend's DIT16 exp kernel.
*   D67: the serial DIF4, DIF8, DIF16 and mixed radix classes read a separate input in their first pass.

Questions
---------

*   `fwd` and `fwdn` are the same operation, and so are `inv` and `inv0`.
    Keep both for source compatibility?
