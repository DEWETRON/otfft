Real FFT
========

`RealFFT`: out-of-place transform from `double` samples to `complex_t`
spectrum, and back.

Rules
-----

*   **RFFT-1** `[built]` `fwd*(x, y)` reads real `x` (N values) and writes the
    spectrum to `y`. `x` is not changed. `y` must hold **N** `complex_t`
    values: the call writes the whole conjugate-symmetric spectrum, the upper
    half mirroring the lower. An N/2+1 buffer overflows (checked by hand with
    AddressSanitizer on 2026-11-23; no unit test yet).
*   **RFFT-2** `[built]` `inv*(x, y)` reads spectrum `x` and writes real `y`.
    **The input `x` is destroyed.**
*   **RFFT-3** `[built]` The length N must be even.
*   **RFFT-4** `[done]` Results match the complex FFT of the same data for
    power-of-two and mixed-radix N.
    (`otfft_optimization_test: TestReal, TestRealMixedRadix`)
*   **RFFT-5** `[built]` Normalisation names and scales are those of
    `complex.md` (CFFT-4).
*   **RFFT-6** `[gap]` The real FFT of length N runs a complex FFT of length
    N/2 that is not routed to Bluestein (CFFT-7), so if N/2 has a prime factor
    above 100 it is slow (O(N^2/4)). It is correct, also above the old int
    overflow limit of issue #16. Right: as fast as the complex FFT.
    (`otfft_prime_test: TestRealPrimeHalfLengthAboveIntOverflow` checks the
    result only.) The DCT does the same.
*   **RFFT-7** `[done]` The loops around the complex FFT run on one thread below N = 2^20 whatever
    the thread count, and on several threads from there on (the complex FFT of length N/2 has its own
    thresholds, CFFT-11). The result does not depend on the thread count and matches the complex FFT
    of the same data in a sample of the bins. (D30.) (`otfft_omp_threshold_test: TestRealFftAroundThreshold`)
    Exception (D44): the split of the forward functions also runs on several threads below 2^20 when the
    complex FFT of length N/2 is TwoPhase with several threads (CFFT-19), or TwoPhaseMixed (CFFT-22, D47).
*   **RFFT-8** `[done]` With the AVX2 and AVX-512 backends and more than one thread, the complex FFT of
    length N/2 gets TwoPhase (CFFT-19) from N/2 = 2^18 only: for N/2 = 2^16 and 2^17 it gets the threaded table
    (DIF4) whatever the thread count, also with 8 or more threads, where a complex FFT of the same length gets
    TwoPhase. A tuning file wins over this rule. The DCT, which runs a real FFT, follows it too. The result is
    checked with 1, 4 and 12 threads at N = 2^15 to 2^21. (D38.) (`otfft_twophase_test:
    TestTwoPhaseRealInnerFromTwoToTheEighteen`, `otfft_omp_threshold_test: TestRealFftAroundThreshold`)
*   **RFFT-9** `[done]` The forward functions write the upper half of the spectrum (bins N/2+1 to N-1, the
    conjugates of the lower half) in the split step itself, not in a separate pass over the output (D44). Every bin
    of `fwd`, `fwd0`, `fwdu` and `fwdn` matches the complex FFT of the same data, for N from 4, lengths that are
    not powers of two (1,000,000 among them, D47), and on both sides of 2^20 with 1, 4 and 8 threads.
    (`otfft_omp_threshold_test: TestRealFftWholeSpectrumAllForwardFunctions`) N = 2 as well (RFFT-12).
*   **RFFT-10** `[done]` From N = 2^20 the forward functions do not copy the input into the output first when
    the complex FFT of length N/2 is TwoPhase: its first phase reads `x`, seen as N/2 complex values, itself (D45).
    `x` is not changed (RFFT-1). The same holds at any length that is not a power of two when the complex FFT of
    N/2 is TwoPhaseMixed (CFFT-22, CFFT-23, D48), and with the NEON backend from N = 2^16 when it is TwoPhase (CFFT-32).
    With the other backends, below 2^20 for powers of two, and for other algorithms, the copy
    stays, except as RFFT-14 says. The result is the same as with the copy, bit for bit. (`otfft_twophase_test:
    TestTwoPhaseFwd0FromSeparateInput`; `otfft_twophasemixed_test: TestTwoPhaseMixedFwd0FromSeparateInput`;
    `otfft_omp_threshold_test: TestRealFftWholeSpectrumAllForwardFunctions`)
*   **RFFT-11** `[done]` With the AVX2 and AVX-512 backends and one OpenMP thread at plan time, the forward
    functions for N = 2^20 and 2^21 do not run a complex FFT of length N/2 and a split. They read `x` as N/2
    complex values, gather them into 8 sequences of N/16 values, transform these, and combine them with the split
    in one pass that writes all N bins (D50; 2^22 left the rule with D60). The inverse functions, other lengths,
    other backends and more threads keep the inner complex FFT. A plan keeps working if the thread count changes
    later (the 8 sequences are then transformed in parallel). The plan holds a work array of N/2 values and a
    table of N/2 twiddle factors.
    Every bin of the four forward functions matches the complex FFT of the same data; the DCT, which runs a real
    FFT of its length, follows. (`otfft_realdit_test: TestRealDitDefaultRule,
    TestRealDitWholeSpectrumAllForwardFunctions, TestRealDitInverseRoundTrip,
    TestRealDitPlanSurvivesThreadCountChange`)
*   **RFFT-12** `[done]` N = 2 works: the four forward functions give x[0] + x[1] and x[0] - x[1] with their
    scale, and the matching inverse functions give back x, on every backend. It used to crash in the first
    transform, because the complex FFT of length 1 inside had no plan (D54, CFFT-24).
    (`otfft_transform_test: TestSmallestLengths`; `otfft_omp_threshold_test:
    TestRealFftWholeSpectrumAllForwardFunctions`)
*   **RFFT-13** `[done]` From N = 64 the split of the forward functions takes k and k+1 in one 256-bit register
    (AVX, AVX2, AVX-512; the SSE2 backend emulates the register with two halves), up to k + 1 < N/4; the last
    k, if any, and every N below 64 are done one at a time as before. The pair loop is not inlined into the
    forward functions, so that small N keep the old code. Every bin of `fwd`, `fwd0`, `fwdu` and `fwdn` matches
    the complex FFT of the same data for N = 4 to 34 (with and without a pair left over), 480, 1,002, 1,024,
    10,080 and 2^16, with 1, 4 and 8 threads (D66). (`otfft_omp_threshold_test: TestRealFftSplitPairs,
    TestRealFftWholeSpectrumAllForwardFunctions`)
*   **RFFT-14** `[done]` From N = 32 the forward functions also skip the copy of the input below 2^20 when the
    complex FFT of N/2 is DIF4, DIF8, DIF16 or mixed radix below 2^14 and `x` is aligned to the register width
    of the backend: the first pass of that FFT reads `x` (CFFT-29, D67). Below N = 32, for the other algorithms
    (DIT4, DIT8) and for an `x` that is not aligned (a `std::vector`, say), the copy stays. The result is the same
    either way, bit for bit. (`otfft_fwd0from_test: TestRealFftShiftedInputMatchesAligned`;
    `otfft_omp_threshold_test: TestRealFftWholeSpectrumAllForwardFunctions, TestRealFftSplitPairs`)
*   **RFFT-15** `[done]` From N = 64 the inverse functions `inv`, `inv0`, `invu` and `invn` compute the values
    z[k] that go into the complex FFT of N/2 two at a time, k and k+1 in one 256-bit register (AVX, AVX2, AVX-512;
    the SSE2 backend emulates it with two halves); with N/2 odd the last k alone. They also copy the result of the
    complex FFT into `y` two values at a time. Below 64 the code is the scalar code as before, and the copy is a
    separate function. The DCT's `inv` and `invn` use these functions. Every value of the four inverse functions
    matches the real part of the complex FFT's function of the same name on the whole spectrum for N = 2 to 8,
    30 to 34, 62 to 70, 98 and 128 (with and without a k left over), 480, 1,002, 1,024, 10,080 and 2^16, and
    for 2^20 (the threaded loops) with 1 and 4 threads (D71). (`otfft_omp_threshold_test:
    TestRealFftInverseSplitPairs`)
*   **RFFT-16** `[done]` With the NEON backend, a plan for N from 2^14 that is a multiple of 2048 gives the complex FFT
    inside a work buffer of its own (N/2 values plus 16 KB), placed as in CFFT-16; from 2^20 only if it is made with 1 or 2
    threads, and for powers of two from 2^16 only if it is made with 1 thread (D92). All forward and inverse functions and the DCT use it. At other lengths and with the other backends the work
    area is the free half of the spectrum array. The results match the complex FFT on both sides of the rule, with the
    spectrum array at any place of a page (D90). (`otfft_placement_test: TestRealOwnWorkRule, TestRealFftAtPageOffsets`)
*   **RFFT-17** `[done]` With the NEON backend and several OpenMP threads at plan time, the forward functions use the method of
    RFFT-11 for N a multiple of 32: 2 threads N = 48,000 to 2,000,000; 3 to 5 threads 48,000 to 1,000,000; 6 or more
    90,000 to 400,000. Multiples of 2048 end at 400,000 with any thread count and start at 150,000 with 6 or more;
    powers of two are not in the rule (D92): they use the inner complex FFT (CFFT-32) and the split. The inverse
    functions keep the inner complex FFT. A plan gives the same spectrum if the thread count changes later, also with more
    threads than it was made for. Every bin of the four forward functions matches the complex FFT of the same data (D91).
    (`otfft_realdit_test: TestRealDitNeonRule, TestRealDitThreadedWholeSpectrum`)

Seen in upstream
----------------

*   `RFFT` has the same names and the same destroyed-input behaviour.

Decided
-------

*   D2.
*   D54: N = 2 works.
*   D66: the forward split takes two values of k at once from N = 64.
*   D67: the inner FFT reads the input itself from N = 32 below 2^15.
*   D90: a work buffer of its own for the inner FFT with the NEON backend.
*   D91: the one-pass forward transform with the NEON backend and several threads.

Questions
---------

*   What happens for odd N? The code is not documented for it; either reject
    it or fall back to Bluestein.
