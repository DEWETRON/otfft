Bluestein FFT
=============

`createBluesteinFFT` returns a `ComplexFFT` that works for any length,
including primes.

Rules
-----

*   **BLU-1** `[done]` Correct for even lengths. (`otfft_bluestein_test:
    TestBluesteinEven`)
*   **BLU-2** `[done]` Correct for odd lengths. (`TestBluesteinOdd`)
*   **BLU-3** `[done]` Agrees with the mixed-radix FFT where both apply.
    (`otfft_optimization_test: TestBluestein`)
*   **BLU-4** `[built]` Slower than the mixed-radix FFT for lengths that
    factor into small primes; use it only for awkward lengths.
*   **BLU-5** `[built]` Normalisation is that of `complex.md` (CFFT-4).
*   **BLU-6** `[done]` `createComplexFFT` uses it by itself for lengths with a
    prime factor above 100 (CFFT-7, D13).
*   **BLU-7** `[done]` All eight functions (`fwd`, `fwd0`, `fwdu`, `fwdn`, `inv`,
    `inv0`, `invu`, `invn`) match the direct sum with their scale at prime
    lengths 17 to 100,003, below and above the length from which its loops use
    threads (2^15), with 1 and 4 threads. Each call does two FFTs of the padded
    length; the spectrum of the chirp kernel, scaled by its 1/L, is made once by
    `setup` (D41). (`otfft_bluestein_test: TestBluesteinAllFunctionsPrimeLengths`)
*   **BLU-8** `[done]` The padded length L is the smallest 2^a 3^b 5^c (b <= 3,
    c <= 2) at or above 2N-1. With 4 or more OpenMP threads at `setup` it is the
    next power of two instead if that is 2^19 or more, or 2^18 and the other
    length is more than 3/4 of it (D42). (`TestBluesteinPaddedLength`;
    `TestBluesteinAllFunctionsPrimeLengths` runs both kinds of length)

Seen in upstream
----------------

*   Not in upstream OTFFT; added by this fork.

Decided
-------

*   D5. D13: `createComplexFFT` switches to Bluestein for large prime factors.
*   D41: the kernel's spectrum is made once in `setup`.
*   D42: the padded length is a smooth number, not always a power of two.

Questions
---------

*   None open.
