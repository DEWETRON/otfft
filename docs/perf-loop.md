Performance loop: closing the gap to FFTW
=========================================

Summary (loop stopped 2026-12-14)
---------------------------------

**Why stopped:** on request, after iteration 49. The gaps that remain are either a redesign or a trade the loop has
refused four times.

**Decided since the first stop** (all merged): D50 to D72, with D69 and D70 from other pull requests; the largest
steps were
FourStep with one thread at 2^23 and 2^24 (D63), the mixed radix passes (D64, D65, D68), the real FFT's split and
input (D66, D67, D71) and DIF8 at 2^15 with several threads (D72).

**Where it stands** (last snapshot, iteration 47, plus D72; OTFFT / FFTW, worst of fresh and resident):

*   One thread: lengths at 1.10 or more went from 29 to 12. Complex is within 1.12 everywhere from 64; the DCT-II is
    0.26 to 0.63. Open: the real FFT at 2^19 to 2^21 and 1,000,000 (1.12 to 1.33), real 480 and 8,192 (1.14 to
    1.18), complex 1,024 and 262,144 (1.12), and below 64 real 4 and 8 and DCT 8.
*   12 threads: every length from 2^20 is faster than FFTW. Open, with a resident input only: complex 100,000 to
    524,288 (1.15 to 1.83) and real 65,536 to 524,288 (about 1.2 to 1.80).

**What it would take:**

*   The real FFT with one thread: fold the split into the last pass of the inner FFT, or decimate the real input
    directly as FFTW does (`rdft2-ct-dit`). Several days of work; RealDIT (D50) is the start of it.
*   The 12-thread resident gaps: every change that helped them (iterations 18, 19, 21, 49) made the fresh input or
    the DCT slower, because the plan cannot know where the data will be. Not worth more iterations on this CPU.

The README's benchmark section summarizes the state for users.

Summary (loop stopped 2026-12-04)
---------------------------------

**Why stopped:** three iterations in a row without a kept change (17, 18 and 19). Not every gap is below 1.10x.

**Kept changes** (each on a local branch, committed, not pushed, no pull request; merge in Dn order):

| Dn | Branch | Change | Based on |
| --- | --- | --- | --- |
| D38 | `perf/rfft-inner-twophase` | real FFT's inner FFT gets TwoPhase from 2^18 only | master |
| D39 | `perf/twophase-shape-2p16` | TwoPhase shape (8, 4) at 2^16 | master |
| D40 | `perf/twophase-mixed` | TwoPhaseMixed for lengths that are not a power of two | master |
| D41 | `perf/bluestein-precompute` | Bluestein kernel spectrum made in setup | master |
| D42 | `perf/bluestein-smooth-length` | Bluestein pads to a smooth length | D41 |
| D43 | `perf/twophase-serial` | TwoPhase with one thread at 2^20-2^22 | master |
| D44 | `perf/rfft-fused-mirror` | real split writes the mirror; threaded when the inner FFT is TwoPhase | master |
| D45 | `perf/rfft-direct-input` | inner TwoPhase reads the real input directly from 2^20 | D44 |
| D46 | `perf/twophase-2p24` | TwoPhase for 2^23 and 2^24 | master |
| - | `perf/integration` | D38-D46 merged, conflicts resolved (measurement only) | master |
| D47 | `perf/rfft-split-mixed` | threaded split when the inner FFT is TwoPhaseMixed | integration |
| D48 | `perf/mixed-direct-input` | TwoPhaseMixed reads the real input directly | D47 |
| D49 | `perf/twophasemixed-small` | TwoPhaseMixed from 100,000 with 8+ threads | D48 |

`perf/twophasemixed-small` therefore holds all of D38-D49. Release ctest passes on it (scratch Release build;
the `build` directory is a Debug build, see iteration 18).

**Closed gaps** (OTFFT / FFTW, fresh / resident, last measurement): 12 threads - complex 1,000,000 0.67 / 0.48;
real 1,000,000 0.76 / 0.78; DCT 1,000,000 0.95 / 0.96; complex 2^20 0.71 / 0.64, 2^22 0.71 / 0.68, 2^23 0.72 / 0.67,
2^24 0.69 / 0.64; real 2^20 0.90 / 0.80, 2^22 0.97 / 0.98. One thread - Bluestein 10,007 0.39, 100,003 0.72.

**After the stop:** iterations 20 and 21 tried FFTW's structure for the real FFT (decimation in time with a combining
pass, branch `perf/real-dit`): faster with the input in the cache, slower with input just written by one thread and in
the DCT; refuted. Iteration 22 kept it with one thread at 2^20 to 2^22 (D50, branch `perf/real-dit-serial`).
Iteration 23 checked D50 on a Core Ultra 7 268V: 2^21 and 2^22 hold, 2^20 is neutral there.
Iteration 24 found that TwoPhase depends on the physical memory layout (scattered pages: up to 2x slower with one
thread); `otfft_bench` gets `--fragment` and `--contiguous` (D51). Iteration 25: one thread at 2^23 and 2^24 back to DIF16 (D52).
Iteration 26 corrected the cause: L2 cache-set conflicts, not the TLB; contiguous pages are a bad case for TwoPhase,
pages in random order a good one; `--scatter` added; D52 kept for its robustness (D53).
Iteration 27 tried strips of 16 columns for one-thread TwoPhase plans from 2^21: **inconclusive**, not merged (code on
local branch `perf/twophase-serial-strips`, fc5a1fc).

**Still open** (>= 1.10, 12 threads unless noted): complex 65,536 resident 1.14; complex 100,000 resident about 1.8
(was 2.44); real 65,536 resident 1.54; real 100,000 resident 2.16; real 262,144 resident 1.54. One thread: real 2^20
1.62 / 1.67, real 2^22 1.28 / 1.32, real 1,000,000 1.39, real and complex mixed lengths 1.11-1.46, complex 2^18
1.05 / 1.13.

**What limits the rest on this CPU** (Ryzen 9 3900X, 4 CCXs): below 2^20 the real FFT runs mostly on one thread
(inner DIF4 is serial below 2^18, the input copy and split too), and every threaded variant tried loses with fresh
input because the data then crosses cores (iterations 1, 3, 13, 17, 18). In TwoPhase / TwoPhaseMixed the transposes are
memory traffic between cores, not arithmetic (iteration 19). FFTW decimates the real input directly
(`rdft2-ct-dit`, `hc2c` combining pass) and has no inner complex FFT + split: the next step would be a real-input
first pass in that style, which is a larger design change than one loop iteration.

**Pitfalls** (see also the memory notes): filter CSVs on the exact library name; rerun suspect cases alone (process
state moves timings by up to 20%); `build-perf` is Ninja Multi-Config (pass `--config Release`); build with `-j3` at
most (two out-of-memory kills).

Working log of the `/loop /perf-loop` iterations (prompt in `.claude/commands/perf-loop.md`).
Machine: Ryzen 9 3900X, 12 threads, GCC 15.2.0, `schedutil`. FFTW 3.3.10 (distribution build,
`sse2-avx`), planned with `FFTW_MEASURE` as in `otfft_bench` (the prompt says `FFTW_PATIENT`; the
benchmark does not use it). Benchmark build: `build-perf` (Ninja Multi-Config, Release, GCC).
Ratios are OTFFT-avx2 time / FFTW-measure time, `fresh / resident`.

Gap list (ranked, from the D37 run, confirmed where noted)
-----------------------------------------------------------

| # | Case | Ratio | Status |
| - | --- | ---: | --- |
| 1 | Real, 12 thr, 262,144 | 1.35 / 3.06 -> **0.91 / 1.88** (D38) | iteration 2 kept; resident still open |
| 2 | Real, 12 thr, 1,000,000 | 2.16 / 3.02 -> **1.32 / 1.93** (D40) | iteration 5 kept; serial split/mirror (1e6 < 2^20) left |
| 3 | Real, 12 thr, 4,194,304 | 1.26 / 1.32 -> **1.02 / 1.06** (D44) | **closed** |
| 4 | Complex, 12 thr, 1,000,000 | 1.9 / 2.6 -> **0.67 / 0.48** (D40) | **closed** |
| 5 | Complex primes 10,007 and 100,003 | 1.8-2.5 -> 1 thr **0.39 / 0.72**, 12 thr **0.62 / 0.98-1.05** (D41, D42) | **closed** |
| 6 | Real, 1 thr, 2^20 and 2^22 | 1.6-1.85; 2^22 now 0.81 of its time (D43), FFTW ratio not remeasured | open |
| 7 | Complex pow2, 1 thr, from 2^18 | 1.06-1.49 -> 2^20-2^22 **0.85-0.97** (D43); 2^18 0.98 / 1.04, 2^23 1.35 / 1.43, 2^24 1.25 / 1.27 | 2^23, 2^24 open |
| 8 | DCT, 12 thr, 1,000,000 | 1.5 -> **1.11 / 1.15** (D40) | nearly closed |
| - | Complex, 12 thr, resident, 2^16 / 2^17 | 2.18 / 1.83 -> **1.26** / 1.83 (D39) | 2^16 done (iteration 4); 2^17 open |

Baseline 2026-12-03, 12 threads (median ns, OTFFT / FFTW):

| N | Real fresh | Real resident | Complex fresh | Complex resident |
| ---: | ---: | ---: | ---: | ---: |
| 65,536 | 223 / 235 us | 212 / 87 us | 330 / 306 us | 232 / 107 us |
| 131,072 | | | 551 / 598 us | 359 / 196 us |
| 262,144 | 986 / 729 us | 955 / 312 us | 955 / 1036 us | 397 / 402 us |
| 1,048,576 | 4259 / 4393 us | 3280 / 2295 us | 3327 / 4489 us | 1492 / 2570 us |
| 1,000,000 | 7433 / 3443 us | 5791 / 1920 us | | |
| 4,194,304 | 18597 / 14803 us | 15843 / 12022 us | 19885 / 26686 us | 15677 / 20823 us |

FFTW plans
----------

Printed with `fftw_print_plan` (scratchpad `plan.c`, `FFTW_MEASURE`).

*   **Real, 262,144, 12 threads:** `rdft2-ct-dit/16` with `hc2c-direct-16 "hc2cfdftv_16_avx"`, child
    `dft-thr-vrank>=1-x8`: the real input is read in place as N/2 complex values (even samples real,
    odd samples imaginary, no copy); 8 complex DFTs of length N/16 = 16,384 (256 KB each, fits the
    512 KB L2) over input with a stride of 8 complex values, one block of DFTs per thread
    (`dft-thr-ct-dit-x2/8` inside); then one pass of radix-8 butterflies, twiddles and the
    real/complex split together (`hc2cfdftv_16`), on one thread.
*   **Real, 1,000,000, 12 threads:** `rdft2-ct-dit/32` + `hc2cfdftv_32_avx`; 16 complex DFTs of
    31,250 (5 x 25 x 25 x 10) split over threads by `dft-thr-vrank>=1-x8`.
*   **Real, 262,144, 1 thread:** `rdft2-ct-dit/32` + `hc2cfdftv_32`, child `dft-indirect-before`
    (transpose, then 16 DFTs of 8,192 by `ct-dit/8`, `ct-dif/8`, `n1fv_128`).

What was learned from FFTW's source
-----------------------------------

*   `rdft/ct-hc2c.c`, `HC2C_VIA_DFT`: the real FFT of N = r*m is r/2 complex DFTs of length m on the
    input read as complex pairs, then a hc2c pass (`rdft/ct-hc2c-direct.c`) that does the last
    radix-r/2 DIT step and the split in one sweep. There is no separate copy, split or mirror pass, and the
    output is only N/2+1 values (OTFFT's API writes all N, so it has the mirror pass in any case).
*   FFTW has no threaded hc2c solver (`threads/` has `ct.c`, `hc2hc.c` and the `vrank-geq1` solvers),
    so the threads only run the independent sub-DFTs; the final pass is serial.

Done elsewhere (do not repeat)
------------------------------

*   PR #69 (merged into master during iteration 2, `docs/benchmarks.md` "FFTW source and twiddle-path follow-up",
    "Twiddle-reuse prototype on WSL2", "DIF8 table follow-up on WSL2"; Intel Core Ultra 7 268V): `expj`/`sincos` in
    the exponential kernels' loops, a twiddle-reuse prototype for DIF8/DIF16 (modest at 2^20 one thread, nothing
    at 2^18, threaded results too noisy) and table vs exponential DIF8 kernels. Relevant to gap 7; read it first.

Iterations
----------

### 1. 2026-12-03, real FFT 262,144, 12 threads: split/mirror threshold

*   **Breakdown:** OTFFT real 262,144 resident 955 us = inner complex FFT of 131,072 on data just written by
    one thread (like `fresh`, 551 us) + about 400 us of one-thread copy, split and mirror (`RFFT::fwd0`,
    `src/otfft_algo.cpp`; split and mirror are serial below `RFFT::OMP_THRESHOLD` = 2^20, D30).
*   **Hypothesis:** D30's 2^20 predates TwoPhase (D35); with 2^17 the split and mirror run threaded from
    2^17. Scratchpad experiment of 2026-11-30: +13-25% at 2^17-2^19, -49% at 2^16.
*   **Change:** `RFFT::OMP_THRESHOLD` 2^20 -> 2^17 (also affects `DCT0`, which uses `RFFT`), branch
    `perf/rfft-split-threshold`.
*   **Result: reverted.** A/B with the two binaries alternating (scratchpad `otfft_bench_base`/`_new`,
    medians of 2 runs, OTFFT-avx2):

    | Case (resident unless noted) | Threads | Old | New | New/old |
    | --- | ---: | ---: | ---: | ---: |
    | Real 131,072 | 12 | 553 us | 466 us | 0.84 |
    | Real 262,144 | 12 | 892 us | 809 us | 0.91 (fresh 0.85) |
    | Real 524,288 | 12 | 1561 us | 1434 us | 0.92 (fresh 0.85) |
    | DCT 131,072 to 524,288 | 12 | | | 0.97 to 1.01 |
    | Real, DCT 2^16 to 2^20 | 1 | | | 0.96 to 1.04 (corrected in iteration 6; first read 0.97-1.02 from PocketFFT rows) |
    | Real 131,072 | 2 | 281 us | 473 us | **1.68** |
    | Real 262,144 | 2 | 611 us | 994 us | **1.63** |
    | DCT 131,072 / 262,144 | 2 | 373 / 990 us | 576 / 1340 us | **1.54 / 1.35** |
    | Real 524,288 | 2 | 2839 us | 2096 us | 0.74 |

    The 12-thread gain (8-16%) is real, but 2 threads lose up to 1.68x at the same lengths. A threshold per
    thread count was rejected in D30, so the change is not kept.
*   **Noise:** cases whose code did not change (real 2^20 to 2^22) moved by -3% to +7% between rounds,
    depending on the order of the runs. A 3% limit is below the noise there; use 3+ alternating rounds.
*   **Finding (next lead):** with the unchanged library the real FFT is **faster with 2 threads than with
    12** at 131,072 (281 vs 553 us) and 262,144 (611 vs 892 us), and FFTW with 12 threads is 312 us at
    262,144. The gap at these lengths is how the 12 threads share the work (the TwoPhase inner FFT and
    the serial passes between parallel regions), not the split itself. FFTW gives each thread whole
    independent sub-FFTs (8 blocks at 262,144).
*   **Next candidate:** measure the inner complex FFT (TwoPhase, D35) of 2^16 to 2^18 with 2, 4, 6, 8 and
    12 threads; if fewer threads are faster, find out why before changing anything. Candidate cause: traffic between
    the CCXs. The 3900X has 4 CCX of 3 cores with 16 MB L3 each (`lscpu`: CPUs 0-2, 3-5, 6-8, 9-11; 12-23 are
    their SMT siblings); 2 threads can share one CCX, 12 threads always span all four.

### 2. 2026-12-04, real FFT 131,072 and 262,144, 12 threads: algorithm of the inner FFT at 2^16 and 2^17

*   **Cause found:** `selectAlgorithm` (`src/otfft_algo.cpp`) gives the threaded 2^16 and 2^17 to TwoPhase from
    8 threads (D35, measured on a 9950X only) and to DIF4 below 8 threads (D25: DIF4 fastest on the 3900X with 4
    to 24 threads). The real FFT of N uses a complex FFT of N/2, which gets input just written by one thread.
*   **Thread sweep** (library unchanged, OTFFT-avx2, one run, us; TwoPhase from 8 threads):

    | Case | 2 | 4 | 6 | 8 | 12 |
    | --- | ---: | ---: | ---: | ---: | ---: |
    | Complex 65,536 fresh / resident | 223 / 202 | 208 / 181 | 206 / 187 | 334 / 233 | 333 / 241 |
    | Complex 131,072 fresh / resident | 463 / 416 | 438 / 392 | 459 / 410 | 546 / 337 | 526 / 342 |
    | Real 131,072 fresh / resident | 287 / 267 | 292 / 267 | 295 / 274 | 460 / 444 | 526 / 505 |
    | Real 262,144 fresh / resident | 642 / 625 | 654 / 579 | 659 / 573 | 817 / 764 | 914 / 868 |
    | Real 524,288 fresh / resident | 2476 / 2129 | 1857 / 1515 | 1885 / 1544 | 1730 / 1442 | 1856 / 1515 |

*   **Hypothesis:** with 12 threads on the 3900X, DIF4 at 2^16 and 2^17 is faster than TwoPhase for the
    real FFT and for fresh complex input; TwoPhase keeps the lead for resident complex input at 2^17.
*   **Test:** tuning file `avx2 threaded 16 DIF4`, `avx2 threaded 17 DIF4` (`otfft_bench --tuning`), 3 alternating
    rounds against the built-in table, 12 threads: real 131,072 0.55, 262,144 0.70, DCT 131,072 0.63, complex
    2^16 0.61 / 0.83, complex 2^17 0.84 / **1.12** (resident loses). Unchanged lengths moved by up to 16% in the same
    process (complex 2^18) and were equal on their own: the plans made earlier in a process change the timing.
*   **Change (D38):** the inner FFT of `RFFT` gets TwoPhase from 2^18 only (`FFT0::setup(n, realInner)`); the complex
    FFT is unchanged. Branch `perf/rfft-inner-twophase`.
*   **Result: kept.** Library A/B, 3 rounds, new/old with 12 / 8 threads: real 131,072 0.55-0.56 / 0.59-0.61, real
    262,144 0.74-0.79 / 0.71-0.75, DCT 131,072 0.58-0.62 / 0.63-0.65, DCT 262,144 0.81-0.91 / 0.89-0.93. Unchanged
    code within noise (checked on its own). **Real 262,144 vs FFTW, 12 threads: 0.91 fresh, 1.88 resident** (was 1.35 /
    3.06). Tests, spec RFFT-8, D38 and the benchmark section are in the commit.
*   **Next candidate:** the remaining resident gap at 262,144 (586 vs 312 us): the one-thread copy in `RFFT::fwd0` now
    feeds DIF4; try a copy in the layout of the first pass, or FFTW's structure (sub-FFTs reading the real input with
    a stride, no copy). Then gap 2 (real 1,000,000: mixed radix, 2.2 / 3.0).

### 3. 2026-12-04, real FFT 262,144, 12 threads, resident: the passes around the inner FFT

*   **Hypothesis:** after D38 the rest of the gap (586 vs 312 us) is the one-thread copy, split and mirror in
    `RFFT::fwd0`; running them on all threads (with the data distributed like the inner FFT's) closes part of it.
*   **Prototype** (scratchpad `phases.cpp`, public API, the phases of `RFFT::fwd0` re-built and timed one by one;
    inner FFT = `createComplexFFT(N/2)`, i.e. TwoPhase; library output matched to 1.5e-11). **Lesson:** variants must
    run in blocks of consecutive calls: alternating them call by call put the library at 927 us instead of 632 us,
    because each call finds the data last written by other threads.
*   **Result: refuted, nothing changed in the library.** Medians in us, blocks of 50 calls (10 warm-up), 20 blocks:

    | Variant | Threads | Total | Copy | FFT | Split | Mirror |
    | --- | ---: | ---: | ---: | ---: | ---: | ---: |
    | library (D38 branch) | 12 | 632 | | | | |
    | serial (as the library) | 12 | 707 | 47 | 366 | 155 | 138 |
    | parallel copy | 12 | 689 | 98 | 351 | 155 | 73 |
    | parallel split + mirror | 12 | 861 | 129 | 356 | 179 | 192 |
    | all parallel | 12 | 760 | 39 | 347 | 179 | 192 |
    | serial | 2 | 703 | 66 | 441 | 127 | 68 |
    | parallel split + mirror | 2 | 846 | 107 | 424 | 176 | 136 |

    The passes are bound by moving cache lines between cores (the 3900X's 4 CCXs), not by arithmetic: more threads make
    them slower. (Iteration 1 saw a 12-thread gain in the library; the two disagree, the prototype has TwoPhase inside.)
*   **What it shows:** the inner complex FFT of 2^17 alone (about 350 us) is slower than FFTW's whole real FFT
    (312 us). The real-FFT gap at 2^18 is now mostly the threaded complex FFT of 2^17 (resident 342-359 vs 196 us).
*   **FFTW plans, complex, 12 threads** (scratchpad `cplan.c`): 2^17 = `dft-thr-ct-dit-x12/32`: 32 sub-FFTs of 4,096
    (64 KB, L2) spread over the threads, then a threaded radix-32 twiddle pass (`t3fv_32_avx`) over the 4,096
    columns. 2^16 = `dft-thr-ct-dit-x12/64`: 64 sub-FFTs of 1,024 (16 KB, L1), then a threaded radix-64 pass
    (`t1fv_64_sse2`). The same two-phase shape as TwoPhase, with small sub-FFTs.
*   **Next candidate (iteration 4):** complex 2^16/2^17, 12 threads, resident (2.2 / 1.8). Compare TwoPhase's R, M and
    tile size at these lengths with FFTW's (R = 32/64, M = 4,096/1,024).

### 4. 2026-12-04, complex 2^16 / 2^17, 12 threads: TwoPhase shapes

*   **Finding:** `Shape<16>` = (9, 16) gave phase 1 only R/C = 8 strips: with 12 threads 4 idle (16 threads: 8 idle).
    D35 picked it with a sweep on the 9950X with 16 threads.
*   **Test:** shapes compiled into separate bench binaries (scratchpad `otfft_bench_shape*`), 2 sweeps, 3 rounds,
    8 / 12 / 16 threads. C = 2 aborts (DIF8 kernel does not take s = 2).
*   **Result: kept for 2^16 (D39), rejected for 2^17.** 2^16 (8, 4): 0.54-0.65 resident, 0.80-0.84 fresh at 8/12/16
    threads. 2^17 (10, 4): 0.90-0.97 at 8/12 threads, 1.03-1.12 at 16 -> not changed. Library A/B against master:
    complex 65,536 0.75 / 0.56 (12 thr), 0.82 / 0.59 (8 thr); resident vs FFTW 1.26x (was 2.2x).
    Branch `perf/twophase-shape-2p16` (e892d03), from master, **independent of D38**: if D38 is merged first, nothing
    conflicts in code; both append to `docs/decisions.md` and `docs/benchmarks.md` (D38 before D39).
*   **Next candidate:** complex 2^17 resident (342-359 vs 196 us) is not a strip-count problem (64/128 strips). Look at
    phase 2's scalar twiddle multiply (`cmul` per value, two table lookups) and the 64-byte strided gathers (D35:
    about twice the bandwidth bound); FFTW folds the twiddles into its codelets (`t3fv_32`). Or move to gap 2 (real
    1,000,000, mixed radix).

### 5. 2026-12-04, real FFT 1,000,000, 12 threads: TwoPhaseMixed (D40)

*   **Cause:** the real FFT of 1,000,000 ran on one thread (resident 6,538 us with 1 thread, 6,301 with 12): its complex
    FFT of 500,000 is below the mixed radix threshold 2^19 (D30), and split/mirror are below 2^20. The complex FFT of
    1,000,000 gained only 1.9x with 12 threads.
*   **FFTW:** independent sub-FFTs per thread, then a combining pass (`rdft2-ct-dit/32`, 16 x 31,250).
*   **Prototype** (scratchpad `tpmix.cpp`, public API): two-phase N = R x M with per-thread serial plans; 12 threads
    complex 500,000 3.2x and 1,000,000 4.4x faster; slower below 250,000 (4 thr) / 500,000 (2 thr) / 100,000 (12 thr).
*   **Change:** new class `TwoPhaseMixed` (`src/otfft_algo_twophasemixed.cpp`), rule in `FFT0::setup` for lengths that
    are not a power of two (AVX2/AVX-512; >= 250,000 with >= 4 threads, >= 500,000 with >= 2). Branch
    `perf/twophase-mixed` (51b4277), from master, independent of D38/D39 in code (all three append to decisions.md
    and benchmarks.md: merge in the order D38, D39, D40). AVX-512 build compile-checked.
*   **Result: kept.** 12 threads new/old: complex 1,000,000 0.32 / 0.17, real 0.69 / 0.66, DCT 0.79 / 0.78. 2 threads:
    real/DCT 0.92-1.02 (within 3%). vs FFTW 12 thr: complex 0.67 / 0.48, real 1.32 / 1.93, DCT 1.11 / 1.15.
*   **Next candidates:** (a) real 1,000,000: split/mirror and copy are still serial (N < 2^20) - with the faster inner FFT
    they are now a larger share; but iterations 1 and 3 showed parallel split/mirror can lose with 2 threads. (b) gap
    5, prime lengths 10,007 and 100,003 (Bluestein; its inner FFTs are powers of two). (c) gap 3, real 2^22.

### 6. 2026-12-04, complex primes (Bluestein): kernel spectrum once in setup (D41)

*   **Finding:** `Bluestein` (`src/otfft_algo.cpp`) built and transformed its constant chirp kernel on every call (three
    FFTs of length L instead of two), normalized with `invn` (one more pass) and did `p*p % 2N` in 64 bits per value.
*   **Change:** chirp table and the kernel's spectrum (scaled 1/L) made in `setup`; the inverse reads it mirrored and
    conjugated; one implementation for the eight functions. Branch `perf/bluestein-precompute` (b9dd141), from master.
    New test of all eight functions at primes 17..100,003 with 1 and 4 threads.
*   **Result: kept.** New/old 0.58-0.64 at 1,009, 10,007, 100,003, 1 and 12 threads. vs FFTW: 1 thread 0.57 / 0.62 /
    1.31-1.42; 12 threads 0.19 / 1.00 / 0.98-1.05.
*   **Evaluation flaw found and fixed:** with `--threads 1` `otfft_bench` also writes the PocketFFT reference rows to the
    CSV; `ab.py`/`ratio.py` keyed rows without the library, so the PocketFFT row won. Only 1-thread CSVs have them:
    iteration 1's 1-thread line was wrong (corrected above; the change was reverted anyway); D38/D39/D40 used 2-16
    threads and are not affected. The copies `compare.py`/`ratio.py` in the D38-D40 data folders still have the flaw
    (harmless for their CSVs); the D41 folder has the fixed scripts.
*   **Next candidates:** 100,003 one thread (padded length 262,144 is 2.6N: a smooth L like 200,704 would cut 25%);
    gap 3 real 2^22 12 threads (1.26 / 1.32); real 1,000,000 serial split/mirror; complex 2^17 12 threads.

### 7. 2026-12-04, complex 100,003 one thread: Bluestein's padded length (D42)

*   **Finding:** Bluestein padded to the next power of two (262,144 for 100,003 = 2.6 N). One-thread FFT of 262,144:
    1,519 us; of 204,800 (2^13 25): 790 us (the power-of-two code is slow per value from 2^17 with one thread, gap 7).
    With 4+ threads the power of two is threaded, the mixed radix code is not below 2^19 (D30).
*   **Change:** `Bluestein::paddedLength`: smallest 2^a 3^b 5^c (b <= 3, c <= 2) >= 2N-1; with >= 4 threads the power of
    two from 2^19 and at 2^18 unless the smooth length <= 3/4 of it. Mirrored index without the power-of-two mask.
    Branch `perf/bluestein-smooth-length` (869c310), **stacked on D41** (`perf/bluestein-precompute`).
*   **Result: kept.** vs D41: 10,007 0.63-0.67 (1/4/12 threads), 100,003 0.56-0.57 (1 thread); others unchanged (on
    their own 0.995-0.998). vs FFTW 1 thread: 0.39 (10,007), 0.72 (100,003).
*   **Gap status:** 4 and 5 closed. Open: 1 (real 2^18 resident 1.88), 2 (real 1e6 1.32 / 1.93), 3 (real 2^22 12 thr
    1.26 / 1.32), 6 (real 1 thr 2^20, 2^22), 7 (complex pow2 1 thr from 2^18; the 1-thread FFT of 2^18 is 6.0 ns per
    value against 3.6-4.0 for the smooth lengths around it - a big lead), 8 (DCT 1e6 1.11-1.15), complex 2^17 12 thr.
*   **Next candidate:** gap 7: why is the 1-thread power-of-two FFT 1.5x slower per value than mixed radix at 2^18?
    (ALGORITHM_SERIAL picks DIF8 (3) at 2^17-2^21; PR #69 looked at twiddles on Intel.)

### 8. 2026-12-04, complex pow2 one thread from 2^18: TwoPhase with one thread (D43)

*   **Measured first** (tuning files that force one algorithm, `--threads 1`): TwoPhase needs 0.79-0.83 of DIF8's time
    at 2^20 and 2^21 and 0.61-0.63 of DIF16's (the table's choice) at 2^22; 1.15-1.9x slower at 2^17-2^19. SixStep
    only helps at 2^21 and 2^22 (0.80-0.91). D35 had ruled TwoPhase out with one thread from a 9950X prototype.
*   **FFTW 1-thread plans:** 2^20 `dft-ct-dit/128` + `dftw-genericbuf/64-128-8192` over `dft-indirect-before` (tiled
    transposition, 128 sub-DFTs of 8,192); 2^22 radix 512 over 8,192. Same two-pass shape as TwoPhase.
*   **Change:** default table: TwoPhase with one thread from 2^20 to 2^22 (AVX2, AVX-512). Branch
    `perf/twophase-serial` (92a4f97), from master.
*   **Result: kept.** D43 over master (2 rounds): complex 2^20 0.77 / 0.75, 2^21 0.79 / 0.76, 2^22 0.69 / 0.65;
    real 2^21-2^23 0.78-0.82; DCT 2^21-2^23 0.84-0.90; the rest 0.95-1.01 (DCT 2^18 1.06 fresh once, on its own 1.00).
    Against FFTW 1 thread: 2^20 0.85 / 0.86, 2^21 0.95 / 0.94, 2^22 0.97 / 0.97.
*   **Pitfall:** `--lib OTFFT` matches by prefix and also runs OTFFT-sse2, -avx and -avx2; filter on one exact name.
*   **Next candidates:** gap 3 (real 2^22, 12 thr), gap 6 remeasured against FFTW, complex 2^23 / 2^24 one thread
    (would need TwoPhase beyond 2^22), complex 2^17 12 thr.

### 9. 2026-12-04, real 2^22 with 12 threads: the split writes the mirrored half (D44)

*   **Breakdown** (`phases2.cpp`, 12 threads, us): library 16,623; inner FFT 7,000-7,800, copy 3,300-3,700, split 4,500,
    mirror 2,900. FFTW (`rdft/ct-hc2c.c`) has no mirror pass and writes N/2+1 values.
*   **Change:** step k of the split also writes y[N-k] = conj(y[k]) and y[N/2+k] = conj(y[N/2-k]) - the places of
    z[N/2-k] and z[k] it has just read - so the mirror loop is gone (fwd, fwd0, fwdu). First version: split serial
    below 2^20 as before -> 12 threads real 2^17-2^19 1.15-1.39x slower (TwoPhase leaves output and work buffer in
    all cores' caches). Final: `RFFT::parallelSplit` = N >= 2^20, or power of two with >1 thread and
    `selectAlgorithm(log2(N/2)) == 8`. Branch `perf/rfft-fused-mirror` (a3ed81c), from master.
*   **Result: kept.** vs master: 12 thr real 0.69-0.92 from 2^17 (2^22 0.88 / 0.87), DCT 0.83-0.97; 4 and 2 thr
    0.76-1.02; 1 thr 0.90-1.00. Noisy cases rerun alone (3 rounds): 0.92-0.98. Against FFTW 12 thr real: 2^22
    1.02 / 1.06, 2^21 0.89 / 0.92, 2^23 1.03 / 1.06, 2^24 1.46 / 1.53, 1e6 1.80 / 3.07 (master, without D40).
*   **MERGE NOTE:** D38 (`perf/rfft-inner-twophase`) changes `selectAlgorithm(int log_N, bool realInner)` and calls
    `fft.setup(N/2, true)`. When both are merged, `RFFT::setup`'s test must call `selectAlgorithm(log_N - 1, true)`,
    or the split is threaded at real 2^17 with 8+ threads where the inner FFT is no longer TwoPhase.
*   **Found:** `createRealFFT(2)` crashes in `fwd` (inner FFT0 of length 1 has no plan); pre-existing, not fixed.
*   **Gap status:** 3, 4, 5 closed; 7 closed for 2^20-2^22 (D43). Open: 1 (real 2^18 12 thr resident ~2.1), 2 (real
    1e6 12 thr, mixed radix: serial copy and split below 2^20), 6 (real 1 thr), 8 (DCT 1e6), complex 2^23/2^24 1 thr,
    complex 2^17 12 thr, real 2^24 12 thr 1.46 / 1.53.
*   **Next candidate:** real 1e6 (gap 2): the D44 exception covers powers of two only; with D40's TwoPhaseMixed the
    inner FFT of 500,000 is threaded too - extend `parallelSplit` to it (needs D40 merged first, or stack on it).

### 10. 2026-12-04, complex 2^17 with 12 threads: software prefetch in TwoPhase's copies

*   **Profile** (`perf`, `c17.cpp`: 20,000 `fwd` of 2^17, 12 threads, master): `Pass<17>::run` 75% (kernels inlined),
    libgomp 18% (waiting). Inside `Pass::run` about 70% of the samples are the strided 64-byte copies (phase 1 gather
    from x with stride R, store to y with stride R; phase 2 store to x with stride M: 4-8 KiB, a new page per
    access); the scalar twiddle multiply of phase 2 only a few percent.
*   **Hypothesis:** the hardware prefetchers stop at page boundaries; prefetching PF rows ahead
    (`__builtin_prefetch`, read for the gather, write for the stores) hides the misses.
*   **Result: refuted, reverted** (branch deleted). 12 threads, 2 rounds against master, PF = 4 / 8 / 16: 2^17
    1.02-1.07 / 0.98 / 1.03-1.07, 2^18 1.02-1.08 / 1.04 / 1.01-1.08, 2^19 up to 1.10; only 2^16 (0.92-0.97) and 2^20 to
    2^22 (0.88-0.98) gained. The copies are bound by moving lines between cores, not by latency.
*   **Streak:** 1 iteration without a kept change.
*   **Next candidates:** fewer passes rather than faster copies: (a) the real FFT's input copy folded into the
    inner FFT's first gather (TwoPhase phase 1 can read x[2p], x[2p+1] directly - the copy was 3.3-3.7 ms of 16.8 at
    real 2^22); (b) complex 2^23 / 2^24 one thread (TwoPhase up to 2^22 only); (c) real 1e6 (needs D40).

### 11. 2026-12-04, real 2^20 to 2^23: TwoPhase reads the real input directly (D45)

*   **Idea:** fewer passes (iteration 10's lesson). The real FFT copied x into z = y + N/2 before the inner FFT (3.3-3.7
    ms of 16.8 at 2^22, 12 thr); TwoPhase reads its input only in phase 1, so it can gather from x itself.
*   **Change:** `FFT_IF::fwd0From(in, x, y)` (default false), TwoPhase implements it (`Pass::run` with separate input,
    `nullptr` in place - passing x twice broke `restrict`, GCC -Wrestrict), `FFT0::fwd0From` falls back to the SIMD
    copy, `RFFT::inner` uses it from 2^20. Branch `perf/rfft-direct-input` (9908da7), **stacked on D44**.
*   **First version** (every length, `memcpy` fallback): 12 thr real 2^17-2^19 fresh 1.05-1.08 (resident 0.66-0.75),
    DCT 2^17-2^19 1.08-1.22 (DCT writes rfft's input on one thread just before); 2^24 with 2 thr 1.08 (glibc memcpy
    of 64-128 MiB bypasses the cache). Fixed by the 2^20 threshold and the old SIMD copy loop.
*   **Result: kept.** vs D44: 12 thr real 2^20-2^23 0.62-0.90, DCT 0.66-0.91; 4 and 2 thr 0.71-0.96; 1 thr 0.98-1.02;
    below 2^20 and at 2^24 within 0.95-1.04 (same code). vs FFTW 12 thr real: 2^20 0.78 / 0.87, 2^21 0.78 / 0.69,
    2^22 0.94 / 0.92, 2^23 0.94 / 0.95, 2^24 1.48 / 1.55.
*   **Streak:** reset to 0.
*   **Next candidates:** real 2^24 12 thr (1.48 / 1.55: inner 2^23 is SixStep, TwoPhase stops at 2^22 - extend
    TwoPhase to 2^23/2^24, which also helps complex 2^23/2^24 with 1 thread, gap 7 rest); real 2^17-2^19 resident
    12 thr (2.1-2.6); real 1e6 (needs D40).

### 12. 2026-12-04, complex 2^23 / 2^24 and real 2^24: TwoPhase extended to 2^24 (D46)

*   **Probe** (TwoPhase allowed to 2^24, forced by tuning file): vs the built-in choice 0.40-0.49 (12 thr), 0.47-0.57
    (4 thr), 0.72-0.81 (1 thr); M = 2^11 and 2^12 within 0.02 except 2^24 one thread (2^12 better).
*   **Change:** `Shape<23>` (11, 4), `Shape<24>` (12, 4), `TWOPHASE_MAX_LOG` 24; default with 2+ threads. Branch
    `perf/twophase-2p24` (see git log), from master.
*   **Result: kept.** vs master: complex 2^23/2^24 0.37-0.53 (12 thr), 0.48-0.56 (4), 0.59-0.68 (2); real 2^24 0.63-0.79;
    DCT 2^24 0.83-0.91; 2^22 noise rechecked alone (0.90-1.01). vs FFTW 12 thr complex: 2^23 0.72 / 0.67, 2^24 0.69 / 0.64.
    Real 2^24 12 thr vs FFTW (master FFTW numbers of iteration 9): 1.07 / 1.08 on this branch alone; with D44/D45 lower.
*   **MERGE NOTE:** with D43 the one-thread rule (`log_N <= TWOPHASE_MAX_LOG`) extends to 2^23/2^24 automatically
    (probe 0.72-0.81 of DIF16, i.e. about 0.98-1.0 of FFTW) - recheck after merging.
*   **Streak:** 0.
*   **Next candidates:** real 2^17-2^19 resident 12 thr (1.8-2.6); real 1e6 (needs D40); complex 2^17 12 thr resident
    (1.8); single-thread real vs FFTW remeasure (gap 6).

### 13. 2026-12-04, integration of D38-D46, and real 2^20 with one thread

*   **Integration branch** `perf/integration` (local, for measurement only; 822f886): master + D38 ... D46 merged in
    order. Doc conflicts (decisions.md, benchmarks.md: every branch appends) resolved by a union merge (set in
    `.git/info/attributes` for these merges, removed afterwards). Code conflicts resolved: RFFT::setup uses
    `fft.setup(N/2, true)` and `selectAlgorithm(log_N - 1, true)` (D38 + D44); CFFT-19 text (D43 + D46); D43's test
    table extended to 2^23/2^24 with one thread; **D38's real-inner test expects TwoPhase at 2^23 since D46** (new
    merge note). Build and ctest pass. Raw data: `docs/benchmark-data/2026-12-04-ryzen3900x-linux/integration/`.
*   **Combined gap table** (OTFFT-avx2 / FFTW-measure, default sizes, fresh / resident, one run; >= 1.10 listed):
    12 threads: complex 65,536 0.77 / 1.14, complex 100,000 0.83 / **2.44**, real 65,536 0.64 / 1.54, real 100,000
    0.79 / **2.16**, real 262,144 0.73 / 1.54, real 1,000,000 **1.44 / 2.10**, DCT 1,000,000 1.32 / 1.36. Everything else
    at 12 threads <= 1.08 (complex 2^20 0.71 / 0.64, 2^22 0.71 / 0.68; real 2^20 0.90 / 0.80, 2^22 0.97 / 0.98).
    1 thread: real 2^20 **1.62 / 1.67**, real 2^22 1.28 / 1.32, real 1,000,000 1.39 / 1.34, real mixed 480-100,000
    1.11-1.45, real 2^18 1.16 / 1.06, complex mixed 480, 1,000, 3,000, 10,080, 1,000,000 1.14-1.46, complex 2^18
    1.05 / 1.13. DCT with one thread is ahead everywhere (0.40-0.87).
*   **Hypothesis:** real 2^20 with one thread (8.5 / 7.3 ms vs complex 2^19 alone 5.0 / 4.4 ms): TwoPhase for the
    inner 2^19 lets D45 skip the copy. Tuning-file probe looked like 0.91 / 0.93.
*   **Result: refuted** (branch `perf/rfft-serial-inner-2p19` deleted). Library A/B, 4 rounds alone: real 2^20 0.99 /
    0.99 (with the tuning file 1.01); real 2^21 (same code in all variants) moved 0.93-0.95 - noise of the 1-thread runs
    is +-5-10% here, the probe's 0.91 was a slow base round. TwoPhase at inner 2^17/2^18 one thread: 1.2-1.7x slower.
*   **Streak:** 1 iteration without a kept change.
*   **Next candidates:** (a) 12 threads, 65,536-262,144 resident and 100,000 (complex and real) - non-pow2 100,000 is
    below TwoPhaseMixed's threshold (250,000 / 4 threads); (b) real 1,000,000 12 thr 1.44 / 2.10 and DCT 1.32 (split
    serial for non-pow2 below 2^20, D44 limit; input copy not skipped for TwoPhaseMixed, D45 limit); (c) real 1 thread
    2^20 (copy + split = 3 ms of 8.5).

### 14. 2026-12-04, real and DCT 1,000,000 with 12 threads: threaded split for TwoPhaseMixed (D47)

*   **Cause:** with D40 + D44 the inner FFT of 500,000 is TwoPhaseMixed on all threads, but D44's threaded split covered
    powers of two only, so the split ran on one thread over data in all cores' caches.
*   **Change:** `parallelSplit` also when N is not a power of two and `useTwoPhaseMixed(N/2)`. Branch
    `perf/rfft-split-mixed` (see git log), **stacked on `perf/integration`**. (D47: the refuted iteration-13 change never
    got a number.)
*   **Result: kept.** vs integration, 3 rounds: real 1e6 0.58 / 0.68 / 0.82 (12 / 4 / 2 thr), DCT 1e6 0.74-0.92; 100,000
    unchanged. vs FFTW 12 thr: real 1e6 0.84 / 1.20, DCT 1e6 1.05 / 1.16.
*   **Streak:** reset to 0.
*   **Next candidates:** TwoPhaseMixed reads the input directly (D45 for D40); 12 thr 65,536-262,144 / 100,000
    resident (1.5-2.4); 1-thread real and mixed lengths (1.1-1.6).

### 15. 2026-12-04, real and DCT 1,000,000 with 12 threads: TwoPhaseMixed reads the input directly (D48)

*   **Cause:** after D47 the real FFT still copied the input into the output on one thread before TwoPhaseMixed's
    threaded phase 1 (D45 covered TwoPhase only).
*   **Change:** TwoPhaseMixed implements `fwd0From` (phase 1 gathers from `in`); `RFFT::inner` uses it also below 2^20
    when N is not a power of two and `parallelSplit` is set (that is when the inner FFT is TwoPhaseMixed). Branch
    `perf/mixed-direct-input`, stacked on `perf/rfft-split-mixed`.
*   **Result: kept.** vs D47, 3 rounds, fresh / resident: real 1e6 0.87 / 0.64 (12 thr), 0.87 / 0.68 (4), 0.89 / 0.78
    (2); DCT 1e6 0.88-0.92; 100,000 (unchanged code) 0.96-1.03. vs FFTW 12 thr: real 1e6 0.76 / 0.78, DCT 1e6
    0.95 / 0.96 - this gap is closed.
*   **Streak:** reset to 0.
*   **Next candidates:** 12 thr 65,536-262,144 resident and 100,000 complex / real (1.5-2.4, below TwoPhaseMixed's
    threshold); 1-thread real 2^20 / 2^22 and mixed lengths (1.1-1.6).

### 16. 2026-12-04, complex 100,000 with 12 threads, resident: TwoPhaseMixed from 100,000 with 8+ threads (D49)

*   **Cause:** mixed radix runs on one thread below 2^19 (D30); OTFFT resident (386 us) was no faster than fresh
    (415 us) while FFTW resident was 158 us. D40's prototype said "slower below 100,000 with 12 threads" (fresh only).
*   **Method:** one bench binary with a scratch environment switch for the rule (never committed), so the variants
    share the code. **Pitfalls hit:** the parallel builds of `build-perf` ran the PC out of memory twice (VS Code and
    then the GNOME session killed); `build-perf` is Ninja Multi-Config and builds Debug without `--config Release`,
    so the first A/B ran the old binary three times (void, discarded).
*   **Result: kept.** Branch `perf/twophasemixed-small` (stacked on `perf/mixed-direct-input`). Complex 100,000
    resident 0.71-0.77 (8 and 12 threads), fresh 0.95-1.03; complex 150,000 / 200,000 0.63-0.68; real 200,000
    0.69-0.86. Rejected: the bound with 4 threads (fresh 1.27) and 50,000 (real / DCT 100,000 up to 1.5x slower).
    100,003 looked 1.04-1.20 slower after other lengths in the same process, but alone it is 0.99 / 1.00 (its
    Bluestein pads to 2^18). vs FFTW 12 thr: complex 100,000 0.82 / ~1.8 (was 2.44) - still open.
*   **Streak:** reset to 0.
*   **Next candidates:** complex 100,000 resident still ~1.8 (TwoPhaseMixed's scalar twiddle multiply and gathers,
    D40 limit); real / DCT 100,000 resident (2.16; inner 50,000 too small for TwoPhaseMixed); 12 thr 65,536-262,144
    resident (pow2, 1.14-1.54); 1-thread real 2^20 / 2^22 and mixed lengths.

### 17. 2026-12-04, real 2^17 / 2^18 with 12 threads: inner TwoPhase again, now with the threaded split

*   **Hypothesis:** D38 excluded TwoPhase for the real FFT's inner 2^16 / 2^17 (1.4-1.9x slower) before D44 made the
    split threaded when the inner FFT is TwoPhase; together they might now win. Tested with a tuning file
    (`avx2 threaded 16/17 TwoPhase`; with 8+ threads the complex FFT already gets TwoPhase there, so only the real
    inner FFT changes), on the D49 bench binary, 3 rounds, 8 and 12 threads.
*   **Result: refuted** (no code change). Real 131,072 1.19-1.25 slower, 262,144 1.06-1.16, DCT 131,072 1.19-1.26;
    65,536 and 524,288 within noise. D38 stands. Data:
    `docs/benchmark-data/2026-12-04-ryzen3900x-linux/refuted-inner-twophase-2p17/`.
*   Also: D49's code comment was not updated in its commit; fixed in a follow-up commit on its branch.
*   **Streak:** 1 iteration without a kept change.
*   **Next candidates:** find where real 2^18 (580 us resident vs FFTW 376) spends its time (perf: inner DIF4 vs split
    vs copy) and FFTW's plan for it; complex 100,000 resident ~1.8 (TwoPhaseMixed's scalar twiddles); real / DCT
    100,000 resident.

### 18. 2026-12-04, real 2^18 with 12 threads: where the time goes (analysis, no change)

*   **Facts:** real 262,144 with 12 threads 578 us resident vs 676 with one thread: it barely uses threads. Its inner
    FFT of 2^17 is DIF4, whose OMP_THRESHOLD is 2^18, so it runs on one thread; split (no D44 for DIF4) and copy too.
*   **FFTW plan** (12 threads, scratchpad `plan.c`): `rdft2-ct-dit/16` - 16 real sub-transforms of 16,384 on 8 threads
    (`dft-thr-vrank>=1-x8`), then one serial radix-16 combining pass (`hc2c-direct-16`, `hc2cfdftv_16_avx`). No inner
    complex FFT + split.
*   **Probe** (one round, 12 threads, tuning files): complex 2^17 TwoPhase 560 fresh / 350 resident vs DIF4 (one
    thread) 454 / 402. TwoPhase wins only when the data is already spread over the cores; inside the real FFT the
    input copy (one thread, below 2^20) makes it "fresh", which is why iteration 17 lost. Direct input below 2^20 was
    already tried in D45 (fresh and DCT 1.05-1.22 slower). No cheap fix on this CPU.
*   **Found:** the `build` directory is a Debug build (`CMAKE_BUILD_TYPE=Debug`), not Release as in AGENTS.md: the
    ctest runs of this loop tested Debug. Release ctest of D49's branch rerun in a scratch build directory.
*   **Streak:** 2 iterations without a kept change.
*   **Next candidate:** complex 100,000 resident (~1.8x): profile TwoPhaseMixed (scalar twiddle multiply and gathers,
    D40 limit). If that gives nothing: STOP (3 in a row).

### 19. 2026-12-04, complex 100,000 with 12 threads, resident: balanced work split in TwoPhaseMixed

*   **Profile** (perf, 12 threads, in-place repeats): 67% in TwoPhaseMixed's own code - the hot instructions are the
    16-byte strided loads / stores of the gathers and scatters (memory traffic between cores, not arithmetic; the
    twiddle multiply is not hot), about 11% in the mixed radix kernels, 17% waiting in libgomp. 100,000 = 400 x 250 in
    strips of 4: 100 and 63 strips for 12 threads (9 vs 8.3, 6 vs 5.25 per thread).
*   **Hypothesis:** split each phase into equal contiguous ranges of columns (granularity G, strips of 4 inside, a
    short last strip) instead of `omp for schedule(static)` over whole strips. Scratch switch for G (4 = as before).
*   **Result: refuted** (branch deleted). G = 2: complex 100,000 resident 0.92 with 12 threads (rounds 0.88-1.00), 0.99
    with 8; complex 1,000,000 resident 1.09-1.21 slower with 4 and 8 threads (its strips were balanced already; the
    misaligned ranges share cache lines). G = 1 worse everywhere (up to 1.23). Data:
    `docs/benchmark-data/2026-12-04-ryzen3900x-linux/refuted-twophasemixed-balance/`.
*   **Streak:** 3 iterations without a kept change -> **STOP**.

### 20. 2026-12-04, after the stop: prototype of a real-input first pass (FFTW-style decimation in time)

Started on request after the summary above, as the "larger design change" named there.

*   **Idea** (from FFTW's `rdft/ct-hc2c.c` and `rdft/ct-hc2c-direct.c`, ideas only): read the N real values as
    h = N/2 complex values, split them into P = 8 sequences of m = h/8 (gather `B_j[t] = z[j + 8t]`), run 8
    independent complex FFTs of length m (OTFFT's own plans), then one pass over the columns k1 and m-k1 that does the
    twiddles, a radix-8 DFT and the real/complex split together and writes all N outputs. No inner FFT of N/2 and no
    separate split pass.
*   **Prototype:** scratchpad `rdit/rdit.cpp` (AVX2 intrinsics, linked against `libotfft.a`, FFTW r2c with
    `FFTW_PATIENT` in the same program, median of 3 alternating rounds). Max error against OTFFT's real FFT 3e-16.
*   **Pitfalls found:** the 8 sequences and the 32 output streams lie a power of two apart: padding the sequences by
    4 values and buffering the outputs in blocks of 32 columns cut the combining pass by a third. One shared
    `ComplexFFT` object for parallel sub-FFTs gave wrong results (shared work buffer): one work area per sequence.
    Non-temporal stores help from 2^20 (output beyond the L3) and hurt below it.
*   **Result, 12 threads** (OTFFT / FFTW and prototype / FFTW, resident / fresh):

    | N | OTFFT today | prototype | prototype / OTFFT |
    | --- | --- | --- | --- |
    | 65,536 | 1.87 / 1.55 | 1.32 / 1.02 | 0.71 |
    | 100,000 | 1.67 / 1.28 | 1.06 / 0.81 | 0.63 |
    | 262,144 | 1.60 / 1.25 | 0.90 / 0.72 | 0.56 |

    From 2^20 with 12 threads it loses (1.2-1.3x OTFFT's TwoPhase path: only 8 of 12 threads in the sub-FFTs, and the
    gather is memory traffic).
*   **Result, 1 thread:** 1.4-1.5x slower than OTFFT below 2^20 (gather and combining pass cost more than they save);
    2^20 0.68-0.83, 2^22 0.69-1.02 of OTFFT, still 1.55-1.66x FFTW. Not worth it on one thread without FFTW's strided
    sub-FFTs (no gather) and a radix-16 combine.
*   **Decision:** build it into the library for 2+ threads below 2^20 only, as D50 (branch `perf/real-dit`).

### 21. 2026-12-07, D50 in the library (branch `perf/real-dit`): A/B with otfft_bench

*   **Code:** class `RealDIT` (`src/otfft_algo_realdit.cpp`), used by `RFFT`'s forward functions with 2+ threads
    (AVX2 / AVX-512) for N = 2^15 to 2^19, N a multiple of 32; the sub-FFTs are planned for one thread
    (`FFT0::setup(n, realInner, oneThread)`). New test suite `otfft_realdit_test` (whole spectrum, 2 to 12 threads,
    thread-count change, round trip); Release ctest passes.
*   **A/B:** master `b039176` against the branch, both built the same way in scratch directories, OTFFT-avx2 only,
    real + DCT from 2^15, 3 alternating rounds, 12 / 4 / 2 threads. Data: `docs/benchmark-data/
    2026-12-04-ryzen3900x-linux/refuted-real-dit/`. New over base, fresh / resident:

    | N | 12 threads | 4 threads | 2 threads |
    | --- | --- | --- | --- |
    | real 32,768 | 2.04 / 1.58 | 1.82 / 1.39 | 1.93 / 1.67 |
    | real 65,536 | 1.03 / 0.74 | 1.04 / 0.76 | 1.14 / 0.96 |
    | real 100,000 | 1.29 / 0.92 | 1.15 / 0.94 | 1.42 / 1.22 |
    | real 131,072 | 1.29 / 0.93 | 1.47 / 1.08 | 1.61 / 1.38 |
    | real 262,144 | 1.09 / 0.79 | 1.28 / 0.99 | 1.46 / 1.32 |
    | real 524,288 | 1.08 / 0.79 | 0.92 / 0.88 | 0.80 / 0.82 |
    | DCT 32,768 to 262,144 | 1.18 to 2.21 | 1.20 to 2.04 | 1.57 to 2.54 |

    Lengths from 2^20 (code unchanged) moved by up to +-12% between rounds (process state).
*   **Why the prototype looked better:** its "fresh" input came from main memory (rotating buffers). otfft_bench's
    fresh input is written by the calling thread just before the call (D37), so it sits dirty in one core's cache;
    eight threads gathering it pull it across the CCXs. The old path reads it on that one thread. The DCT is the same
    case twice: its reordering writes the real FFT's input on one thread, and its post-processing reads the output
    (written by all threads) on one thread. Below 65,536 the three barriers of the parallel region cost more than
    the transform.
*   **Verdict under the loop's rule** (>= 5% faster on the target, <= 3% slower elsewhere): **not kept as is**. It
    wins only with the input in the cache (12 threads: 0.74 to 0.93) and loses with input just written by one
    thread and in the DCT.
*   **Result: refuted** (user decision 2026-12-07). No Dn entry, spec or benchmarks.md section. The code stays on
    branch `perf/real-dit` (committed, not merged) as a reference. A later attempt would have to avoid moving input
    written by one thread across the cores before the sub-FFTs, e.g. sub-FFTs that read the input with a stride (as
    FFTW does) started on the calling thread's CCX, and keep the DCT on the old path.

### 22. 2026-12-07, RealDIT with one thread (D50, branch `perf/real-dit-serial`)

*   **Hypothesis:** what sank iteration 21 (input moved between cores) cannot happen with one thread, and the
    prototype was 0.68 to 0.83 of OTFFT at 2^20 with one thread and streaming stores.
*   **Change:** RealDIT for one thread only, streaming stores from 2^20; A/B rule 2^19 to 2^24, N a multiple of 32.
*   **Result (3 rounds, new / master, fresh / resident):** real 2^20 0.83 / 0.77, 2^21 0.87 / 0.88, 2^22 0.84 / 0.84;
    DCT 0.87 to 0.91. Slower: 2^19 1.21 to 1.26, 1,000,000 1.16 to 1.28, real 2^23 and 2^24 1.03 to 1.13. Rule
    narrowed to N = 2^20, 2^21, 2^22. Against FFTW: real 2^20 1.25 / 1.21, 2^21 1.15 / 1.18, 2^22 1.19 / 1.21 (were
    1.51 / 1.56, 1.32 / 1.35, 1.41 / 1.44).
*   **Kept** as D50: test suite `otfft_realdit_test`, spec RFFT-11, `docs/benchmarks.md` section, Release ctest
    passes. Data: `docs/benchmark-data/2026-12-04-ryzen3900x-linux/real-dit-serial/`.
*   **Next candidates:** the remaining one-thread gap (1.15 to 1.25) needs sub-FFTs that read the input with a stride
    and a radix-16 combine; 2^23 / 2^24 for the DCT only.

### 23. 2026-12-08, D50 on a second CPU (Core Ultra 7 268V)

*   **Question:** does D50 hold on a CPU with a different cache (12 MiB L3, no CCX split)? The streaming stores from
    2^20 were tuned on the 3900X.
*   **Test:** master before (`a75c0c5`) and after D50 (`6f6828a`), same arguments as iteration 22, 3 alternating
    rounds, one thread pinned. Two builds on the same notebook: GCC 15.2.0 under WSL 2 (with FFTW) and MSVC 19.44
    on Windows (pinned to a performance core by its CPU-set efficiency class).
*   **Result (new / master, fresh / resident, WSL; Windows):** real 2^20 0.95 / 0.98; 1.04 / 1.04. 2^21 0.85 / 0.83;
    0.86 / 0.86. 2^22 0.76 / 0.66; 0.69 / 0.67. DCT 2^20 0.97 / 1.07; 1.02 / 1.02, 2^21 and 2^22 0.84 to 0.95.
    Unchanged lengths 0.92 to 1.08 (noise). Against FFTW (WSL): real 2^21 1.44 / 1.27 -> 1.22 / 1.14, 2^22 1.69 /
    1.83 -> 1.28 / 1.22, 2^20 unchanged at 1.46 / 1.50.
*   **Conclusion:** D50 kept as it is: 2^21 and 2^22 hold on both CPUs, 2^20 gains 17 to 23% on the 3900X and is
    neutral (within the noise, at most 4% slower with MSVC) on Lunar Lake. Noted in D50 ("Limit", "Revisit when").
    Data: `docs/benchmark-data/2026-12-08-coreultra7-268v/`, `docs/benchmarks.md` "Second CPU".
*   **Pitfalls:** the Windows bench prints "optimised build: NO" with MSVC (it tests GCC's `__OPTIMIZE__`); the
    build was Release. (Fixed 2026-12-19: with MSVC the bench now goes by `NDEBUG` and `_DEBUG`.) Windows PowerShell 5.1 writes `Tee-Object` files as UTF-16 and formats numbers in the
    user's locale; the filed `windows/summary.txt` was recomputed from the CSVs.

### 24. 2026-12-08, one-thread gap scan; TwoPhase and the physical memory layout (D51)

*   **Scan** (master `712a68c`, one thread, all sizes from n = 4): largest gaps complex 2^24 1.66 / 1.70, real 2^24
    1.70 / 1.76, real 2^23 1.34 / 1.38; complex 2^23 1.05. (Complex 2^23 / 2^24 had been closed since D43 + D46.)
    `--sizes pow2all` with the real FFT crashes at n = 2 (known, `createRealFFT(2)`); scan from `--min-n 4`.
*   **Finding:** complex 2^24 with one thread took 262 ms in a test program, 480 to 736 ms in `otfft_bench`. Not page
    faults (they are in setup and the PocketFFT reference). Profile: the gather/scatter code of `Pass<24>::run` took
    9x the cycles of the kernels in the benchmark, 3x in the test program. A test program that first scatters 2 GiB of
    free memory: TwoPhase 2^22 58 -> 227 ms, 2^24 230 -> 1,250 ms; FFTW 60 -> 67 ms and 266 -> 286 ms (same buffer, same
    pages). DIF16 on scattered memory: 2^22 89 ms, 2^24 337 ms; SixStep as slow as TwoPhase. FFTW's plan at 2^22 (one
    thread): `dft-ct-dit/2048` with `dftw-genericbuf/64` and an in-place tiled square transpose (`ip-sq-tiledbuf`):
    64 columns per strided pass, about 1 KB per page visit; TwoPhase's strips of C = 4 make it 64 bytes.
*   **Pitfall:** the scattering tests left the machine's free memory scattered: afterwards plain runs were slow too
    (complex 2^22 57 -> 192 ms). Without root the machine cannot be compacted; `--contiguous` brings back part of it.
*   **Change:** `otfft_bench --fragment GIB` and `--contiguous` (D51), branch `perf/bench-fragment`.
*   **Grid** (both states, 1 and 12 threads, OTFFT, FFTW and DIF16 at 2^22 to 2^24 with one thread): `docs/benchmarks.md`
    "Scattered and contiguous physical memory (D51)". One thread: TwoPhase 1.8 to 2.05x slower when scattered from
    2^21; DIF16 0.66 / 0.70 of TwoPhase at 2^23 / 2^24 even with `--contiguous`, 0.28 to 0.45 scattered. 12 threads:
    OTFFT 1.3 to 1.6x slower when scattered, OTFFT / FFTW from 0.67-0.86 to 0.90-1.14.
*   **Next:** one thread at 2^23 and 2^24 back to DIF16 (user's decision: not 2^22, where TwoPhase wins on a clean
    machine); later a TwoPhase with buffered batches of columns (as FFTW's `dftw-genericbuf`).

### 25. 2026-12-08, DIF16 with one thread at 2^23 and 2^24 (D52)

*   **Hypothesis:** from the D51 grid, DIF16 beats TwoPhase with one thread at 2^23 and 2^24 in both memory states.
*   **Change:** `SERIAL_TWOPHASE_MAX_LOG` = 22, DIF16 above it with one thread (AVX2, AVX-512). Branch
    `perf/serial-dif16-large`, on `perf/bench-fragment`.
*   **Result: kept.** 3 alternating rounds, both states: complex 2^23 0.65 to 0.67 contiguous, 0.33 / 0.34 scattered;
    2^24 0.68 / 0.69 and 0.26 / 0.27; real 2^24 0.55 / 0.56 and 0.33 / 0.34; DCT 2^24 1.01 and 0.51 / 0.52. Unchanged
    lengths 0.97 to 1.01, except real 2^23 contiguous 1.05 / 1.06 (same code in both binaries). Load average 1.8 at the
    start (after the builds). `docs/benchmarks.md` "DIF16 with one thread at 2^23 and 2^24 (D52)".
*   **Next:** TwoPhase with buffered batches of columns (FFTW's `dftw-genericbuf/64`), for several threads and for one
    thread at 2^20 to 2^22.

### 26. 2026-12-08, after a reboot: the cause is L2 set conflicts (D53)

*   **Check after reboot:** complex 2^22, one thread: 54 ms without an option, 129 ms with `--contiguous`, 263 ms with
    `--fragment 8`. `--contiguous` was the slow case on a fresh machine, against D51's explanation.
*   **Counters** (test program, 2^22): TLB misses 3.2 M in every state; L2 misses 4.5 / 5.7 / 8.9 / 14.5 M (none /
    random half / contiguous / every other page), cycles in step. Cause: TwoPhase's columns are a power of two apart
    (32 to 64 KB); the L2 is physically indexed, so contiguous memory puts a column's accesses in the same few sets.
*   **Change:** `otfft_bench --scatter GIB` (a random half of the pages given back), comments of the other two options
    corrected (branch `perf/bench-scatter`).
*   **Grid** (4 states, 1 and 12 threads, 2 rounds; TwoPhase forced at 2^23 / 2^24; FFTW with `--scatter`):
    `docs/benchmarks.md` "Physical page layout: the cause and a random state (D53)". With random pages TwoPhase needs
    0.69 to 0.71 of DIF16's time at 2^23 / 2^24, so D52 costs 41 to 46% there; with contiguous or every-other pages D52
    gains 1.5 to 3.8 times. Kept D52 for its robustness (user's decision); D51 and D52 marked.
*   **Next:** TwoPhase without the conflicts: pad its own work array (the rows of y) and / or wider strips; measure in
    all four states; then revisit D52.

### 27. 2026-12-08, TwoPhase with wider strips for one thread: inconclusive

*   **Hypothesis:** TwoPhase's strips of C = 4 columns read and write one 64-byte line per strided row; wider strips put
    several lines of a row into the same strip and should depend less on the physical page layout (D53).
*   **Prototype** (TwoPhase's two passes with C, M and padding of the work array as parameters, same buffers for all
    variants in one process, four states as in D53, 2 rounds; error <= 1.2e-15 against the library). One thread,
    geometric mean over states and rounds, ms: 2^21 library 34.8, C = 8 27.0, C = 16 27.5; 2^22 82.4 / 60.8 / 58.8;
    2^23 (library DIF16) 171.2, C = 16 118.5; 2^24 411.5 (DIF16), C = 16 331.6 (worst run 769 against 590). Padding the
    work array's rows: no gain. 12 threads: C = 16 1.0 to 1.06 of C = 4 (tiles of 0.5 to 1 MiB per thread crowd the
    L3), so only one-thread plans were changed.
*   **Change** (branch `perf/twophase-serial-strips`, local only): plans made with one thread get C = 16 from 2^21
    (`SerialShape`), and TwoPhase again at 2^23 and 2^24 with one thread (D52 undone); tests for the strip width.
*   **A/B** (master `3551859` against the branch, one thread pinned, 3 alternating rounds per state, complex / real /
    DCT from 2^20, resident; new / master per round):
    *   no option: complex 2^21 0.83-0.88, 2^22 0.81-0.86, 2^23 0.62-0.63, 2^24 0.67-0.74; real 2^24 0.65-0.67
    *   contiguous: complex 2^21 0.39-0.40, 2^22 0.65, 2^23 0.71, 2^24 0.60-1.05
    *   every other page: complex 2^21 0.37-0.41, 2^22 0.30-0.51, 2^23 1.09-1.21, 2^24 1.14-1.93
    *   random half (`--scatter`): complex 2^21 1.12, 2^22 1.42-1.44, 2^23 1.53-1.54, 2^24 2.13-2.17; real 2^23 and
        2^24 1.38-1.41
    *   geometric mean over all states and rounds: complex 2^21 0.62, 2^22 0.76, 2^23 0.94, 2^24 1.11; real 2^23 0.74,
        2^24 0.89; DCT 2^23 0.64, 2^24 0.72. 12 threads (one round, code path unchanged): 0.93 to 1.06 without an
        option, 0.96 to 1.37 with `--scatter`.
*   **Cross-check:** master, the branch and the branch with its tiles on 2 MiB huge pages (`madvise`), run once more
    one after another: with `--scatter` the branch was now fast (complex 2^24 240 ms) and the huge-page variant slow
    (691 ms); with `--contiguous` the branch was slow at 2^23 / 2^24 (245 / 706 ms) where the A/B had 0.71 / 0.62.
*   **Result: inconclusive, not kept.** At 2^23 and 2^24 with one thread, the physical addresses a process gets decide
    more than the strip width: the options fix the kind of layout, not the addresses, and the same binary in the same
    state moved by up to 3x between processes. The A/B misses the keep rule in the random state (up to 2.2x slower).
    D52 (DIF16 at 2^23 / 2^24) stays. Data: `docs/benchmark-data/2026-12-08-ryzen3900x-linux/twophase-wide-strips/`
    (`ab/`: the A/B; `hugepage-tiles/`: the cross-check; `prototype/`: source and output).
*   **Lesson for measuring:** one-thread timings of TwoPhase from 2^21 need many processes per variant (not 2 or 3), or
    a fixed physical layout, before a decision.
*   **Next (if revisited):** a design without power-of-two strides on the caller's array, as FFTW's buffered batches of
    64 columns; strips of 16 only at 2^21 / 2^22 (large gains in 3 of 4 states) with many more rounds.

### 28. 2026-12-09, a harness for A/B over many processes (D55)

*   **Why:** iteration 27 was decided by the physical addresses of 3 processes per variant, not by the change.
*   **Change:** `benchmarks/ab.py` (branch `bench/ab-harness`): K fresh processes per variant and state, random order,
    per state the ratio of medians with a 95% bootstrap interval, the chance of being faster, the spread, the
    processes needed for +-2.5%, and a verdict with the keep rule's limits. Tested with a simulated bench (log sd 0.25,
    a true ratio of 0.85): 12 processes per variant gave intervals of about 0.6 to 1.05, verdict unclear, and an
    estimate of about 500 to 1,100 processes for +-2.5%.
*   **A/A run** (master `46979b6` against itself, freshly started machine, one thread pinned, complex 2^21 to 2^24
    resident, 20 processes per variant and state, 60 minutes): with `--scatter` and `--contiguous` all 8 rows "same"
    (ratios 0.998 to 1.005, intervals within 0.992 to 1.011); without an option 2^22 and 2^24 "unclear" (the machine
    drifted during the run: 2^24 at about 330 or 455 ms, faster in later rounds, in both variants alike). The first
    estimate of the processes needed (from the standard deviation) was 10 to 100 times too high; now scaled from the
    interval. Data: `docs/benchmark-data/2026-12-09-ryzen3900x-linux/aa-run/`.
*   **Lesson:** decide on `--scatter` and `--contiguous` with about 20 processes per variant; `none` is a check only.
*   **Next:** re-run iteration 27 (strips of 16 for one thread, `perf/twophase-serial-strips`) with the harness, or
    move on to another gap.

### 29. 2026-12-12, strips of 16 for one thread at 2^21 and 2^22 (D56)

*   **Re-run of iteration 27 with the harness** (2026-12-10; branch as in iteration 27, against master `a573267`, 20
    processes per variant and state, `--scatter` / `--contiguous`, one thread pinned, complex / real / DCT from 2^20,
    resident): complex 2^21 0.900 / 0.398, 2^22 0.870 / 0.657 (faster in both states); 2^23 1.549 / 0.702, 2^24
    2.157 / 0.622, real 2^24 1.421 / 0.616 (TwoPhase instead of DIF16: much slower with random pages). Narrow
    intervals this time: the harness settles what 3 rounds could not.
*   **Change:** strips of 16 only at 2^21 and 2^22 (`SERIAL_WIDE_MAX_LOG` = 22), D52 kept.
*   **Confirmation** (2026-12-12, freshly started machine, same setup): complex 2^21 0.896 / 0.400, 2^22 0.872 /
    0.655, real 2^23 0.936 / 0.671, DCT 2^23 0.912 / 0.541, every other row "same" (DCT 2^24 contiguous "unclear",
    0.997). Passes the keep rule.
*   **Result: kept** (D56, spec CFFT-25, `docs/benchmarks.md`, "TwoPhase with strips of 16 for one thread (D56)").
    Data: `docs/benchmark-data/2026-12-12-ryzen3900x-linux/twophase-strips/`.
*   **Next:** 2^23 and 2^24 with one thread stay at DIF16, 1.39 to 1.43 times FFTW (D53); closing that needs a
    TwoPhase without power-of-two strides on the caller's array (buffered batches of columns).

### 30. 2026-12-12, non-temporal stores in TwoPhase for one thread (D58); a flaw in the bench (D57)

*   **Hypothesis:** TwoPhase's strided rows are whole 64-byte lines that are not read again in the phase; plain
    stores read each line first and keep it in the L2, where the power-of-two stride piles the lines into a few sets
    (D53). Non-temporal stores skip both, and might make TwoPhase robust enough for 2^23 and 2^24 with one thread
    (DIF16 there is 1.4 times FFTW).
*   **Quick check** (one process each, TwoPhase forced at 2^23 / 2^24): `--scatter` 2^21 to 2^24 0.84 to 0.95 of plain
    stores, `--contiguous` 0.68 to 0.91.
*   **First A/B** (12 processes, base / streamed / streamed + TwoPhase at 2^23 and 2^24): the two streamed variants
    ran the same code at 2^21 and 2^22 but took 26.0 / 64.7 and 20.4 / 37.3 ms. Cause: glibc's dynamic mmap
    threshold put the arrays into memory of earlier lengths, so each command line had its own heap history; a
    `--scatter` seed made no difference. Fixed in the bench (D57).
*   **A/B with D57:** streamed stores with `--scatter` complex 2^20 0.852, 2^21 0.892, 2^22 0.879, real 2^23 0.876;
    with `--contiguous` faster or unclear, none slower. TwoPhase at 2^23 / 2^24: `--scatter` 0.650 / 0.660, but
    `--contiguous` 2^23 1.351.
*   **Result: kept** (D58, CFFT-26), one thread from 2^20, aligned arrays only. D52 stays. Data:
    `docs/benchmark-data/2026-12-12-ryzen3900x-linux/twophase-streamed-stores/`.
*   **Lesson:** A/Bs need identical allocation histories; D55 and D56 ran without D57 (D56's numbers agree with the
    base of this A/B).
*   **Next:** 2^24 alone with TwoPhase (more processes on `--contiguous`); streamed stores with several threads from
    2^20.

### 31. 2026-12-12, D56 re-checked with the fixed bench (D57)

*   **Why:** D56's A/B ran before D57, when each variant's heap history could decide its layout.
*   **A/B** (master `8c0d97b` against the same source with strips of 4 at 2^21 / 2^22, 16 processes per variant and
    state): `--scatter` complex 2^21 0.886, 2^22 0.859, real 2^23 0.887, DCT 2^23 0.937; `--contiguous` 2^22 0.847,
    real 2^23 0.926, DCT 2^23 0.544, 2^21 unclear (1.078, spread 2.8); none slower.
*   **Result:** D56 holds with random pages; its contiguous gain at 2^21 is unconfirmed. Data:
    `docs/benchmark-data/2026-12-12-ryzen3900x-linux/twophase-strips/ab-recheck-d57/`.
*   **Next:** TwoPhase at 2^24 alone with one thread; streamed stores with several threads from 2^20.

### 32. 2026-12-12, non-temporal stores in TwoPhase for several threads (D59)

*   **A/B** (12 threads, master `4e0320c` against streaming from 2^20 with every thread count, 20 processes per
    variant and state, fresh and resident): complex 2^21 to 2^24 0.71 to 0.94 with `--scatter`, 0.70 to 0.89 with
    `--contiguous`; real 2^22 to 2^24 0.79 to 0.92; DCT same; but complex 2^20 1.17 / 1.74 slower with `--scatter`
    (its arrays fit in the L3 of 12 threads).
*   **Result: kept from 2^21** (D59, CFFT-26). Data:
    `docs/benchmark-data/2026-12-12-ryzen3900x-linux/twophase-streamed-stores/ab-12-threads/`.
*   **Next:** TwoPhase at 2^24 alone with one thread; the 12-thread gaps against FFTW, re-measured with D57 to D59.

### 33. 2026-12-12, gap snapshot against FFTW after D57 to D59

*   **Run:** one process per library and thread count on master `dc8b2eb`, `--scatter`, complex / real / DCT, all
    powers of two, smooth and prime lengths, fresh and resident (FFTW's planning: 36 and 49 minutes per process).
    Table: `docs/benchmarks.md`, "Gap snapshot against FFTW after D57 to D59".
*   **Closed:** 12 threads from 2^20 (complex 0.48 to 0.83, real 0.73 to 0.96); the DCT from 1,000 with one thread
    (0.19 to 0.74); complex 2^20 to 2^22 with one thread (0.79 to 0.83).
*   **Open, ranked** (OTFFT / FFTW, worst of fresh / resident):
    *   12 threads, resident, middle lengths: complex 32,768 2.44, 100,000 2.05, 131,072 and 524,288 1.50; real
        65,536 and 100,000 2.22, 131,072 to 524,288 1.60 to 1.64, 32,768 1.33 (fresh below 1.10 except real 65,536)
    *   1 thread: real 2^24 1.54, complex 1,000,000 1.48, complex 2^23 / 2^24 1.42 / 1.37 (DIF16, D52), real 2^19
        to 2^22 1.24 to 1.38, real 1,000,000 1.34, complex 262,144 1.30, real 100,000 1.25
    *   1 thread, small and smooth lengths: real 480 1.51, 10,080 1.31, 3,000 1.30, complex 480 to 3,000 1.29 to 1.31
*   **Next:** the one-thread real FFT at 2^19 to 2^22 and 2^24 (largest group, one code path each), or complex
    1,000,000 with one thread.

### 34. 2026-12-12, the one-thread real FFT of 2^22 leaves RealDIT (D60)

*   **Hypothesis:** D50 compared RealDIT with an inner TwoPhase that D56 and D58 have since made faster; at 2^22
    (inner 2^21) and maybe 2^21 the inner FFT now wins.
*   **A/B** (one thread, master `45021e2` against RealDIT switched off, 20 processes per variant and state): real
    2^22 0.88 to 0.90 with `--scatter`, 0.70 to 0.73 with `--contiguous`; real 2^21 same / 0.86 to 0.89 but DCT
    2^21 1.045 slower with `--scatter`; real 2^20 1.15 to 1.48 slower.
*   **Result: kept for 2^22** (D60, RFFT-11). Data: `docs/benchmark-data/2026-12-12-ryzen3900x-linux/realdit-vs-twophase/ab/`.
*   **Next:** real 2^19 and 2^20 with one thread (1.24 to 1.38 against FFTW), real 2^24 (inner DIF16), or complex
    1,000,000.

### 35. 2026-12-12, complex 1,000,000 with one thread: TwoPhaseMixed (D61)

*   **Hypothesis:** with one thread, 1,000,000 ran on the mixed radix class, whose two arrays (32 MB) exceed the L3;
    TwoPhaseMixed transforms factors of about 1,000 in the cache.
*   **Probes** (single processes): TwoPhaseMixed wins from 540,000 to 2,500,000 (0.62 to 0.91), loses up to
    512,000 (1.15 to 1.82) and from 2,880,000 (1.03 to 1.16).
*   **A/B** (20 processes per variant and state): complex 1,000,000 0.79 / 0.80 with `--scatter`, 0.77 / 0.76 with
    `--contiguous`; unchanged lengths same.
*   **Result: kept** for 2^19 < N <= 2,500,000 (D61, CFFT-22). Against FFTW this should bring complex 1,000,000 from
    1.48 to about 1.15 (not measured). Data:
    `docs/benchmark-data/2026-12-12-ryzen3900x-linux/twophasemixed-one-thread/`.
*   **Next:** the upper edge at 2.5 to 2.9 million (non-temporal stores in TwoPhaseMixed?); real 2^19 / 2^20 and
    2^24 with one thread.

### 36. 2026-12-12, non-temporal stores in TwoPhaseMixed (D62)

*   **Hypothesis:** as in D58 / D59, streaming TwoPhaseMixed's strided rows saves reading lines that are fully
    overwritten; it may also explain D61's upper edge at 2.5 million.
*   **Probes:** one thread: streaming y 0.88 at 750,000 / 1,000,000 but 1.07 at 600,000, neutral from 1,500,000;
    streaming x only hurts. 12 threads: y 0.86 to 0.93 at 100,000 to 2,000,000; x 2.1 times slower where the result
    stays in the caches, 0.83 to 0.85 from 3,000,000.
*   **A/B** (streaming y, 20 processes per variant and state): 12 threads resident complex 100,000 0.88, complex
    1,000,000 0.90 / 0.92, real 1,000,000 0.93, fresh same; one thread complex 1,000,000 0.89 / 0.92 resident.
*   **Result: kept for several threads** (D62, CFFT-27); one thread rejected (its gain is limited to the
    benchmark's length). D61's upper edge stays unexplained. Data:
    `docs/benchmark-data/2026-12-12-ryzen3900x-linux/twophasemixed-streamed-stores/`.
*   **Next:** real 2^19 / 2^20 and 2^24 with one thread; the 12-thread middle lengths with a resident input.

### 37. 2026-12-13, gap snapshot against FFTW after D60 to D62

*   **Run:** as iteration 33, on master `bd4d48d` after a reboot. Table: `docs/benchmarks.md`, "Gap snapshot against
    FFTW after D60 to D62".
*   **Confirmed:** complex 1,000,000 with one thread 1.48 to 1.16 (D61); real 2^22 with one thread 1.29 to 1.11
    (D60); with 12 threads complex 100,000 2.05 to 1.78 and real 1,000,000 1.14 to 0.95 (D62).
*   **Noise:** five 12-thread middle lengths came out 10 to 27% worse with OTFFT's times unchanged; FFTW was faster
    in this run.
*   **Open, ranked** (OTFFT / FFTW, worst of fresh / resident):
    *   12 threads, resident, middle lengths: complex 32,768 2.70, 131,072 1.90, 100,000 1.78, 524,288 1.64; real
        65,536 and 100,000 2.34 to 2.35, 524,288 1.76, 131,072 1.71, 262,144 1.58, 32,768 1.29
    *   1 thread: real 2^24 1.55, complex 2^23 / 2^24 1.42 / 1.38 (DIF16, D52), real 2^19 to 2^21 1.23 to 1.38,
        real 1,000,000 1.34, real 100,000 1.21
    *   1 thread, small and smooth lengths: complex 1,000 and 3,000 1.29 to 1.30, real 1,000 to 16,384 1.10 to 1.29
*   **Next:** unchanged from iteration 36; the work is paused.

### 38. 2026-12-13, non-temporal stores in the real FFT's split: refuted

*   **Why:** the snapshot of iteration 37 shows the one-thread real FFT costing 22 to 27% more than OTFFT's complex
    FFT of N/2 (2^20: 5.11 against 4.11 ms; 2^24: 188 against 154 ms), FFTW's at most 9% more. The split pass after
    the inner FFT is the difference.
*   **Hypothesis:** the split writes the lower half of `y` and the mirrored upper half (D44) with plain stores; at
    2^22 to 2^24 each write first reads its cache line. Streamed stores (as D58) would save that traffic.
*   **Prototype:** `_mm_stream_pd` for the four stores of the split from 2^20, behind an environment switch.
    Note: the split runs its OpenMP loop from `OMP_THRESHOLD` (2^16 with AVX2) whatever the thread count
    (`parallelSplit`), so with one thread the threaded loop is the one that runs; a first probe that changed only
    the serial loop measured nothing.
*   **Probe:** one thread pinned, `--kinds real,dct --min-n 4194304`, `--scatter 8` and `--contiguous`, 3 processes
    per variant and state. Streamed / plain: real 2^22 to 2^24 0.980 to 1.010 (no change); DCT 1.040 to 1.072
    (slower: the DCT reads the real FFT's output right after the split, which the streamed stores have pushed out of
    the cache).
*   **Result: refuted**, not kept. The split is not limited by reading the lines it writes. Closing the gap needs the
    split folded into the inner FFT's last pass, as FFTW's `rdft/ct-hc2c.c` does (an idea only): a larger redesign,
    with RealDIT (D50) as the existing attempt at 2^20 and 2^21.

### 39. 2026-12-13, FourStep for one thread at 2^23 and 2^24 (D63)

*   **Why:** complex 2^23 and 2^24 with one thread were 1.42 / 1.38 times FFTW's time (DIF16, D52), and the real FFT
    of 2^24 1.55 through its inner 2^23. TwoPhase failed there on contiguous pages (D53, iteration 30).
*   **Hypothesis:** a four-step FFT whose strided pass only does short FFTs (2^10 values, a tile of 256 KB) and whose
    long FFTs run on contiguous rows of the work array that fit in the L2 avoids both DIF16's six passes over the
    array and TwoPhase's L2 set conflicts.
*   **Prototype** on the public API (`prototype.cpp` in the data folder): 0.63 / 0.52 of DIF16's time with contiguous
    pages, 0.70 / 0.68 with pages in random order, at 2^23 / 2^24.
*   **A/B:** 20 processes per variant and state, one thread pinned. FourStep / master, resident, scatter and
    contiguous: complex 2^23 0.641 and 0.735, 2^24 0.627 and 0.551; real 2^24 0.728 and 0.585; DCT 2^24 0.837 and
    0.586; unchanged lengths "same". Table: `docs/benchmarks.md`, "FourStep with one thread at 2^23 and 2^24 (D63)".
*   **Result: kept** as D63 (branch `perf/fourstep-one-thread`). Estimated against FFTW: complex 2^23 / 2^24 about
    0.91 / 0.87, real 2^24 about 1.13.
*   **Open, one thread:** real 2^19 to 2^21 and 2^24 (the split pass, iteration 38), real 1,000,000, small and smooth
    lengths.

### 40. 2026-12-13, AVX last pass of radix 3, 5 and 7 (D64)

*   **Why:** with one thread the mixed lengths were 1.11 to 1.33 times FFTW's time (complex 480, 1,000, 3,000,
    10,080; real 1.22 to 1.51), the powers of two 0.94 to 1.09 (iteration 37).
*   **Profile** (`perf`, complex 1,000 = 8 x 5 x 5 x 5, one thread): radix-8 first pass 33%, two radix-5 core
    passes 41%, the last radix-5 pass 25%; complex 3,000: radix 5 55%, radix 8 30%, the last radix-3 pass 15%. The
    last pass was scalar (D28 left it out).
*   **Change:** `endPassY` / `endPassYp`, two values of q at once for an even s, forward and inverse, serial and
    OpenMP.
*   **A/B:** 20 processes per variant and state, 1 and 12 threads. Complex 480 to 10,080 0.87 to 0.93, real 1,000
    to 100,000 0.89 to 0.95, DCT 1,000, 10,080 and 100,000 0.92 to 0.95, the same with both thread counts;
    complex 100,000 and 1,000,000 0.91 / 0.95 with one thread, "same" with 12 (TwoPhaseMixed). One "slower" row
    (12 threads, complex 100,000, fresh, contiguous, 1.033) was "unclear" (1.017) in a re-check with 30 processes.
*   **Result: kept** as D64 (branch `perf/mixed-end-ymm`). Estimated against FFTW: complex 1,000 about 1.13, 3,000
    about 1.20, 480 about 1.18, 10,080 about 0.98; real 1,000 about 1.10.
*   **Next:** the radix-8 first pass of the mixed radix code (33% of complex 1,000, about 0.8 ns per value against
    about 0.43 ns for a pass of the power-of-two code at 1,024).

### 41. 2026-12-13, the first pass of the mixed radix code (D65)

*   **Why:** after D64 the radix-8 first pass was 33% of complex 1,000 with one thread, about 0.8 ns per value
    against about 0.43 ns for a pass of the power-of-two code at 1,024. The power-of-two code (`otfft_avxdit8.h`)
    stores whole 256-bit lines and loads all twiddles; the mixed radix first pass stored 16 halves of 128 bits
    per two p and computed w4 to w7.
*   **Change:** outputs k and k+1 of p and p+1 paired into 256-bit stores (radix 8 and 4); radix 8 takes all
    seven twiddle factors from the table below N = 2^14, chosen once per call (a run-time flag inside the pass
    was slower than both variants).
*   **A/B:** 20 processes per variant and state, 1 and 12 threads: complex 480 0.88 to 0.90, 1,000 0.92 to 0.93,
    3,000 0.94, 10,080 0.95 to 0.96; real and DCT 0.95 to 1.00; nothing slower. One "unclear" 1.109 (12 threads,
    real 1,000,000) was 0.999 in a re-check with 30 processes.
*   **Result: kept** as D65 (branch `perf/mixed-first-pass`). Estimated against FFTW with D64: complex 480 and
    1,000 about 1.04, 3,000 about 1.12, 10,080 about 0.92.
*   **Open, one thread:** real 480 to 16,384 (the real FFT's split and its inner FFT of N/2), complex 3,000, real
    2^19 to 2^21 and 2^24 (the split, iteration 38).

### 42. 2026-12-13, the real FFT's forward split, two values of k at once (D66)

*   **Why:** after D64 and D65 the small real FFT was still 1.1 to 1.4 times FFTW with one thread. A profile of
    real 1,000 and 4,096 put about 28% in the split (`RFFT::fwd0`) and 6 to 9% in the input copy; OTFFT's real FFT
    took 1.58 times its complex FFT of N/2, FFTW's 1.41 times.
*   **Change:** the forward split takes k and k+1 in one 256-bit register, from N = 64; the pair loop is out of
    line, and N below 64 call the scalar split directly.
*   **First A/B stopped:** with the pair loop inlined, real N = 2 to 16 were 1.18 to 1.25x slower, although they
    never reach the pairs. Fixed as above; probes then put N = 2 to 32 at master's time.
*   **A/B:** 12 processes per variant and state (the shorter run, about 1.5 hours), 1 and 12 threads: real 64 to
    4,096 0.89 to 0.95, 8,192 to 65,536 0.94 to 0.98; DCT 256 to 1,024 0.93 to 0.97; large N 0.97 to 1.02. DCT 2 and
    a few other N up to 8 with fresh input 1.03 to 1.06 (below 1 ns, the same scalar code; resident 0.94 to 1.02).
*   **Result: kept** as D66 (branch `perf/rfft-split-ymm`), with the departure from the 3% limit for N up to 8
    recorded there.
*   **Open, one thread:** the input copy of the real FFT below 2^20, the inverse split, complex 3,000, real 2^19
    to 2^21 and 2^24 (the split is memory bound there, iteration 38).

### 43. 2026-12-13, the real FFT's inner FFT reads the input itself (D67)

*   **Why:** after D66 the copy of the input into the output was 6 to 9% of real 1,000 and 4,096 with one thread.
    D45 and D48 already skip it from 2^20 for TwoPhase and TwoPhaseMixed.
*   **Change:** `fwd0From` for the serial DIF4, DIF8, DIF16 and mixed radix classes below 2^14: the first pass
    reads the real input; the real FFT uses it from N = 32. `otfft_bench --max-n` keeps such A/Bs short.
*   **Probes:** 5 to 10% from real 32 to 4,096; nothing at 16,384 to 65,536 (the copy also brings the input into
    the cache for the first pass), so the classes stop at 2^14.
*   **A/B, three rounds:** the first (always `fwd0From`) had real 8 1.12 to 1.14x and DCT 16 1.21x slower; the
    second (old copy below 32, inlined) real 2 to 16 1.33 to 1.49x, from `rep movsq` (perf annotate); the third
    (copy in an out-of-line `noipa` helper, as master's `memcpy` call): real 32 to 16,384 0.87 to 0.96, DCT 0.85 to
    0.98, tiny lengths back at master's time except DCT 2 resident 1.09 to 1.14 (fresh 0.97).
*   **Result: kept** as D67 (branch `perf/rfft-no-copy`), with the DCT 2 departure recorded there.
*   **Open, one thread:** the DIT classes' copy (real 64, 8,192), the inverse split, complex 3,000, real 2^19 to
    2^21 and 2^24.

### 44. 2026-12-13, the twiddle factor first in the radix-3, 5 and 7 core passes (D68)

*   **Why:** complex 3,000 was about 1.12 times FFTW with one thread. Its factors are 8 x 5 x 5 x 5 x 3, every
    pass with an even s (the guess of iteration 43, odd s, was wrong); a profile put 66% in the three radix-5 core
    passes.
*   **Change:** `mulpz2(w[k], r[k])` in `coreY`: the shuffles that duplicate the twiddle's parts leave the q
    loop. One line; the other multiplies of the mixed radix code already had this order.
*   **A/B:** 20 processes per variant and state, 1 and 12 threads, smooth lengths: complex 1,000 to 10,080 0.92 to
    0.94, real and DCT 0.94 to 0.97, nothing slower; TwoPhaseMixed lengths "same".
*   **Result: kept** as D68 (branch `perf/mixed-twiddle-order`). Complex 3,000 against FFTW about 1.03 (estimate).
*   **Open, one thread:** the radix-5 butterfly (`jxpz2`), the DIT classes' copy (real 64, 8,192), the inverse
    split, real 2^19 to 2^21 and 2^24.

### 45. 2026-12-14, the j of the radix-3, 5 and 7 butterflies folded into the sine constants

*   **Why:** after D68 the radix-5 butterfly still multiplied b1 and b2 by j with `jxpz2`, a sign flip (XOR) and
    a shuffle each.
*   **Change (prototype):** swap the differences d1, d2 instead of b1, b2 and use the sine constants as (-s, s)
    pairs, so the products are already j*b. The shuffles stay, the XORs go (2 per radix-5 butterfly, 1 for radix
    3, 3 for radix 7); a sign flip is exact, so the results would not change.
*   **Probe:** one thread, pinned, best of 3 alternating runs per binary: complex 1,000 0.965, 3,000 0.968, 10,080
    0.965, 100,000 0.961; real 1,000 0.970, 3,000 0.966, 10,080 0.961; complex 480 0.999 and 1,024 1.001
    (unchanged code).
*   **Result: reverted.** A steady 3 to 4% is below the keep rule's 5%; no A/B was run.
*   **Open, one thread:** the DIT classes' copy (real 64, 8,192), the inverse split, real 2^19 to 2^21 and 2^24.
    The butterfly change could be revisited together with another change to the same passes.

### 46. 2026-12-14, the inverse real FFT's pre-split, two values at once (D71)

*   **Why:** after D66 the inverse functions still took one k at a time in the pre-split before the complex FFT
    of N/2, and in the copy of its result into `y`.
*   **Change:** the D66 pattern for the inverse: pairs k, k+1 in 256-bit registers from N = 64, out of line, and
    the copy two values at once. The first version made N = 2 to 32 1.2 to 1.45 times slower: with N < 64 known,
    GCC made the small copy an inline `rep movsq` (as in iteration 43); a `noipa` function fixed it.
*   **A/B:** `otfft_bench` has no inverse, so a probe A/B, 10 alternating processes per variant: real 64 to 4,096
    0.81 to 0.88, DCT 0.88 to 0.93, 10,080 to 262,144 0.91 to 0.98, N = 8 and 2^20 0.98 to 1.02, 1 and 12
    threads alike.
*   **Result: kept** as D71 (branch `perf/rfft-inv-split`).
*   **Open, one thread:** the DIT classes' copy (real 64, 8,192), real 2^19 to 2^21 and 2^24; `otfft_bench` could
    time the inverse functions.

### 47. 2026-12-14, gap snapshot against FFTW after D63 to D71

*   **Run:** as iteration 37, on master `3c21a7f`. Table: `docs/benchmarks.md`, "Gap snapshot against FFTW after
    D63 to D71".
*   **Confirmed:** with one thread complex 2^23 / 2^24 1.42 / 1.38 to 0.94 / 0.87 (D63), real 2^24 1.55 to 1.13;
    complex 1,000 1.30 to 0.98, 3,000 1.29 to 1.03, 10,080 1.11 to 0.92 (D64, D65, D68); real 1,000 to 16,384 1.10
    to 1.29 down to 0.92 to 1.00, 100,000 1.21 to 0.96 (D66, D67). Lengths at 1.10 or more: 29 to 12 with one
    thread, 17 to 14 with 12 threads.
*   **Open, ranked** (OTFFT / FFTW, worst of fresh / resident):
    *   12 threads, resident, middle lengths: complex 32,768 2.66, real 65,536 1.95, complex 131,072 1.83, real
        100,000 1.80, complex 100,000 1.75, real 262,144 1.68, complex 524,288 1.52, real 131,072 1.37
    *   1 thread: real 1,000,000 1.33, real 2^19 1.29, 2^20 / 2^21 1.23 / 1.22 (the split); real 480 1.18; real
        8,192 1.14 (DIT copy); real 2^24 1.13; complex 1,024 1.12, 262,144 1.12
    *   below 1,000: real 4 and 8 1.27 to 1.39, DCT 8 2.13
*   **Next:** the 12-thread resident middle lengths are now the largest gaps; with one thread, the real FFT's split
    at 2^19 to 2^21 and 1,000,000.

### 48. 2026-12-14, DIF8 at 2^15 with several threads (D72)

*   **Why:** iteration 47's largest gap, complex 32,768 with 12 threads resident (2.66): OTFFT took 169 us with 12
    threads and 113 with one.
*   **Probe:** every algorithm by tuning file at 2^15 to 2^19 with 12 threads. At 2^15 the threaded table's DIT8
    took 162 us, DIF8 82 (it runs on one thread there); DIT8 is as slow with one thread. From 2^16 TwoPhase is
    already the fastest. DIT8's slowness depends on the placement of the array (one of 64 offsets).
*   **A/B:** 12 and 4 threads: complex 32,768 0.52 to 0.55, real 65,536 0.61 to 0.64; the rest same.
*   **Result: kept** as D72 (branch `perf/threaded-2p15`).
*   **Open, 12 threads resident:** complex 131,072 (1.83), 100,000 (1.75), 524,288 (1.52); real 100,000 (1.80),
    262,144 (1.68), 131,072 (1.37): the real FFT's inner FFT of 2^16 and 2^17 gets DIF4 (D38), not TwoPhase.

### 49. 2026-12-14, the real FFT's inner FFT of 2^16 and 2^17 with TwoPhase, 12 threads: refuted again

*   **Why:** after D72 the largest 12-thread gaps of the real FFT are 131,072 and 262,144 with a resident input
    (1.37 and 1.68 times FFTW). Their inner FFT of 2^16 and 2^17 gets DIF4 on one thread (D38); D44 to D71 have
    changed the passes around it since iteration 18.
*   **Probe** (`rprobe.cpp`, every inner algorithm by tuning file, 12 threads, resident, us): real 131,072 DIF4 263,
    TwoPhase 232, SixStep 450, DIF16 / DIT16 554 to 567, DIF8 / DIT8 734 to 738; real 262,144 DIF4 555, TwoPhase
    429, SixStep 1,045, the others 1,185 to 1,458.
*   **Bench** (`otfft_bench --tuning`, TwoPhase at 2^16 and 2^17 against the built-in table, 12 threads, mean of 2
    processes each), TwoPhase / table: real 131,072 1.371 fresh, 0.938 resident; real 262,144 1.130 fresh, 0.780
    resident; DCT 131,072 1.735 / 1.742; DCT 262,144 1.060 / 1.197.
*   **Result: refuted**, nothing changed. As in iteration 18: TwoPhase gains only when the data is already spread
    over the cores. With an input written by one thread (fresh), and always in the DCT, whose own passes run on one
    thread below 2^20, it loses up to 1.74x. The plan cannot know where the data will be.
    Data: `docs/benchmark-data/2026-12-14-ryzen3900x-linux/refuted-real-inner-twophase/`.
*   **What it shows:** the 12-thread resident gaps that remain (complex 100,000 to 524,288, real 65,536 to
    524,288) are the cases where FFTW's threads find the data in their own caches. Every change tried for them so far
    (iterations 18, 19, 21, 49) traded the fresh input or the DCT for it.
*   **Next:** with one thread, the real FFT's split at 2^19 to 2^21 and 1,000,000 (1.12 to 1.33), a redesign;
    or complex 32,768 with threads (about 1.3 after D72): DIF8 on one thread against FFTW's threaded plan.
