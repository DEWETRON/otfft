Benchmarks
==========

How fast OTFFT is next to FFTW, PocketFFT and KissFFT, measured on one machine
on 2026-11-23. Roadmap item R1.1. The numbers are indicative, not a
certificate: read "Caveats" before quoting them.

**The harness changed on 2026-11-30 (D37).** All tables on this page except those of the last section,
"Input handling, FFTW planning limit and wisdom (D37)", were made with the old harness, which had three
flaws:
only OTFFT's input was rewritten before each run (this can distort every comparison with several threads),
FFTW's planning was limited to 10 s (some large cases make FFTW look slower than it is, among them the
real FFT from N = 1,000,000 and the 4,194,304 rows) and the `FFTW-estimate` columns reused the plans of
`FFTW-measure`. Do not quote the threaded ratios, the large cases or the `FFTW-estimate` columns of the old
tables; use the last section.

Summary
-------

*   **Complex FFT, powers of two, one thread.** OTFFT is as fast as FFTW up to
    N=64 and within 1.3x up to N=16,384. From N=65,536 FFTW is 1.6x
    to 3.1x faster, except at N=4,194,304 where OTFFT is ahead (and the
    numbers are noisy). OTFFT is 1.3x to 26x faster than PocketFFT and KissFFT
    on these sizes.
*   **DCT-II.** OTFFT is 1.1x to 1.9x faster than FFTW for powers of two up to
    N=262,144.
*   **Real FFT.** FFTW is 1.0x to 1.5x faster up to N=262,144.
*   **Other lengths are weak.** For lengths with factors 3, 5 and 7, OTFFT is
    1.2x to 1.4x slower than FFTW for N = 480 to 100,000 and 1.55x at
    N = 1,000,000 (Ryzen 9 3900X, after D15, D16, D28, D29; this was 1.9x to 11x,
    with 10,080 = 2^5 * 3^2 * 5 * 7 the worst, before the radix-7 butterfly).
    For prime lengths `createComplexFFT` is unusable: 12 MFLOPS at N=1,009 and
    a wrong result at N=100,003 (see "Problems found"). `createBluesteinFFT`
    is the way to do primes: it beats PocketFFT at N=1,009 and 10,007 (2.5x and
    1.2x) but not at N=100,003 (0.7x), and reaches 0.2x to 1.0x of FFTW's
    speed.
*   **Backends.** AVX is 1.6x to 2.2x faster than SSE2 up to N=16,384. AVX2 is
    no faster than AVX. From N=65,536 up all backends are within about 25%.
*   **Threads.** OTFFT with 12 threads is 1.8x to 3.9x faster for N >= 65,536, but
    slower for N=16,384 (0.4x). FFTW scales better and is 1.2x to 4.4x ahead of
    OTFFT with 12 threads for N >= 16,384.
*   **Upstream claim.** The OTFFT author's page says OTFFT beats FFTW at every length from 2^1
    to 2^24. That is not reproduced here, with this fork or with upstream 11.6e
    itself, built and run in the same session (see "Same-session comparison
    with upstream 11.6e"). On average the fork is within 5% of upstream below
    N=65,536 and differs by a factor of 0.5 to 1.6 at some larger sizes.
*   **Compilers.** GCC 15.2 and Clang 21.1.8 give the same picture; the real FFT and DCT
    are 4 to 12 percent slower with Clang and Bluestein 15 to 43 percent. See "Compiler comparison".
*   **Other CPU.** On an Intel Core Ultra 7 268V with MSVC (no FFTW) OTFFT is
    the fastest of OTFFT, PocketFFT and KissFFT at every power of two and
    shows the same weak spots (N=10,080, prime lengths). See "Intel Core Ultra
    7 268V, Windows, MSVC".
*   **Planning.** OTFFT plans in 8 microseconds to 100 ms. FFTW with
    `FFTW_MEASURE` needs 0.3 ms to 10 s (the time limit we set).

Setup
-----

| Item | Value |
| --- | --- |
| CPU | AMD Ryzen 9 3900X, 12 cores / 24 threads |
| OS | Linux 7.0, CPU governor `schedutil` (not `performance`) |
| Compiler | GCC 15.2.0, CMake build type Release |
| OTFFT | commit `070e1bd` (master), backends SSE2, AVX and AVX2, `OPTIMIZED_FFT_AUTO` unless named |
| FFTW | 3.3.10, built from the official tarball with SSE2, AVX, AVX2 and OpenMP; `FFTW_MEASURE` and `FFTW_ESTIMATE`, planning time limit 10 s |
| PocketFFT | C++ header-only, commit `4d865cb` (branch `cpp`), vendored in `third_party/pocketfft` |
| KissFFT | commit `de93ec3`, double precision, vendored in `third_party/kissfft` |
| Machine state | A shared development machine, not isolated or frequency-pinned |

Method
------

*   **What is timed:** one forward, unnormalised transform of a given input
    with the plan already built. OTFFT is called through `fwd0`.
*   **Input (since 2026-11-30, D37):** the same for every library, in two modes (CSV column `input`).
    `fresh`: before each run the calling thread copies the input into the buffer the library reads; the time
    includes the copy, the column `copy_ns` has the time of the copy alone, and `benchmarks/report.py --no-copy`
    takes it off every library. `resident`: the input is not written between runs; OTFFT's complex and DCT
    transforms work in place and are refilled once every 64 runs.
*   **Input (before 2026-11-30):** only OTFFT's complex and DCT transforms copied the input before each run;
    the other libraries (and OTFFT real) did not. CSV files from 2026-11-26 on have `copy_ns` for that copy,
    older ones have no such column. Measured on the Ryzen 9 9950X with one core: 13 us for N = 65,536, 49 us for
    262,144, 339 us for 1,048,576 and 3,077 us for 4,194,304 (16 bytes per point). That is 6%
    of the one-thread time at N = 1,048,576 and 10% to 17% of the 16-thread times from N = 65,536.
*   **FFTW planning (since 2026-11-30):** no time limit (`--fftw-time-limit SECONDS` sets one), and the wisdom is
    cleared before each plan. Before, the limit was 10 s and the wisdom was kept.
*   **Flops:** MFLOPS are "equivalent": 5 N log2(N) for complex and 2.5 N log2(N)
    for real and DCT, divided by the measured time (the benchFFT convention).
    Higher is better. They are for comparing libraries, not real operation counts.
*   **Statistics:** each case runs batches of about 2 ms, 11 batches (3 if one run takes
    over 200 ms), and reports the median time per run. The minimum is in the CSV.
*   **Correctness first:** every result is compared with PocketFFT before it is
    timed. A library with a relative error above 1e-9 is reported as "wrong"
    and not timed. A case where one run takes over 2 s is "slow".
*   **Data:** random numbers in [-1, 1], aligned to 64 bytes.
*   **Sizes:** powers of two from 16 to 4,194,304; smooth lengths 480, 1,000,
    3,000, 10,080, 100,000 and 1,000,000; primes 1,009, 10,007 and 100,003.
*   **Threads:** OTFFT and FFTW use the given thread count (OpenMP). PocketFFT and
    KissFFT are single-threaded in 1D, so their 12-thread columns repeat the
    one-thread numbers.
*   **Not supported:** OTFFT's real and DCT transforms need an even length, so odd (prime)
    lengths are blank for them. KissFFT has no DCT.

Results: one thread
-------------------

**Complex FFT, powers of two, MFLOPS**

| N | OTFFT | FFTW-measure | FFTW-estimate | PocketFFT | KissFFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 20,453 | 20,841 | **20,846** | 860 | 796 |
| 64 | 28,405 | 30,530 | **30,741** | 2,626 | 2,963 |
| 256 | 28,760 | 37,627 | **37,775** | 5,135 | 5,180 |
| 1,024 | 27,393 | 35,744 | **35,771** | 6,672 | 5,832 |
| 4,096 | 23,500 | **27,446** | 27,356 | 7,409 | 5,914 |
| 16,384 | 17,982 | 19,532 | **19,744** | 7,391 | 5,379 |
| 65,536 | 6,907 | **21,543** | 21,515 | 4,726 | 5,110 |
| 262,144 | 8,185 | **18,010** | 16,624 | 4,196 | 3,901 |
| 1,048,576 | 5,346 | **8,395** | 8,176 | 3,095 | 2,256 |
| 4,194,304 | **5,800** | 3,083 | 4,093 | 2,546 | 1,603 |

**Complex FFT, smooth lengths, MFLOPS**

| N | OTFFT | FFTW-measure | FFTW-estimate | PocketFFT | KissFFT | OTFFT-bluestein |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 480 | 10,676 | **30,314** | 30,021 | 6,224 | 5,226 | 2,389 |
| 1,000 | 8,036 | **25,948** | 25,893 | 6,583 | 5,789 | 2,630 |
| 3,000 | 7,816 | **27,562** | 27,390 | 7,016 | 5,844 | 1,471 |
| 10,080 | 2,271 | **25,754** | 25,618 | 7,649 | 3,113 | 1,461 |
| 100,000 | 6,452 | 21,674 | **22,274** | 6,943 | 5,398 | 815 |
| 1,000,000 | 4,959 | 9,625 | **9,757** | 4,357 | 1,942 | 739 |

**Complex FFT, prime lengths, MFLOPS**

| N | OTFFT | FFTW-measure | FFTW-estimate | PocketFFT | KissFFT | OTFFT-bluestein |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,009 | 12 | **2,892** | 2,890 | 1,095 | 42 | 2,775 |
| 10,007 | 2 | 3,855 | **3,949** | 1,189 | 5 | 1,462 |
| 100,003 | wrong | 3,182 | **3,184** | 1,091 | slow | 778 |

**Real FFT (real to complex), powers of two, MFLOPS**

| N | OTFFT | FFTW-measure | FFTW-estimate | PocketFFT | KissFFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 7,849 | **8,480** | 8,426 | 496 | 421 |
| 64 | 14,253 | 14,279 | **14,538** | 1,645 | 1,718 |
| 256 | 18,483 | **23,526** | 23,478 | 3,516 | 3,716 |
| 1,024 | 20,497 | 26,753 | **26,860** | 5,853 | 4,786 |
| 4,096 | 20,849 | 25,713 | **25,908** | 7,122 | 5,068 |
| 16,384 | 16,008 | 23,401 | **23,617** | 7,204 | 5,079 |
| 65,536 | 15,406 | 20,478 | **20,751** | 8,125 | 4,693 |
| 262,144 | 15,356 | **19,707** | 19,429 | 7,884 | 4,582 |
| 1,048,576 | 5,580 | 5,898 | **6,220** | 4,390 | 2,388 |
| 4,194,304 | **5,151** | 4,584 | 4,484 | 2,036 | 1,537 |

**Real FFT (real to complex), smooth lengths, MFLOPS**

| N | OTFFT | FFTW-measure | FFTW-estimate | PocketFFT | KissFFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 480 | 8,412 | **24,679** | 24,600 | 4,400 | 4,519 |
| 1,000 | 7,343 | **20,127** | 19,838 | 4,847 | 5,259 |
| 3,000 | 7,144 | 22,365 | **22,454** | 5,646 | 5,464 |
| 10,080 | 2,199 | 22,326 | **22,355** | 5,797 | 3,102 |
| 100,000 | 5,670 | **19,582** | 19,314 | 6,087 | 5,734 |
| 1,000,000 | 4,529 | **7,230** | 7,183 | 4,244 | 2,568 |

**Real FFT (real to complex), prime lengths, MFLOPS**

| N | FFTW-measure | FFTW-estimate | PocketFFT |
| ---: | ---: | ---: | ---: |
| 1,009 | 1,650 | **1,658** | 535 |
| 10,007 | 1,208 | **1,210** | 605 |
| 100,003 | **865** | 862 | 556 |

**DCT-II, powers of two, MFLOPS**

| N | OTFFT | FFTW-measure | FFTW-estimate | PocketFFT |
| ---: | ---: | ---: | ---: | ---: |
| 16 | **4,543** | 3,705 | 3,697 | 321 |
| 64 | **7,752** | 6,778 | 6,626 | 1,055 |
| 256 | **11,303** | 5,957 | 5,922 | 2,229 |
| 1,024 | **13,369** | 7,293 | 7,252 | 3,623 |
| 4,096 | **13,528** | 7,526 | 7,529 | 4,628 |
| 16,384 | **11,656** | 6,732 | 6,715 | 5,048 |
| 65,536 | **12,193** | 6,321 | 6,316 | 5,424 |
| 262,144 | **10,328** | 5,682 | 5,629 | 5,550 |
| 1,048,576 | 3,784 | 4,748 | **4,759** | 3,402 |
| 4,194,304 | **3,851** | 884 | 886 | 1,656 |

**DCT-II, smooth lengths, MFLOPS**

| N | OTFFT | FFTW-measure | FFTW-estimate | PocketFFT |
| ---: | ---: | ---: | ---: | ---: |
| 480 | **6,882** | 6,176 | 6,229 | 2,816 |
| 1,000 | 6,238 | **6,408** | 6,408 | 3,419 |
| 3,000 | 6,262 | 6,715 | **6,731** | 4,170 |
| 10,080 | 2,145 | 6,784 | **6,786** | 4,417 |
| 100,000 | 5,362 | 6,100 | **6,124** | 5,254 |
| 1,000,000 | 3,575 | 3,207 | 3,263 | **3,908** |

**DCT-II, prime lengths, MFLOPS**

| N | FFTW-measure | FFTW-estimate | PocketFFT |
| ---: | ---: | ---: | ---: |
| 1,009 | 1,598 | **1,632** | 516 |
| 10,007 | 1,168 | **1,184** | 586 |
| 100,003 | **846** | 845 | 536 |

**OTFFT backends, complex FFT, powers of two, MFLOPS**

| N | OTFFT-sse2 | OTFFT-avx | OTFFT-avx2 | OTFFT |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 12,005 | 20,243 | 20,330 | **20,453** |
| 64 | 13,591 | 27,669 | 28,141 | **28,405** |
| 256 | 13,145 | 28,731 | 28,638 | **28,760** |
| 1,024 | 13,288 | **27,981** | 27,861 | 27,393 |
| 4,096 | 13,410 | 25,288 | **25,324** | 23,500 |
| 16,384 | 11,146 | **18,003** | 17,954 | 17,982 |
| 65,536 | 6,758 | 6,864 | **6,922** | 6,907 |
| 262,144 | 7,508 | 8,188 | **8,217** | 8,185 |
| 1,048,576 | 4,690 | **5,360** | 5,352 | 5,346 |
| 4,194,304 | 4,732 | 5,832 | **5,900** | 5,800 |

**Plan creation, complex FFT, powers of two, microseconds**

| N | OTFFT | FFTW-measure | FFTW-estimate | PocketFFT | KissFFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 21 | 298 | 4 | 3 | 6 |
| 64 | 8 | 14,539 | 10 | 3 | 2 |
| 256 | 8 | 41,496 | 23 | 4 | 5 |
| 1,024 | 10 | 76,745 | 71 | 11 | 16 |
| 4,096 | 125 | 161,874 | 291 | 38 | 62 |
| 16,384 | 125 | 504,749 | 249 | 200 | 253 |
| 65,536 | 1,164 | 1,705,447 | 1,567 | 1,505 | 1,340 |
| 262,144 | 4,839 | 6,952,789 | 3,109 | 8,876 | 6,108 |
| 1,048,576 | 23,430 | 4,097,820 | 9,506 | 52,989 | 30,644 |
| 4,194,304 | 100,463 | 10,344,833 | 67,576 | 252,540 | 132,953 |

**Wrong results (not timed)**

| Library | Kind | N | Relative error |
| --- | --- | ---: | ---: |
| OTFFT | complex | 100,003 | 167 |
| OTFFT-sse2 | complex | 100,003 | 175 |
| OTFFT-avx | complex | 100,003 | 167 |
| OTFFT-avx2 | complex | 100,003 | 167 |

Note: OTFFT dct output is 0.5 times PocketFFT's (convention only).

Note: OTFFT-avx dct output is 0.5 times PocketFFT's (convention only).

Note: OTFFT-avx2 dct output is 0.5 times PocketFFT's (convention only).

Note: OTFFT-sse2 dct output is 0.5 times PocketFFT's (convention only).

Results: 12 threads
-------------------

FFTW is given 12 threads for every size, so it is slow for small N where thread
start-up costs more than the work. A real application would use one thread
there. Compare the threaded columns for N >= 65,536.

**Complex FFT, powers of two, MFLOPS**

| N | OTFFT | FFTW-measure | FFTW-estimate | PocketFFT | KissFFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 20,428 | 21,311 | **21,314** | 860 | 796 |
| 64 | **28,412** | 24,738 | 24,437 | 2,626 | 2,963 |
| 256 | **28,946** | 1,476 | 1,456 | 5,135 | 5,180 |
| 1,024 | **27,648** | 5,826 | 5,832 | 6,672 | 5,832 |
| 4,096 | **22,663** | 13,500 | 13,697 | 7,409 | 5,914 |
| 16,384 | 7,256 | **32,866** | 31,849 | 7,391 | 5,379 |
| 65,536 | 14,427 | 40,290 | **41,944** | 4,726 | 5,110 |
| 262,144 | 16,901 | 47,809 | **47,953** | 4,196 | 3,901 |
| 1,048,576 | 20,588 | **24,586** | 24,250 | 3,095 | 2,256 |
| 4,194,304 | 10,244 | **17,285** | 17,154 | 2,546 | 1,603 |

**Complex FFT, smooth lengths, MFLOPS**

| N | OTFFT | FFTW-measure | FFTW-estimate | PocketFFT | KissFFT | OTFFT-bluestein |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 480 | **10,353** | 2,356 | 2,379 | 6,224 | 5,226 | 2,366 |
| 1,000 | **7,896** | 5,191 | 5,219 | 6,583 | 5,789 | 2,610 |
| 3,000 | 7,707 | 11,552 | **12,235** | 7,016 | 5,844 | 660 |
| 10,080 | 2,170 | 23,962 | **24,294** | 7,649 | 3,113 | 805 |
| 100,000 | 9,505 | 54,477 | **54,840** | 6,943 | 5,398 | 2,206 |
| 1,000,000 | 10,042 | **34,998** | 32,798 | 4,357 | 1,942 | 906 |

**Complex FFT, prime lengths, MFLOPS**

| N | OTFFT | FFTW-measure | FFTW-estimate | PocketFFT | KissFFT | OTFFT-bluestein |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,009 | 12 | 985 | 980 | 1,095 | 42 | **2,633** |
| 10,007 | 2 | 3,168 | **3,191** | 1,189 | 5 | 800 |
| 100,003 | wrong | 5,001 | **5,020** | 1,091 | slow | 2,198 |

**Real FFT (real to complex), powers of two, MFLOPS**

| N | OTFFT | FFTW-measure | FFTW-estimate | PocketFFT | KissFFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 7,522 | **8,247** | 8,144 | 496 | 421 |
| 64 | 13,353 | **13,703** | 13,673 | 1,645 | 1,718 |
| 256 | **17,527** | 15,123 | 15,008 | 3,516 | 3,716 |
| 1,024 | **20,135** | 4,708 | 4,501 | 5,853 | 4,786 |
| 4,096 | **19,565** | 13,728 | 13,861 | 7,122 | 5,068 |
| 16,384 | 6,461 | 23,922 | **23,939** | 7,204 | 5,079 |
| 65,536 | 8,770 | 33,056 | **33,092** | 8,125 | 4,693 |
| 262,144 | 9,140 | 33,946 | **34,034** | 7,884 | 4,582 |
| 1,048,576 | 4,959 | 18,584 | **18,593** | 4,390 | 2,388 |
| 4,194,304 | 5,702 | **12,646** | 12,376 | 2,036 | 1,537 |

**Real FFT (real to complex), smooth lengths, MFLOPS**

| N | OTFFT | FFTW-measure | FFTW-estimate | PocketFFT | KissFFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 480 | **8,364** | 2,764 | 2,818 | 4,400 | 4,519 |
| 1,000 | **7,244** | 5,325 | 5,609 | 4,847 | 5,259 |
| 3,000 | 7,215 | **9,657** | 9,631 | 5,646 | 5,464 |
| 10,080 | 2,154 | 19,358 | **19,982** | 5,797 | 3,102 |
| 100,000 | 6,832 | **37,299** | 35,907 | 6,087 | 5,734 |
| 1,000,000 | 7,558 | **24,300** | 23,375 | 4,244 | 2,568 |

**Real FFT (real to complex), prime lengths, MFLOPS**

| N | FFTW-measure | FFTW-estimate | PocketFFT |
| ---: | ---: | ---: | ---: |
| 1,009 | **754** | 751 | 535 |
| 10,007 | **1,313** | 1,294 | 605 |
| 100,003 | 1,189 | **1,190** | 556 |

**DCT-II, powers of two, MFLOPS**

| N | OTFFT | FFTW-measure | FFTW-estimate | PocketFFT |
| ---: | ---: | ---: | ---: | ---: |
| 16 | **4,308** | 3,466 | 3,467 | 321 |
| 64 | **7,970** | 6,393 | 6,437 | 1,055 |
| 256 | **11,082** | 906 | 944 | 2,229 |
| 1,024 | **12,856** | 2,729 | 2,729 | 3,623 |
| 4,096 | **13,193** | 4,405 | 4,420 | 4,628 |
| 16,384 | 4,928 | 6,198 | **6,347** | 5,048 |
| 65,536 | 5,200 | **8,154** | 7,920 | 5,424 |
| 262,144 | 5,797 | 11,473 | **11,553** | 5,550 |
| 1,048,576 | 3,972 | **8,622** | 8,479 | 3,402 |
| 4,194,304 | **4,080** | 2,619 | 2,574 | 1,656 |

**DCT-II, smooth lengths, MFLOPS**

| N | OTFFT | FFTW-measure | FFTW-estimate | PocketFFT |
| ---: | ---: | ---: | ---: | ---: |
| 480 | **6,896** | 844 | 1,212 | 2,816 |
| 1,000 | **6,240** | 1,521 | 1,527 | 3,419 |
| 3,000 | **6,172** | 3,144 | 3,216 | 4,170 |
| 10,080 | 2,146 | 5,506 | **5,541** | 4,417 |
| 100,000 | 4,683 | 7,082 | **7,440** | 5,254 |
| 1,000,000 | **5,182** | 3,419 | 3,449 | 3,908 |

**DCT-II, prime lengths, MFLOPS**

| N | FFTW-measure | FFTW-estimate | PocketFFT |
| ---: | ---: | ---: | ---: |
| 1,009 | **668** | 661 | 516 |
| 10,007 | 1,152 | **1,202** | 586 |
| 100,003 | **1,173** | 1,132 | 536 |

**OTFFT backends, complex FFT, powers of two, MFLOPS**

| N | OTFFT-sse2 | OTFFT-avx | OTFFT-avx2 | OTFFT |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 12,204 | **20,492** | 14,574 | 20,428 |
| 64 | 13,703 | 28,387 | **28,631** | 28,412 |
| 256 | 13,264 | **29,162** | 29,124 | 28,946 |
| 1,024 | 13,402 | 28,225 | **28,255** | 27,648 |
| 4,096 | 13,360 | **25,116** | 22,195 | 22,663 |
| 16,384 | 6,990 | 7,220 | 7,202 | **7,256** |
| 65,536 | 13,726 | 14,565 | **14,621** | 14,427 |
| 262,144 | 16,584 | **17,663** | 17,315 | 16,901 |
| 1,048,576 | 18,498 | 19,744 | 18,545 | **20,588** |
| 4,194,304 | 9,492 | 10,078 | **10,677** | 10,244 |

**Plan creation, complex FFT, powers of two, microseconds**

| N | OTFFT | FFTW-measure | FFTW-estimate | PocketFFT | KissFFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 27 | 350 | 5 | 3 | 6 |
| 64 | 10 | 18,641 | 6 | 3 | 2 |
| 256 | 8 | 63,464 | 41 | 4 | 5 |
| 1,024 | 12 | 135,219 | 126 | 11 | 16 |
| 4,096 | 144 | 271,788 | 530 | 38 | 62 |
| 16,384 | 140 | 571,648 | 1,665 | 200 | 253 |
| 65,536 | 914 | 1,264,033 | 1,974 | 1,505 | 1,340 |
| 262,144 | 4,221 | 3,936,919 | 3,264 | 8,876 | 6,108 |
| 1,048,576 | 19,195 | 10,016,911 | 6,483 | 52,989 | 30,644 |
| 4,194,304 | 73,807 | 10,066,233 | 45,577 | 252,540 | 132,953 |

**Wrong results (not timed)**

| Library | Kind | N | Relative error |
| --- | --- | ---: | ---: |
| OTFFT | complex | 100,003 | 167 |
| OTFFT-sse2 | complex | 100,003 | 175 |
| OTFFT-avx | complex | 100,003 | 167 |
| OTFFT-avx2 | complex | 100,003 | 167 |

Note: OTFFT dct output is 0.5 times PocketFFT's (convention only).

Note: OTFFT-avx dct output is 0.5 times PocketFFT's (convention only).

Note: OTFFT-avx2 dct output is 0.5 times PocketFFT's (convention only).

Note: OTFFT-sse2 dct output is 0.5 times PocketFFT's (convention only).

Comparison with the upstream benchmark
---------------------------------------

The OTFFT author publishes benchmarks at
<http://wwwa.pikara.ne.jp/okojisan/otfft-en/index.html> (read on 2026-11-23;
the page says it was last changed 2026-06-03) and states that OTFFT is faster
than FFTW for sequence lengths 2^1 to 2^24. This section sets those numbers
next to a run of this repository.

**What upstream measures:** the summed time of a complex DFT and IDFT (a round
trip) on power-of-two lengths 2^1 to 2^24, double precision, in place for
OTFFT, with the percentage of FFTW's time in brackets. The tables below use
the same idea: `otfft_bench --kinds roundtrip --sizes pow2all` times OTFFT's
`fwd` (which scales by 1/N) followed by `inv` on the same buffer, with no
copying, against FFTW's forward and backward plans out of place. Under 100%
means OTFFT is faster than FFTW. The upstream percentages below are copied
from that page.

**One thread**

| N | Upstream: OTFFT / FFTW | This run: OTFFT / FFTW-measure |
| ---: | ---: | ---: |
| 2^1 | 40% | 105% |
| 2^2 | 44% | 107% |
| 2^3 | 59% | 108% |
| 2^4 | 58% | 95% |
| 2^5 | 62% | 85% |
| 2^6 | 67% | 96% |
| 2^7 | 84% | 105% |
| 2^8 | 64% | 124% |
| 2^9 | 77% | 111% |
| 2^10 | 76% | 129% |
| 2^11 | 87% | 109% |
| 2^12 | 90% | 104% |
| 2^13 | 84% | 120% |
| 2^14 | 84% | 116% |
| 2^15 | 75% | 102% |
| 2^16 | 100% | 303% |
| 2^17 | 107% | 117% |
| 2^18 | 94% | 174% |
| 2^19 | 80% | 123% |
| 2^20 | 85% | 148% |
| 2^21 | 94% | 171% |
| 2^22 | 88% | 30% |
| 2^23 | 85% | 37% |
| 2^24 | 82% | – |
| cost (sum, 2^1 to 2^21) | 84% (2^1 to 2^24) | 158% |

*Upstream: MacBook Pro 2016 (Core i7 2.6 GHz), macOS, Clang 8.0, OTFFT 11.5,
FFTW 3.3.8 with `FFTW_MEASURE` (AVX2). This run: Ryzen 9 3900X, Linux, GCC
15.2, OTFFT at this repository's `master`, FFTW 3.3.10 with `FFTW_MEASURE`.
Sizes 2^22 and 2^23 are not reliable here: FFTW's round trip took 2 to 3 times
longer than its forward-only time suggests (the 10 s planning limit and memory
bandwidth), which is why the cost row stops at 2^21. At 2^24 a single FFTW run
took over 2 s and was skipped.*

**12 threads** (compare from 2^13 up only)

| N | Upstream: OTFFT / FFTW | This run: OTFFT / FFTW-estimate |
| ---: | ---: | ---: |
| 2^1 | 39% | 113% |
| 2^2 | 49% | 102% |
| 2^3 | 56% | 110% |
| 2^4 | 66% | 97% |
| 2^5 | 76% | 90% |
| 2^6 | 86% | 73% |
| 2^7 | 91% | 59% |
| 2^8 | 99% | 5% |
| 2^9 | 91% | 9% |
| 2^10 | 81% | 18% |
| 2^11 | 89% | 27% |
| 2^12 | 92% | 49% |
| 2^13 | 85% | 224% |
| 2^14 | 73% | 293% |
| 2^15 | 49% | 197% |
| 2^16 | 23% | 135% |
| 2^17 | 38% | 302% |
| 2^18 | 43% | 132% |
| 2^19 | 46% | 462% |
| 2^20 | 80% | 69% |
| 2^21 | 87% | 280% |
| 2^22 | 92% | 141% |
| 2^23 | 86% | 288% |
| 2^24 | 83% | 91% |

*Upstream: Surface Laptop 5 (10 cores / 12 threads), Ubuntu on WSL2, GCC 11.4,
OTFFT 11.6, FFTW 3.3.10 with `FFTW_ESTIMATE`. This run: 12 threads for both
libraries. Up to 2^12 the figures here are meaningless: FFTW was forced to use
12 threads for transforms where thread start-up costs far more than the work,
whereas upstream's FFTW times for those sizes (for example 0.64 microseconds at
2^8) show it ran on one thread there. Above 2^12 the run was also noisy
(OTFFT's time at 2^19 is higher than at 2^20), so no cost row is given.*

**What this shows**

*   The claim "OTFFT is faster than FFTW" is **not reproduced** on this
    machine. With one thread OTFFT and FFTW are within about 10% of each other
    up to 2^7 (within 15%) and FFTW is 1.0 to 1.3 times faster from 2^8 to 2^15
    (about 1.2 to 3 times from 2^16 to 2^21). Upstream reports OTFFT 10% to 60%
    faster on most of these sizes.
*   With 12 threads FFTW is ahead from 2^13 on in all but two of the sizes, in
    contrast to upstream's table where OTFFT is 8% to 77% faster.
*   The forward-only tables earlier in this document agree with the round trip
    results. Their OTFFT numbers include a copy of the input, which the round
    trip avoids, and the picture is about the same.
*   Possible reasons: a different CPU (Zen 2 against a 2016 Intel core), compiler
    (GCC 15.2 against Clang 8) and FFTW version (3.3.10 against 3.3.8). Upstream's
    own code was run on this machine too, see the next section: it does not beat
    FFTW here either, so the difference to the author's page is not caused by
    this fork's code.
*   Upstream's latest release is 11.6e (2023-12-21). This fork's headers still
    say version 11.4xv and the README says changes from 11.5 are merged, so the
    fork is at best at 11.5.

Compiler comparison: GCC and Clang
-----------------------------------

The same code was also built and measured with Clang 21.1.8 (Ubuntu, OpenMP
runtime `libomp`, OpenMP 5.1) on the same machine, with the same options,
Release build. The unit tests pass with Clang (22 of 22 test cases). FFTW is
the same library in both runs; PocketFFT and KissFFT are recompiled by the
compiler under test. Raw data: `docs/benchmark-data/2026-11-23/clang-*.csv`,
and `gcc-again-t1.csv` for a GCC re-run of the complex power-of-two sizes made
in the same session as the Clang runs.

**Summary:** the compiler does not change the picture. For the complex FFT on
powers of two OTFFT is within a few percent of its GCC speed for N up to
16,384 and 9 to 15 percent slower above that; FFTW (an identical binary) also
measured 7 to 9 percent lower from N=262,144 up in the Clang session, so part of
that is the state of the machine. The real FFT and the DCT are 4 to 12 percent
slower with Clang. The one clear difference is Bluestein, which is 15 to 43
percent slower with Clang.

**Complex FFT, powers of two, one thread, MFLOPS.** "GCC" is the re-run made
next to the Clang run. The FFTW columns show how much the machine itself moved
between the main GCC run and the Clang session (same binary).

| N | OTFFT GCC | OTFFT Clang | Clang vs GCC | FFTW, main GCC run | FFTW, Clang session |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 21,475 | 20,240 | -6% | 20,846 | 20,290 |
| 64 | 29,555 | 27,764 | -6% | 30,741 | 30,818 |
| 256 | 29,778 | 28,866 | -3% | 37,775 | 37,764 |
| 1,024 | 29,053 | 29,003 | -0% | 35,771 | 37,117 |
| 4,096 | 24,434 | 24,913 | +2% | 27,356 | 27,287 |
| 16,384 | 18,628 | 18,450 | -1% | 19,744 | 22,086 |
| 65,536 | 7,240 | 6,402 | -12% | 21,515 | 21,910 |
| 262,144 | 8,436 | 7,654 | -9% | 16,624 | 15,501 |
| 1,048,576 | 5,608 | 4,872 | -13% | 8,176 | 7,474 |
| 4,194,304 | 5,980 | 5,074 | -15% | 4,093 | 3,704 |

**Other transforms, one thread, MFLOPS** (GCC from the main run above):

| Transform | N | OTFFT GCC | OTFFT Clang | Clang vs GCC |
| --- | ---: | ---: | ---: | ---: |
| real | 256 | 18,483 | 16,654 | -10% |
| real | 4,096 | 20,849 | 18,458 | -11% |
| real | 65,536 | 15,406 | 13,951 | -9% |
| real | 1,048,576 | 5,580 | 5,089 | -9% |
| dct | 256 | 11,303 | 10,227 | -10% |
| dct | 4,096 | 13,528 | 12,146 | -10% |
| dct | 65,536 | 12,193 | 10,787 | -12% |
| dct | 1,048,576 | 3,784 | 3,573 | -6% |
| complex, smooth | 480 | 10,676 | 10,949 | +3% |
| complex, smooth | 1,000 | 8,036 | 7,695 | -4% |
| complex, smooth | 10,080 | 2,271 | 2,243 | -1% |
| complex, smooth | 100,000 | 6,452 | 6,147 | -5% |

**Bluestein, one thread, MFLOPS:**

| N | `createBluesteinFFT` GCC | `createBluesteinFFT` Clang | Clang vs GCC |
| ---: | ---: | ---: | ---: |
| 480 | 2,389 | 1,522 | -36% |
| 1,000 | 2,630 | 1,580 | -40% |
| 3,000 | 1,471 | 976 | -34% |
| 10,080 | 1,461 | 1,044 | -29% |
| 100,000 | 815 | 667 | -18% |
| 1,000,000 | 739 | 628 | -15% |
| 1,009 | 2,775 | 1,580 | -43% |
| 10,007 | 1,462 | 1,086 | -26% |
| 100,003 | 778 | 660 | -15% |

**12 threads, complex FFT, powers of two, MFLOPS** (GCC from the main run):

| N | OTFFT GCC | OTFFT Clang | FFTW, main GCC run | FFTW, Clang session |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 22,663 | 23,651 | 13,697 | 14,477 |
| 16,384 | 7,256 | 7,855 | 31,849 | 31,318 |
| 65,536 | 14,427 | 14,114 | 41,944 | 46,655 |
| 262,144 | 16,901 | 18,582 | 47,953 | 55,844 |
| 1,048,576 | 20,588 | 19,965 | 24,250 | 25,086 |
| 4,194,304 | 10,244 | 11,742 | 17,154 | 16,488 |

**Upstream-style round trip** (OTFFT time as a percentage of FFTW
`FFTW_MEASURE`, one thread, median over 2^1 to 2^21): upstream 80% (its own
Clang 8 on a Mac), this repository with GCC 15: 111%, with Clang 21:
112%. So switching to Clang does **not** bring this fork's numbers
towards upstream's, which weakens the explanation "upstream used another
compiler". Remaining candidates are the CPU (Zen 2 against a 2016 Intel core),
the FFTW version and the fork's code and algorithm table
(`docs/upstream-comparison.md`).

Caveats: differences below about 10 percent are within the noise of this
shared machine; PocketFFT and KissFFT varied by up to 38 percent between
sessions at small sizes, so they are not compared here. The Clang binary was
built before `-fsignaling-nans` was restricted to GCC (PR #22); Clang ignored
that flag, so the generated code is the same. The problems of #16 to #19 occur
with both compilers.

Same-session comparison with upstream 11.6e
-------------------------------------------

Upstream OTFFT 11.6e was downloaded, built as released (its own generated
tables, `-O3 -march=native -fopenmp`, GCC 15.2) and run through the same harness
(`OTFFT_UPSTREAM_DIR`, see "Reproduce"), on the same machine and in the same
session as this fork and FFTW. All figures are the fork's MFLOPS divided by
upstream's, so below 1.0 the fork is slower. Upstream's `ffttune` was not run.

| Transform | 1 thread, N up to 16,384 | 12 threads, N up to 16,384 |
| --- | ---: | ---: |
| Complex | 1.00 | 0.95 |
| Real | 0.98 | 1.00 |
| DCT | 0.95 | 0.96 |
| Round trip | 0.97 | 0.95 |

*Geometric mean over 10 sizes (14 for the round trip); a single run each. At
1 thread the range over the sizes is 0.92 to 1.12, so this fork is equal to
upstream for small and medium lengths, give or take a few percent. At 12
threads complex N=4,096 is 0.64.*

For N >= 65,536 the large sizes were run three times each (`large-*` files in
the data directory; the min and max over the three runs are close, so these
differences are reproducible, not noise). Median ratios:

| N | Complex 1 thr | Complex 12 thr | Real 1 thr | Real 12 thr | DCT 1 thr | DCT 12 thr |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 0.53 (0.48 to 2.68) | 1.10 | 0.94 | 0.96 | 0.89 | 1.00 |
| 262,144 | 0.63 | 1.36 | 1.19 | 0.79 | 1.08 | 0.84 |
| 1,048,576 | 0.92 | 1.44 | 0.78 | 0.49 | 0.82 | 0.59 |
| 4,194,304 | 1.09 | 1.25 | 0.98 | 0.60 | 1.03 | 0.72 |

| N | Round trip 1 thr | Round trip 12 thr |
| ---: | ---: | ---: |
| 131,072 | 1.23 | 0.72 |
| 262,144 | 0.61 | 1.63 |
| 524,288 | 0.62 | 0.36 |
| 1,048,576 | 0.90 | 1.63 |
| 2,097,152 | 1.00 | 0.46 |
| 4,194,304 | 1.07 | 1.32 |
| 8,388,608 | 0.96 | 0.55 |
| 16,777,216 | 0.91 | 1.03 |

**What this shows**

*   **Speed relative to FFTW.** Upstream 11.6e is not faster than FFTW here
    either. Its geometric mean over the sizes of the main run, as a fraction of
    FFTW-measure's speed with one thread, is 0.55 for complex, 0.59 for real and
    1.34 for DCT; the fork's is 0.52, 0.58 and 1.37. The author's claim
    therefore depends on the machine, compiler or FFTW version, not on code
    that this fork lost. The compiler alone is not the reason (the fork gives
    about the same with Clang, see "Compiler comparison").
*   **No regression for small and medium N.** Up to N=16,384 the fork and
    upstream agree within a few percent, apart from complex N=4,096 with 12
    threads (0.64) and DCT, which is about 5% behind.
*   **Single-thread large complex sizes.** The fork is slower at N=65,536
    (0.53) and from 262,144 to 524,288 (0.6). These are sizes where upstream's
    per-size algorithm table differs (15 of 24 entries, see
    `docs/upstream-comparison.md`) and where the `exp` kernels start (2^18).
    Not verified which of the two is responsible.
*   **12 threads.** The fork is faster for complex at all large sizes (1.1 to
    1.4) but 20% to 50% slower for real and DCT from 262,144 up. The round trip
    swings between 0.36 and 1.63 with the exponent, alternating odd and even.
    This points to different algorithms or thresholds being chosen per size in
    the two versions (upstream's OpenMP changes, roadmap R1.10), which also
    bears on [#19](https://github.com/DEWETRON/otfft/issues/19).
*   **Conclusion.** The fork is not generally behind upstream, but it loses
    clearly at some large sizes. Roadmap R1.8 to R1.10 are the right fix and
    now have a measured target: complex N=65,536 to 524,288 at one thread
    and real and DCT at 12 threads from N=262,144.

Caveats of this comparison: one machine, GCC only for upstream, upstream's tuner not run;
the main run is a single run, so single differences below about 10% at N <=
16,384 are not meaningful. FFTW-measure ran with the same 10 s planning limit
as before.

Intel Core Ultra 7 268V, Windows, MSVC
--------------------------------------

The same harness run on a Windows 11 notebook on 2026-11-24, to see how the
picture changes on another CPU and compiler. **FFTW was not available**, so
only OTFFT, PocketFFT and KissFFT are compared, and only complex transforms
(the default `--kinds`) were run. The prime length N=100,003 is not in the
default size set, so it is missing too.

| Item | Value |
| --- | --- |
| CPU | Intel Core Ultra 7 268V, 8 cores / 8 threads (no Hyper-Threading) |
| OS | Windows 11 Enterprise, notebook, default power plan, not isolated |
| Compiler | MSVC (Visual Studio 2022 Build Tools), `Release` (`/O2`) |
| Threads | 1 and 8 (the Ryzen runs used 12) |

The log says `optimised build: NO` and `cpu: unknown`. Both are false:
`bench.cpp` tests `__OPTIMIZE__`, which MSVC does not define, and reads the CPU
name only on Linux. The build was a Release build.

**Complex FFT, powers of two, one thread, MFLOPS**

| N | OTFFT | PocketFFT | KissFFT |
| ---: | ---: | ---: | ---: |
| 16 | **29,196** | 576 | 4,063 |
| 64 | **41,554** | 2,510 | 6,783 |
| 256 | **42,646** | 5,950 | 8,536 |
| 1,024 | **44,476** | 7,049 | 9,391 |
| 4,096 | **25,566** | 9,123 | 9,406 |
| 16,384 | **24,249** | 9,718 | 9,171 |
| 65,536 | **13,639** | 4,717 | 6,346 |
| 262,144 | **9,880** | 5,456 | 6,435 |
| 1,048,576 | **6,280** | 5,012 | 2,801 |
| 4,194,304 | **5,362** | 5,249 | 1,910 |

**Complex FFT, smooth and prime lengths, one thread, MFLOPS**

| N | OTFFT | PocketFFT | KissFFT | OTFFT-bluestein |
| ---: | ---: | ---: | ---: | ---: |
| 480 | **19,809** | 7,139 | 8,613 | 2,239 |
| 1,000 | **14,016** | 7,875 | 8,870 | 2,390 |
| 3,000 | **13,910** | 8,612 | 8,647 | 1,472 |
| 10,080 | 5,303 | **8,906** | 4,900 | 1,296 |
| 100,000 | **11,402** | 5,788 | 8,536 | 1,069 |
| 1,000,000 | **9,976** | 6,112 | 3,126 | 1,116 |
| 1,009 (prime) | 39 | 1,186 | 69 | **2,406** |
| 10,007 (prime) | 5 | 1,210 | 9 | **1,349** |

**OTFFT, powers of two, MFLOPS: backends at one thread, and 8 threads**

| N | SSE2 (1 thread) | AVX (1 thread) | AVX2 (1 thread) | auto, 1 thread | auto, 8 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 21,670 | 26,795 | 27,574 | 29,196 | 28,499 |
| 1,024 | 23,342 | 38,489 | 42,497 | 44,476 | 43,557 |
| 16,384 | 16,878 | 23,649 | 19,151 | 24,249 | 11,914 |
| 65,536 | 9,820 | 10,976 | 11,807 | 13,639 | 15,995 |
| 262,144 | 8,934 | 12,197 | 11,500 | 9,880 | 22,715 |
| 1,048,576 | 7,946 | 6,516 | 6,208 | 6,280 | 15,302 |
| 4,194,304 | 5,371 | 5,213 | 5,162 | 5,362 | 17,286 |

What this shows:

*   OTFFT is the fastest of the three at every power of two. Its lead over
    PocketFFT falls from about 6x at N=1,024 to 1.0x at N=4,194,304, where
    both are limited by memory.
*   N=10,080 is again OTFFT's weak smooth length: PocketFFT is 1.7x faster.
*   The prime-length problem is the same as on the Ryzen: `createComplexFFT`
    gives 39 and 5 MFLOPS, `createBluesteinFFT` is 2,406 and 1,349 and beats
    PocketFFT at N=1,009 (2.0x) and N=10,007 (1.1x).
*   AVX and AVX2 are 1.5x to 1.9x faster than SSE2 up to N=1,024. Above
    N=1,048,576 and up SSE2 is as fast or faster.
*   8 threads are faster from N=65,536 (1.2x) up to 3.2x at N=4,194,304 and
    2.4x at N=1,048,576, but slower at N=16,384 (0.5x), as on the Ryzen.
*   Absolute numbers cannot be compared with the Ryzen tables: another CPU,
    another compiler, and a notebook with power management. There are no FFTW
    numbers to set against.

Raw results and logs: `docs/benchmark-data/2026-11-24-intel/` (`bench-t1.*`,
`bench-t8.*`). Reproduce as in "Reproduce" below, with `--threads 8`; the
Windows build uses the Visual Studio generator, so the executable is
`build/Release/otfft_bench.exe`.

Algorithm selection baseline (ffttune), Intel Core Ultra 7 268V
---------------------------------------------------------------

Baseline for roadmap item R1.8 (re-tune the per-size algorithm table in
`src/otfft_algo.cpp`). Both OTFFT versions pick one algorithm per power-of-two
length: upstream from a table generated by its `ffttune` tool, the fork from a
fixed table. This section records which algorithm is fastest on the Intel
notebook above and how much the fork's table loses. **Nothing was changed in
the library.**

Setup: one thread, AVX2 code compiled with MSVC `/O2`, same machine and state
as the section above. Two measurements:

*   **Upstream `ffttune` 11.6e**, built as released (`/O2 /arch:AVX2`) and run
    with no arguments. It times upstream's own classes (mean of up to 16 runs
    of a forward plus an inverse transform, outliers dropped).
*   **The fork's own classes**, timed by a small harness
    (`forktune.cpp`, kept with the data). It calls the `instance()` factories
    of the fork's AVX2 backend directly, runs a forward plus an inverse
    transform in 9 batches of about 20 ms, and takes the median. Two complete
    passes.

Algorithms: DIF4, DIT4, DIF8, DIT8, DIF16, DIT16 (AVX decimation-in-frequency
or -in-time with radix 4, 8 or 16) and SixStep.

**Fastest algorithm per length**

| log2 N | Upstream shipped | Fork now | Upstream classes, tuned here | Fork classes, pass 1 | Fork classes, pass 2 | Fork now vs fastest, pass 1 | Pass 2 |
| ---: | --- | --- | --- | --- | --- | ---: | ---: |
| 11 | DIF16 | DIF16 | DIF16 | DIF16 | DIF16 | 1.00x | 1.00x |
| 12 | DIF8 | DIT8 | DIF8 | DIF8 | DIF8 | 1.11x | 1.15x |
| 13 | DIF8 | DIF8 | DIF8 | DIF8 | DIF8 | 1.00x | 1.00x |
| 14 | DIT8 | DIT8 | DIF8 | DIF8 | DIF8 | 1.09x | 1.10x |
| 15 | DIF8 | DIT8 | DIF8 | DIF8 | DIF8 | 1.47x | 1.50x |
| 16 | DIF16 | SixStep | DIF8 | DIF8 | DIF8 | 1.32x | 1.33x |
| 17 | DIF16 | DIT8 | DIF8 | DIF8 | DIF8 | 1.65x | 1.61x |
| 18 | DIF16 | SixStep | DIF8 | DIF8 | DIF8 | 1.29x | 1.22x |
| 19 | DIF16 | SixStep | DIF8 | DIF16 | DIF16 | 1.25x | 1.26x |
| 20 | DIF16 | SixStep | DIF8 | DIF8 | DIF8 | 1.33x | 1.71x |
| 21 | SixStep | SixStep | DIF8 | DIF8 | DIF8 | 1.26x | 1.31x |
| 22 | DIF16 | SixStep | DIF8 | DIF8 | DIF8 | 1.85x | 1.68x |
| 23 | DIF16 | SixStep | DIF8 | DIF8 | DIF8 | 1.37x | 1.17x |
| 24 | DIF16 | SixStep | DIF8 | DIF8 | DIF8 | 1.80x | 1.77x |

"Fork now vs fastest" is the time of the algorithm the fork uses today divided
by the time of the fastest one in the same pass (1.00x means the fork already
uses the fastest). Lengths up to 2^10 are left out: the algorithms are within
the measurement noise there (and the two passes disagree).

What this shows:

*   On this machine DIF8 is the fastest algorithm for most lengths from 2^12
    to 2^24, with both OTFFT versions' classes. The exceptions are 2^11 (DIF16)
    and 2^19, where DIF16 and DIF8 are about 10% apart in both passes.
*   The fork's table loses 1.1x to 1.8x from 2^14 up, most at 2^15 and 2^17
    (DIT8) and for SixStep at 2^22 and 2^24. Upstream's shipped table (mostly
    DIF16) is also not the fastest here.
*   The tuning depends on the CPU, compiler and thread count. These numbers
    cover AVX2, MSVC and one thread on one Intel CPU only. They are a baseline
    to compare with, not a table to copy: the AMD Ryzen and GCC have not been
    measured, and the 2^20 and 2^22 to 2^23 ratios move by up to 0.5x between
    passes.

Raw results: `docs/benchmark-data/2026-11-24-intel/tune/`
(`upstream-ffttune.log`, `fork-avx2-run1.csv`, `fork-avx2-run2.csv` with the
time in microseconds of one forward plus one inverse transform per algorithm,
and the harness `forktune.cpp`). The harness is not part of the build; it was
compiled with
`cl /MD /openmp /O2 /std:c++17 /arch:AVX2 /DUSE_AVX2 /DOTFFT_NAMESPACE=OTFFT_AVX2 /Iinc /Isrc forktune.cpp`
and linked with `otfft_avx2.lib` and `otfft_common.lib` from a Release build.

Algorithm selection baseline (ffttune), AMD Ryzen 9 9950X
---------------------------------------------------------

Second baseline for roadmap item R1.8, measured with the fork's `ffttune` tool
(`-DOTFFT_BUILD_TOOLS=ON`, decision D12) on 2026-11-24. The question was
whether the Intel result above (DIF8 fastest from 2^12 up, fork's table 1.1x to
1.8x slower from 2^14) also holds on an AMD CPU with GCC. **Nothing was changed
in the library.**

Note that this is a different machine from the Ryzen 9 3900X in "Setup":

| Item | Value |
| --- | --- |
| CPU | AMD Ryzen 9 9950X, 16 cores / 32 threads, L2 1 MiB per core, L3 2 x 32 MiB |
| OS | Linux 7.0.0-44-generic, driver `amd-pstate-epp`, governor `powersave` (not changed: `sudo` needs a password) |
| Compiler | GCC 15.2.0, Release |
| FFTW | 3.3.10 from the Ubuntu package (`libfftw3-dev`, SSE2/AVX), found by CMake |
| Machine state | Desktop in use: an Oxygen process was busy at about 65% of one core (load average about 1.4), plus VS Code. Not closed. Threads not pinned. |

Runs (`build/Release/ffttune --backend B --threads T --out ...`, medians of 9
batches of about 20 ms, forward plus inverse transform): AVX2 with one thread
three times (r1 to r3), AVX with one thread once, AVX2 with 12 threads once.
No result was marked wrong (`-`) in any run.

**Fastest algorithm per length, AVX2, one thread**

| log2 N | Fastest r1 | Fastest r2 | Fastest r3 | Fork now | Fork now vs fastest (r1, r2, r3) | Within 5% of the fastest (r1) |
| ---: | --- | --- | --- | --- | --- | --- |
| 11 | DIF16 | DIF16 | DIT8 | DIF16 | 1.00x, 1.00x, 1.00x | DIF4, DIT4, DIT8 |
| 12 | DIT4 | DIT4 | DIT4 | DIT8 | 1.01x, 1.03x, 1.05x | DIF4, DIT8 |
| 13 | DIF4 | DIF4 | DIF4 | DIF8 | 1.06x, 1.07x, 1.09x | |
| 14 | DIF4 | DIF4 | DIF4 | DIT8 | 1.23x, 1.21x, 1.19x | |
| 15 | DIF8 | DIF8 | DIF8 | DIT8 | 1.07x, 1.07x, 1.08x | DIF4 |
| 16 | DIF4 | DIF4 | DIF4 | SixStep | 3.08x, 3.09x, 3.09x | (r2: DIF8) |
| 17 | DIF4 | DIF4 | DIF4 | DIT8 | 1.12x, 1.14x, 1.16x | |
| 18 | DIF4 | DIF4 | DIF4 | SixStep | 3.28x, 3.39x, 3.32x | |
| 19 | DIF4 | DIF4 | DIF4 | SixStep | 3.05x, 3.11x, 3.03x | |
| 20 | DIF8 | DIF8 | DIF8 | SixStep | 1.96x, 2.02x, 2.04x | |
| 21 | DIF8 | DIF8 | DIF8 | SixStep | 1.46x, 1.48x, 1.49x | DIF16 |
| 22 | DIT16 | DIT16 | DIF16 | SixStep | 1.60x, 1.60x, 1.61x | DIF16 |
| 23 | DIT16 | DIT16 | DIT16 | SixStep | 1.52x, 1.47x, 1.47x | DIF16 |
| 24 | DIT16 | DIF16 | DIF16 | SixStep | 1.66x, 1.61x, 1.64x | DIF16 |

"Fork now" is the pick in `src/otfft_algo.cpp`; the ratio is its time divided
by the fastest algorithm's time in the same run. Lengths up to 2^10 are left
out (all within noise, as on the Intel machine).

What this shows:

*   **The result is stable between runs.** The fork's slowdown differs by at
    most 0.11x between r1 and r3 at every length. The fastest algorithm changes
    between runs only where two are within 5% of each other: 2^11 (DIF16 or
    DIT8), 2^22 and 2^24 (DIT16 or DIF16). 2^12 (DIT4, DIF4 and DIT8 within 5%)
    and 2^15 (DIF8 and DIF4 within 5%) are ties too.
*   **The fork's table is clearly wrong for one thread at the large sizes.**
    SixStep is 3.0x to 3.4x slower than the fastest at 2^16, 2^18 and 2^19, 2.0x
    at 2^20, and 1.5x to 1.7x at 2^21 to 2^24. This agrees with the benchmark
    below: OTFFT falls from 36,096 MFLOPS at N=16,384 to 11,091 at N=65,536
    while FFTW stays at 38,039. Below 2^16 the loss is small (at most 1.2x,
    and 1.0x at 2^11).
*   **Different from the Intel result.** There DIF8 was fastest almost everywhere
    from 2^12 up. Here DIF4 is fastest at 2^13, 2^14 and 2^16 to 2^19, DIF8
    only at 2^15, 2^20 and 2^21, and DIT16 or DIF16 (about equal) from 2^22. At
    2^22 to 2^24 DIT16 or DIF16 is 1.2x to 1.3x faster than DIF8 (r1). What both machines agree on is
    that SixStep is not the best one-thread choice for 2^16 and up, and that
    DIT8 at 2^15 and 2^17 is not either.
*   **AVX (r1).** Same picture as AVX2, with ties moving (2^17 DIF8 or DIT8
    within 5%, 2^21 and 2^22 DIF16 first). The fork's slowdown is the same
    within 0.1x.
*   **12 threads (r1 only).** The picture reverses. SixStep is fastest at
    2^13 to 2^18, 2^20, 2^22 and 2^24, where the fork's pick is SixStep
    already (1.00x) at 2^16, 2^18, 2^20, 2^22 and 2^24 and 1.25x to 1.38x slower
    at 2^13, 2^14, 2^15 and 2^17 (DIF8 and DIT8). At 2^19, 2^21 and 2^23 SixStep
    is not fastest: the fork's pick is 4.1x, 3.2x and 2.0x slower than DIF16,
    DIT8 and DIT16. One run only, so the odd 2^19 and 2^21 results are not
    established. The threads were not pinned and 12 of 32 logical CPUs were
    used.

**Do the data suggest changing the table?** Yes for one thread: a
Ryzen/GCC table with DIF4 at 2^13, 2^14, 2^16 to 2^19, DIF8 at 2^15, 2^20 and
2^21 and DIT16 from 2^22 would remove the 1.5x to 3.4x loss above 2^16 on this
machine. But the table has no thread dimension, and the 12-thread run shows
that the best choice for 12 threads (SixStep) is the worst one for one
thread. So a change should wait for repeated multi-thread runs (the odd
2^19 and 2^21 results first), and for a run on the Intel machine with GCC or Clang
to separate the CPU from the compiler. That is a separate pull request with
a test (AGENTS.md rule 1). This pull request proposes no table.

**Complex FFT on this machine (benchmark, GCC, MFLOPS, powers of two)**

The earlier tables are from the 3900X, so these are new numbers.

| N | OTFFT 1 thread | FFTW-measure 1 thread | PocketFFT 1 thread | OTFFT 12 threads | FFTW-measure 12 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 55,485 | 69,968 | 11,854 | 56,064 | 11,362 |
| 16,384 | 36,096 | 43,903 | 14,153 | 20,729 | 76,803 |
| 65,536 | 11,091 | 38,039 | 10,799 | 48,060 | 138,281 |
| 262,144 | 11,883 | 35,941 | 10,639 | 51,858 | 113,293 |
| 1,048,576 | 10,998 | 17,949 | 8,557 | 61,105 | 140,947 |
| 4,194,304 | 8,053 | 14,879 | 5,840 | 26,010 | 30,788 |

OTFFT is 1.0x to 1.3x behind FFTW with one thread up to N=16,384 and 1.6x to
3.4x behind from N=65,536. The OTFFT column is the library's default pick (the
table in question), so part of that gap is the SixStep problem above. All sizes,
the backends and the plan times are in the CSV files.

Limits: one CPU, one compiler (GCC 15.2.0), no `performance` governor
(`powersave` with `amd-pstate-epp`, so clock speed varied with load; the CPU
reports a 5.76 GHz maximum), another program running during all runs, threads
not pinned, and three runs for the main case but one each for AVX and 12
threads. Run-to-run differences under 5% are noise. FFTW here is the
distribution package (SSE2/AVX), not the AVX2 build used for the 3900X
numbers, so the FFTW columns are not comparable with the earlier ones.

Raw results: `docs/benchmark-data/2026-11-24-ryzen-linux/` (`bench-t1.*`,
`bench-t12.*` from `otfft_bench --kinds complex`; the `.log` files are from a
second run with the same command, whose results agree with the CSVs within 7%
at the sizes compared) and
`docs/benchmark-data/2026-11-24-ryzen-linux/tune/`
(`tune-avx2-t1-r1..r3`, `tune-avx-t1-r1`, `tune-avx2-t12-r1`, each as `.log`
with the full table and `.txt` with the suggested `case` lines).

Algorithm selection baseline (ffttune), AMD Ryzen 9 3900X
---------------------------------------------------------

Third baseline for roadmap item R1.8, measured with `ffttune` (`-DOTFFT_BUILD_TOOLS=ON`,
decision D12) on 2026-11-24, on the Ryzen 9 3900X of "Setup". Information only:
**nothing was changed in the library**, no table is proposed here.

| Item | Value |
| --- | --- |
| CPU | AMD Ryzen 9 3900X (Zen 2), 12 cores / 24 threads, L2 512 KiB per core, L3 4 x 16 MiB, AVX2 and FMA, no AVX-512 |
| OS | Linux 7.0.0-44-generic, governor `schedutil` |
| Compiler | GCC 15.2.0, Release |
| Machine state | Desktop session, no other program started during the runs (load average 0.6 before them). Threads not pinned. |

Runs (`build-tune/Release/ffttune --backend B --threads T --out ...`, medians of 9
batches of about 20 ms, forward plus inverse transform): AVX2 with 1 thread three
times (r1 to r3), AVX2 with 12 threads three times, AVX with 1 thread once. No
result was marked wrong (`-`) in any run.

**Fastest algorithm per length, AVX2** (slowdown of the fork's current pick against
the fastest, run r1)

| log2 N | 1 thread: fastest (r1, r2, r3) | Fork now (serial) | Fork now vs fastest | 12 threads: fastest (r1, r2, r3) | Fork now (threaded) | Fork now vs fastest |
| ---: | --- | --- | ---: | --- | --- | ---: |
| 11 | DIF16, DIF16, DIF16 | DIF16 | 1.00x | DIF16, DIF16, DIF16 | (serial) | |
| 12 | DIF4, DIF4, DIF4 | DIT8 | 1.93x | DIF4, DIF4, DIF4 | (serial) | |
| 13 | DIF4, DIF4, DIF4 | DIF8 | 1.10x | DIF4, DIF4, DIF4 | (serial) | |
| 14 | DIF4, DIF4, DIF4 | DIF8 | 1.10x | DIF4, DIT4, DIF4 | (serial) | |
| 15 | DIF8, DIF8, DIF8 | DIF8 | 1.00x | DIF8, DIF8, DIF8 | DIT8 | 1.35x |
| 16 | DIF4, DIF4, DIF4 | DIF4 | 1.00x | DIF4, DIF4, DIF4 | SixStep | 1.28x |
| 17 | DIF4, DIF4, DIF4 | DIF8 | 1.51x | DIF4, DIF4, DIF4 | DIT8 | 2.23x |
| 18 | DIF4, DIF4, DIF4 | DIF8 | 1.51x | SixStep, SixStep, SixStep | SixStep | 1.00x |
| 19 | DIF16, DIF16, DIF16 | DIF8 | 1.06x | DIF16, DIF16, DIF16 | SixStep | 1.06x |
| 20 | DIF8, DIF16, DIF16 | DIF8 | 1.00x | SixStep, SixStep, SixStep | SixStep | 1.00x |
| 21 | SixStep, SixStep, SixStep | DIF8 | 1.31x | SixStep, SixStep, SixStep | SixStep | 1.00x |
| 22 | SixStep, SixStep, SixStep | DIF16 | 1.10x | SixStep, SixStep, SixStep | SixStep | 1.00x |
| 23 | DIF16, DIF16, DIF16 | DIF16 | 1.00x | SixStep, SixStep, SixStep | SixStep | 1.00x |
| 24 | DIF8, DIF8, DIF16 | DIF8 | 1.00x | DIF16, SixStep, SixStep | SixStep | 1.00x |

"Fork now" is the pick in `src/otfft_algo.cpp` at the time of the run (the 1-thread
table for 1 thread; for 12 threads the threaded table from 2^15, the serial table
below that). Lengths up to 2^10 are left out. The 12-thread columns for 2^11 to 2^14
show what is fastest, but the library uses the serial table there.

What this shows:

*   **The fastest class is stable between runs.** It changes only where two classes are
    within about 1%: 2^20 and 2^24 with 1 thread (DIF8 and DIF16), 2^14 with 12 threads
    (DIF4 and DIT4), 2^24 with 12 threads (DIF16 and SixStep). The odd 2^19 and 2^21
    results of the 12-thread run on the 9950X do not repeat here.
*   **1 thread.** DIF4 is fastest at 2^12 to 2^14 and 2^16 to 2^18, DIF8 at 2^15, DIF16 at
    2^11 and 2^19 (DIF8 within 6%), SixStep at 2^21 and 2^22, and DIF16 or DIF8 at 2^23 and
    2^24. The fork's serial table is 1.51x slower than the fastest at 2^17 and 2^18, 1.31x
    at 2^21, and at most 1.10x elsewhere from 2^13 (2^12 is 1.93x, but at 0.016 ms).
    SixStep is fastest here at 2^21 and 2^22, unlike on the 9950X.
*   **12 threads.** SixStep is fastest at 2^18 and from 2^20 to 2^23, and the fork picks
    it there. Below 2^18 the serial DIF4 or DIF8 beats the threaded classes, including
    SixStep: the fork's threaded pick is 2.23x slower at 2^17 (DIT8), 1.28x at 2^16
    (SixStep) and 1.35x at 2^15 (DIT8). At 2^19 DIF16 is 1.06x faster than SixStep.
*   **AVX (1 thread, r1).** The same classes as AVX2 except 2^19 (DIT16 instead of DIF16,
    within 5%) and 2^24 (DIF8, as in two AVX2 runs). The best AVX time is 0% to 14% slower
    than the best AVX2 time, 1.14x at 2^21 and at most 1.09x at the other sizes from 2^11.

Limits: one CPU, one compiler (GCC 15.2.0), governor `schedutil` (not `performance`),
threads not pinned (12 of 24 logical CPUs used, not necessarily one per core), AVX
measured once. Run-to-run differences under 5% are noise. The Intel notebook and the
9950X are compared in their own sections; the library was not built or run with these
data in any other way.

Raw results: `docs/benchmark-data/2026-11-24-ryzen3900x-linux/tune/`
(`tune-avx2-t1-r1..r3`, `tune-avx2-t12-r1..r3`, `tune-avx-t1-r1`, each as `.log` with
the full table and `.txt` with the suggested `case` lines).

Tuning file on the Ryzen 9 3900X (R1.8, D22, D23)
-------------------------------------------------

Does the run-time tuning file give the speed that the `ffttune` data of the section above
predicts? Measured on 2026-11-24 on the Ryzen 9 3900X (GCC 15.2.0, Release, `schedutil`
governor, threads not pinned). **Nothing was changed in the library.** The only code change is
the `--tuning FILE` option of `otfft_bench`, which calls `OTFFT::loadTuningFile` before the runs.

Steps:

1.  `ffttune --backend avx2 --threads 1 --out tuning-avx2-serial.txt` (about 3 minutes; the
    library accepted the file). Same picks as the three runs of the section above from 2^11
    up, except two ties (2^19 DIT16, 2^20 DIF16).
2.  `otfft_bench --kinds complex --sizes pow2 --lib OTFFT-avx2 --threads 1` with the built-in
    tables ("default") and with `--tuning tuning-avx2-serial.txt` ("tuned"), run alternately,
    default first, three rounds. The benchmark times one forward plus one inverse transform
    with the copy that the in-place complex transform needs (see the header of
    `benchmarks/bench.cpp`).

**Complex FFT, powers of two, AVX2, one thread: time of the library's default tables against
the tuning file** (median of 3 rounds)

| N | log2 N | Default table picks | Tuned file picks | Default (us) | Tuned (us) | Speedup | Per round |
| ---: | ---: | --- | --- | ---: | ---: | ---: | --- |
| 16 | 4 | DIF4 | DIT4 | 0.0 | 0.0 | 0.99x | 1.44, 0.90, 0.96 |
| 64 | 6 | DIF8 | DIF8 | 0.1 | 0.1 | 1.03x | 1.04, 1.03, 0.98 |
| 256 | 8 | DIF8 | DIF4 | 0.3 | 0.3 | 1.06x | 1.06, 1.06, 1.02 |
| 1,024 | 10 | DIF4 | DIF4 | 1.7 | 1.7 | 1.01x | 1.01, 1.03, 0.97 |
| 4,096 | 12 | DIT8 | DIF4 | 10.4 | 8.8 | 1.18x | 1.20, 1.20, 1.14 |
| 16,384 | 14 | DIF8 | DIF4 | 60.7 | 42.8 | 1.42x | 1.42, 1.42, 1.44 |
| 65,536 | 16 | DIF4 | DIF4 | 210.0 | 205.7 | 1.02x | 1.03, 1.02, 1.00 |
| 262,144 | 18 | DIF8 | DIF4 | 1,822.9 | 1,208.6 | 1.51x | 1.48, 1.64, 1.63 |
| 1,048,576 | 20 | DIF8 | DIF16 | 17,418.0 | 16,275.7 | 1.07x | 1.01, 1.12, 1.00 |
| 4,194,304 | 22 | DIF16 | DIF16 | 83,662.4 | 83,709.0 | 1.00x | 1.00, 1.01, 1.00 |

Speedup is default time divided by tuned time (above 1 the tuning file is faster). The
"picks" columns are the algorithm in the tables; the lengths where both pick the same
algorithm (2^6, 2^10, 2^16, 2^22) show the noise level: 1.00x to 1.03x in the median, single
rounds from 0.97x to 1.04x. N = 16 (a time of 15 to 22 ns; the file picks DIT4, a tie within
5%) is too short to read: single rounds from 0.90x to 1.44x.

What this shows:

*   **The tuning file works end to end.** Where it picks another algorithm than the built-in
    table, the transform is faster at 2^12 (1.18x), 2^14 (1.42x) and 2^18 (1.51x), and
    1.06x at 2^8 and 1.07x at 2^20, the last with one round at 1.00x.
*   **The gain agrees with the baseline** at 2^18, where the `ffttune` data predicts DIF8 1.51x
    slower than DIF4 (measured 1.51x) and DIT8 at 2^12 (1.93x predicted for `ffttune`'s
    forward plus inverse of the bare transform; 1.18x measured through the library).
    At 2^14 the measured gain (1.42x) is larger than the 1.10x of the baseline: not explained
    here; the three rounds agree with each other (1.42x to 1.44x).
*   **No loss anywhere:** no length is slower with the file than with the built-in table by
    more than the noise of the same-algorithm lengths.
*   **For other CPUs the built-in table is still the choice**, since it is the compromise
    over the Intel notebook and the two Ryzens (D14).

Limits: other work was running on this machine during the runs (another project's
benchmark, `otfft-rs`, took about 100% of one core in the load checks, see
`ab-*.load`); the runs alternate default and tuned to spread this, and three rounds agree
for the lengths with a gain, but the numbers are not from an idle machine. Not every power of
two was run (every second one from 2^4: `otfft_bench` `pow2`). One thread, one backend (AVX2),
one compiler, one CPU. The tuning file was made on this machine in the same session.
The 12-thread table was not tuned or measured.

Raw results: `docs/benchmark-data/2026-11-24-ryzen3900x-linux/tuning-file/`
(`tuning-avx2-serial.txt` and `.log`, `ab-default-r1..r3.csv`, `ab-tuned-r1..r3.csv` with the
matching `.log` and `.load` files).

Tuning file with 12 threads on the Ryzen 9 3900X (R1.8, R1.6, issue #19)
------------------------------------------------------------------------

The 12-thread counterpart of the section above, measured on 2026-11-24 on the Ryzen 9 3900X
(GCC 15.2.0, Release, `schedutil` governor, threads not pinned) after the other work on the
machine had finished: in every load check the busiest process besides the benchmark was
`gnome-shell` at about 6% (`*.load` files). **Nothing was changed in the library.**

Steps:

1.  `ffttune --backend avx2 --threads 12 --out tuning-avx2-threaded-rN.txt`, three runs (r1 to
    r3). The fastest class is the same in all three runs at every length from 2^11 except 2^19
    (SixStep in r1, DIF16 in r2 and r3, within 6%): DIF4 at 2^12 to 2^14, 2^16 and 2^17, DIF8
    at 2^15, SixStep from 2^18. The library uses the threaded table only from 2^15 (CFFT-8).
2.  The file of r1 (chosen before the benchmark, not picked afterwards) against the built-in
    tables: `otfft_bench --kinds complex --sizes pow2all --lib OTFFT-avx2 --threads 12
    --min-n 32768`, with and without `--tuning`, alternately, three rounds, default first.
    An earlier run of the same kind over every second power of two (`ab-t12-*`) gave the same
    result where the lengths overlap.

**Complex FFT, powers of two, AVX2, 12 threads: the built-in threaded table against the tuning
file** (median of 3 rounds)

| N | log2 N | Built-in picks | File picks | Default (us) | Tuned (us) | Speedup | Per round |
| ---: | ---: | --- | --- | ---: | ---: | ---: | --- |
| 32,768 | 15 | DIT8 | DIF8 | 114.9 | 91.4 | 1.26x | 1.52, 1.26, 0.81 |
| 65,536 | 16 | SixStep | DIF4 | 358.1 | 214.3 | 1.67x | 1.61, 1.75, 1.60 |
| 131,072 | 17 | DIT8 | DIF4 | 1,146.3 | 457.4 | 2.51x | 2.58, 2.54, 2.38 |
| 262,144 | 18 | SixStep | SixStep | 1,555.0 | 1,544.1 | 1.01x | 1.02, 0.98, 0.99 |
| 524,288 | 19 | SixStep | SixStep | 4,092.1 | 4,051.6 | 1.01x | 0.93, 1.05, 1.01 |
| 1,048,576 | 20 | SixStep | SixStep | 6,071.0 | 6,185.0 | 0.98x | 0.99, 0.98, 0.99 |
| 2,097,152 | 21 | SixStep | SixStep | 15,823.2 | 16,960.2 | 0.93x | 0.91, 0.92, 1.00 |
| 4,194,304 | 22 | SixStep | SixStep | 46,277.4 | 40,326.5 | 1.15x | 1.09, 1.17, 1.12 |
| 8,388,608 | 23 | SixStep | SixStep | 86,125.5 | 85,200.8 | 1.01x | 0.97, 1.01, 1.02 |
| 16,777,216 | 24 | SixStep | SixStep | 200,666.2 | 205,795.4 | 0.98x | 1.00, 1.00, 0.94 |

What this shows:

*   **Large gains where the built-in table is wrong.** 2^17: 2.51x (three rounds from 2.38x to
    2.58x). 2^16: 1.67x (1.60x to 1.75x). Both are lengths where a serial class (DIF4) beats
    every threaded class, as the baseline above showed (the built-in picks are 1.28x and
    2.23x slower than the fastest there in `ffttune`).
*   **2^15 is not established.** The median is 1.26x but the rounds are 1.52x, 1.26x and 0.81x
    (a time of about 100 us).
*   **No effect where both tables pick the same algorithm** (2^18 and up), as expected. These
    rows give the noise: single rounds from 0.91x to 1.17x, and the medians 0.93x at 2^21 and
    1.15x at 2^22. Controls at N = 4,194,304 (three alternating pairs each, `ctl4m-*` and
    `ctl2-*`), speedup as default over tuned: 0.86x to 0.96x with the tuned file, and, with a
    file that changes no choice (`ctl-irrelevant-tuning.txt`), 1.01x to 1.10x. So
    differences up to about 15% at 2^21 and above with 12 threads are not a result.
*   **The built-in default for 2^16 and 2^17 is wrong on this machine** for 12 threads, and a
    tuning file fixes it without a rebuild. Whether the built-in default should change is a
    separate decision (Intel notebook and the 9950X have not been measured with this file).

**Against FFTW and against one thread (issue #19)**, same machine, later the same day, after
`libfftw3-dev` was installed. FFTW 3.3.10 with `FFTW_MEASURE` (the distribution package,
`sse2-avx`, not an AVX2 build) and its OpenMP threads. `otfft_bench --kinds complex --sizes
pow2all --min-n 4096 --lib ...`; per library, 12 threads: default and tuned OTFFT and FFTW
alternately, three rounds, then 1 thread: default OTFFT and FFTW, three rounds. Median of 3
rounds, time in microseconds for one forward plus one inverse transform as in the table above.
"Tuned" is the file `tuning-avx2-threaded-r1.txt` from above.

| log2 N | OTFFT 1 thread | FFTW 1 thread | OTFFT 12 default | OTFFT 12 tuned | FFTW 12 | OTFFT 12 over 1 thread (default / tuned) | FFTW 12 over 1 thread | OTFFT over FFTW at 12 threads (default / tuned) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 10.1 | 8.9 | 10.3 | 10.1 | 17.0 | 0.98x / 1.00x | 0.53x | 0.61x / 0.60x |
| 13 | 28.7 | 21.0 | 28.5 | 28.8 | 24.5 | 1.01x / 1.00x | 0.86x | 1.16x / 1.18x |
| 14 | 59.3 | 52.7 | 43.6 | 43.0 | 37.6 | 1.36x / 1.38x | 1.40x | 1.16x / 1.15x |
| 15 | 88.9 | 116.1 | 113.2 | 126.5 | 61.9 | 0.78x / 0.70x | 1.87x | 1.83x / 2.04x |
| 16 | 212.1 | 262.5 | 362.9 | 230.7 | 112.2 | 0.58x / 0.92x | 2.34x | 3.23x / 2.06x |
| 17 | 678.2 | 574.6 | 1,141.9 | 471.8 | 215.6 | 0.59x / 1.44x | 2.67x | 5.30x / 2.19x |
| 18 | 1,688.2 | 1,347.4 | 1,513.7 | 1,547.7 | 425.8 | 1.12x / 1.09x | 3.16x | 3.55x / 3.63x |
| 19 | 5,294.7 | 5,099.0 | 4,293.9 | 4,030.4 | 862.5 | 1.23x / 1.31x | 5.91x | 4.98x / 4.67x |
| 20 | 15,731.2 | 12,250.6 | 6,166.6 | 6,147.8 | 3,803.2 | 2.55x / 2.56x | 3.22x | 1.62x / 1.62x |
| 21 | 33,863.9 | 26,044.7 | 16,582.6 | 15,989.2 | 8,678.9 | 2.04x / 2.12x | 3.00x | 1.91x / 1.84x |
| 22 | 84,158.1 | 120,633.6 | 46,171.1 | 41,400.8 | 21,354.4 | 1.82x / 2.03x | 5.65x | 2.16x / 1.94x |
| 23 | 180,790.0 | 427,176.1 | 87,630.3 | 86,986.7 | 46,725.1 | 2.06x / 2.08x | 9.14x | 1.88x / 1.86x |
| 24 | 400,878.0 | 955,365.3 | 200,589.2 | 201,946.4 | 201,859.4 | 2.00x / 1.99x | 4.73x | 0.99x / 1.00x |

"Over 1 thread" is the 1-thread time divided by the 12-thread time (above 1 means the
threads help). "OTFFT over FFTW" is the OTFFT time divided by the FFTW time at 12 threads
(above 1 means OTFFT is slower). The tuned column is a different table than the built-in one
only at 2^15 to 2^17, so differences elsewhere are noise (up to about 15% from 2^21).

What this shows:

*   **Issue #19 still holds for the built-in table at 2^15 to 2^17.** With 12 threads OTFFT is
    slower than with one thread: 0.78x, 0.58x and 0.59x. With the tuning file the loss goes
    away (0.70x at 2^15, which is within noise there, 0.92x at 2^16) or becomes a gain (1.44x at
    2^17). N = 16,384 (2^14) is no longer a loss (1.36x), as D17 intended.
*   **FFTW is faster than OTFFT with 12 threads from 2^13 to 2^23**, by 1.2x to 5.3x with the
    built-in table: the biggest gaps are at 2^17 to 2^19 (3.6x to 5.3x). With the tuning file
    the gap at 2^16 and 2^17 shrinks from 3.2x and 5.3x to 2.1x and 2.2x; at 2^18 and 2^19 it
    stays at 3.6x and 4.7x (SixStep in both). OTFFT is faster at 2^12 (FFTW's threads make it
    slower than its own 1 thread) and equal at 2^24.
*   **Scaling above the break-even is poor**: at 2^18 and 2^19 OTFFT gains 1.1x to 1.3x with
    12 threads, and 1.8x to 2.6x from 2^20, where FFTW gains 3.0x to 9.1x. This is the second
    part of issue #19 (scaling at large N); the tuning file does not change it.
*   **One thread** (for orientation): OTFFT's time is 0.4x to 1.4x of FFTW's. At 2^22 to 2^24
    FFTW's one-thread times are the slowest in the table (up to 2.4x OTFFT's), but
    `otfft_bench` limits each FFTW plan to 10 s, so its large plans may not be the best FFTW
    can do. Do not read the large one-thread FFTW numbers as FFTW's best.

Limits: one CPU, one backend (AVX2), one compiler, 12 of 24 logical CPUs. The tuning file was
made on this machine in the same session. Other thread counts were not run. FFTW is the
distribution package (SSE2 and AVX code, no AVX2 or FMA), planned with `FFTW_MEASURE` and a
10 s time limit. The Intel notebook and the 9950X were not run with this file.

Raw results: `docs/benchmark-data/2026-11-24-ryzen3900x-linux/threaded/`
(`tuning-avx2-threaded-r1..r3.txt` and `.log`; `all-t12-default-rN.csv`,
`all-t12-tuned-rN.csv`; `ab-t12-*` for every second power of two; `ctl4m-*`, `ctl2-*` and
`ctl-irrelevant-tuning.txt` for the noise controls; `*.load` for the machine state).

Lengths with factors 3, 5 and 7 against FFTW on the Ryzen 9 3900X (R1.5, issue #18)
------------------------------------------------------------------------------------

The repeat of the FFTW comparison of roadmap item R1.5 and issue #18 on the machine where the
issue was measured, after the radix-7 butterfly (D15) and the symmetric radix-3 and radix-5
butterflies (D16). Measured on 2026-11-24 (GCC 15.2.0, Release, `schedutil` governor, one
thread, complex FFT, AVX2 backend of OTFFT) after the other work on the machine had finished:
in every load check the busiest process besides the benchmark was `gnome-shell` at about 6%.
**Nothing was changed in the library.**

`otfft_bench --kinds complex --sizes smooth --lib NAME --threads 1`, with `OTFFT-avx2` and
`FFTW-measure` (FFTW 3.3.10, distribution package `sse2-avx`, `FFTW_MEASURE`) run alternately,
three rounds. Median of the 3 rounds; MFLOPS is the benchmark's equivalent rate
(5 N log2 N / time), higher is better. "Before" is the table of issue #18, measured with the
library before the changes and FFTW 3.3.8 (AVX2 build) on this CPU.

| N | Factors | OTFFT now (MFLOPS) | FFTW now (MFLOPS) | OTFFT before | FFTW before | FFTW over OTFFT now | before | OTFFT time over PocketFFT now | Per round (OTFFT time over FFTW) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 480 | 2^5 3 5 | 13,675 | 28,580 | 10,676 | 30,314 | 2.09x | 2.84x | 0.45x | 2.14, 2.00, 2.05 |
| 1,000 | 2^3 5^3 | 11,840 | 25,438 | 8,036 | 25,948 | 2.15x | 3.23x | 0.56x | 2.10, 2.07, 2.16 |
| 3,000 | 2^3 3 5^3 | 11,332 | 26,177 | 7,816 | 27,562 | 2.31x | 3.53x | 0.62x | 2.33, 2.21, 2.30 |
| 10,080 | 2^5 3^2 5 7 | 12,635 | 22,753 | 2,271 | 25,754 | 1.80x | 11.34x | 0.31x | 1.84, 1.69, 1.80 |
| 100,000 | 2^5 5^5 | 10,950 | 21,820 | 6,452 | 21,674 | 1.99x | 3.36x | 0.42x | 1.99, 2.02, 1.99 |
| 1,000,000 | 2^6 5^6 | 6,000 | 9,509 | 4,959 | 9,625 | 1.58x | 1.94x | 0.54x | 1.58, 1.58, 1.59 |

What this shows:

*   **The gap to FFTW is now 1.6x to 2.3x, before 1.9x to 11.3x.** The worst case of the issue,
    N = 10,080 with a factor 7, went from 2,271 to 12,635 MFLOPS (5.6x faster) and from 11.3x
    to 1.8x behind FFTW. Lengths with factors 3 and 5 only gained 1.3x to 1.7x
    (480 to 100,000) and N = 1,000,000 1.2x.
*   **The rounds agree** within 0.1x to 0.15x per length (0.15x at N = 10,080).
*   **OTFFT is now faster than PocketFFT at every length here** (0.31x to 0.62x of its time);
    in the issue PocketFFT was 3.4x faster than OTFFT at N = 10,080.
*   **The gap that remains is the same on the Intel notebook** (1.9x to 2.2x, R1.5) and on this
    CPU (1.6x to 2.3x), so it does not look specific to one machine or compiler.
    Not analysed: where the remaining time goes (pass structure, radix 9, AVX versions of the
    passes).

Limits: one CPU, one thread, one compiler, one backend (AVX2). The FFTW of the issue was another
build (3.3.8, AVX2) than the one used now (3.3.10, `sse2-avx` package); FFTW's own rates
differ by up to 12% between the two (N = 10,080: 25,754 and 22,753), so the "before" and "now"
ratios are not exactly comparable. The OTFFT "before" numbers are from the benchmark table of
the issue, not repeated with the old library. Six lengths only; the lengths with factors 11 and
13 and other large primes below 101 were not run.

Raw results: `docs/benchmark-data/2026-11-24-ryzen3900x-linux/mixed-radix/`
(`smooth-OTFFT-avx2-rN` and `smooth-FFTW-measure-rN`, each as `.csv`, `.log` and `.load`).

Why SixStep scales poorly above 2^18 (analysis, issue #19, R1.6)
---------------------------------------------------------------

Analysis, no library change. Question: with 12 threads OTFFT gains only 1.1x to 1.3x at 2^18 and
2^19 and 1.8x to 2.6x from 2^20, where FFTW gains 3.0x to 9.1x (table "Against FFTW and against
one thread" above). Measured on 2026-11-24 on the Ryzen 9 3900X (Zen 2; GCC 15.2.0, `-O3`,
AVX2 and FMA), machine quiet (busiest other process `gnome-shell` at about 6%). `perf` was not
usable (`perf_event_paranoid` is 4), so the measurements use small programs that call the
library's own kernels. The programs and raw output are in
`docs/benchmark-data/2026-11-24-ryzen3900x-linux/sixstep-analysis/`.

**How the code is built.** For an even log2 N the complex FFT with SixStep runs five passes over
the whole array (`src/otfft_sixstepsq.h`, `part2` and `part3`): a transpose, the row FFTs, the
twiddle multiplication fused with a transpose, the row FFTs again, a transpose. Each pass is a
parallel loop with a barrier at the end, and each pass splits the work differently (a loop over
the triangle of block pairs, or over rows). Odd log2 N (2^19, 2^21) runs the eight-step code
(`src/otfft_eightstep.h`), which calls the same parts; it was not analysed separately.

**Tools** (copies in the data directory; they `#include` `src/otfft_algo_sixstep.cpp` and are not
part of the build):

*   `phases.cpp` times the five passes separately per thread count, schedule and placement.
*   `bw.cpp` and `own.cpp` measure how fast threads can sweep an array when each thread keeps its
    own part, and when it sweeps data that another thread wrote in the previous sweep.

**1. The passes do not scale** (`phases`, N = 2^18, static schedule, median of 41, time in us)

| Threads | Transpose 1 | Row FFTs 1 | Twiddle and transpose | Row FFTs 2 | Transpose 2 | Total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 218 | 356 | 217 | 363 | 220 | 1,380 |
| 2 | 204 | 293 | 194 | 281 | 191 | 1,174 |
| 3 | 197 | 235 | 187 | 237 | 192 | 1,050 |
| 4 | 134 | 216 | 158 | 215 | 167 | 891 |
| 6 | 135 | 179 | 194 | 183 | 195 | 892 |
| 8 | 165 | 169 | 240 | 172 | 239 | 985 |
| 12 | 101 | 175 | 210 | 178 | 209 | 876 |

The transposes and the twiddle pass barely change from 4 threads on. The one-thread row of this table
comes from a test program that was compiled faster than the library (see "Correction" in the next
section): the library's own one-thread time at 2^18 is about 2,500 us, not 1,380 us. Against that, 12 threads
make the static six-step 3.4x faster (2,603 to 756 us) and the shipped guided one 2.0x (2,471 to 1,207
us). The 12-thread rows are not affected. At N = 2^20 the one-thread total of the test program is 15,469 us
(the 32 MiB of x and y do not fit one 16 MiB L3 slice) and 3,174 us with 12 threads.

**2. A pass that reads data written by another thread is slow** (`own`, array of 4 MiB, 12
threads on CPUs 0 to 11, one in-place sweep, median of 50)

| Sweep of data last written by | Time (us) | Rate |
| --- | ---: | ---: |
| the same thread | 8 | 1,033 GB/s |
| thread t+1 (usually the same L3 slice) | 70 | 121 GB/s |
| thread t+3 or t+6 (another L3 slice) | 207 and 209 | 41 and 40 GB/s |

The L3 of this CPU is four slices of 16 MiB, one per three cores (CPUs 0 to 2 with 12 to 14,
3 to 5, 6 to 8, 9 to 11 share a slice); a thread cannot use the cache of another slice, the data
has to move over the Infinity Fabric. With 16 MiB the rates are the same (948, 120 and 41 GB/s).
In `bw` a thread sweeping its own part gets 750 to 880 GB/s (12 threads, 4 and 16 MiB), so the
memory system is not the limit; the ownership of the data is.

The five passes read and write 8 MiB each at N = 2^18. At 40 to 120 GB/s that is 70 to 210 us
per pass, 350 to 1,050 us for five. The measured passes with 12 threads on 12 distinct cores
(pinned to CPUs 0 to 11) add up to 744 us (105, 141, 174, 139 and 175 us, which is 48 to 80
GB/s). So each pass pays for moving the array between the caches of different cores, because
each pass splits the data differently from the one before.

**3. Placement matters, but not enough to fix it.** In the harness at N = 2^18 three threads in
one L3 slice need 809 us, three threads in three slices 1,063 us (the data of x and y fit one
slice). At N = 2^20 it is the other way round (7,940 us in one slice, 3,891 us in three), because
x and y do not fit one slice. With the library (`otfft_bench`, 12 threads, three alternating
rounds, `OMP_PROC_BIND=true OMP_PLACES=cores` against unset) pinning gives 0.98x to 1.14x at
2^16 to 2^24 (1.10x at 2^16, 1.14x at 2^19, 1.13x at 2^21, the others within 5%). So pinning is
worth recommending for a deployment, but it does not change the picture.

**4. The guided schedule is slower than the static one on this machine.** From 2^18 the library
uses `schedule(guided)` (`part3`, D20, chosen on the Intel notebook). In the harness, 12
threads, three rounds each, forward transform only (total of the five passes, us):

| log2 N | Placement | Static | Guided | Guided over static |
| ---: | --- | ---: | ---: | ---: |
| 18 | unbound | 878 | 1,232 | 1.40x |
| 18 | pinned CPUs 0 to 11 | 771 | 1,271 | 1.65x |
| 20 | unbound | 3,181 | 4,775 | 1.50x |
| 20 | pinned CPUs 0 to 11 | 2,594 | 4,780 | 1.84x |
| 22 | unbound | 33,679 | 35,121 | 1.04x |
| 22 | pinned CPUs 0 to 11 | 32,095 | 34,362 | 1.07x |

The rounds agree within about 5%. With the library, a build in which the static schedule is used
for every size (a one-line local change of `OMP_THRESHOLD2` in `src/otfft_sixstepsq.h`,
reverted, not committed), `otfft_bench`, 12 threads, complex FFT, three alternating rounds
against the built-in code: 2^18 1.16x faster (1.12x to 1.21x), 2^20 1.16x (1.12x to 1.24x), 2^16,
2^17 and the odd sizes 2^19 and 2^21 unchanged (0.98x to 1.01x, they do not use this code or are
below the threshold), 2^22 0.98x, 2^23 0.97x and 2^24 0.93x (one round at 0.88x). The gain
through the library is smaller than in the harness because the library benchmark times the
forward and the inverse transform and a copy, and the odd sizes are not affected. A static
schedule keeps the same rows and block pairs on the same core call after call, a guided one does
not.

What this suggests (hypotheses, not tested by a change to the library):

*   **A cheap change:** a static schedule for the square six-step code on this machine up to 2^21
    or 2^22 would give about 1.16x at 2^18 and 2^20. D20 chose guided from the Intel notebook,
    where guided was neutral to 16% slower at 2^18 to 2^20 with 4 threads and up to 1.44x faster
    with 8: the best schedule depends on CPU and thread count. Choosing it per machine (the
    tuning file, D22) or per thread count is an option; changing the built-in default needs the
    Intel notebook and the 9950X measured.
*   **The real limit is the number of passes over data that changes owner.** Five passes at
    40 to 120 GB/s cost about what is measured. A scheme with fewer exchanges between the cores
    should scale better. The first column FFTs can run vertically on pairs of adjacent columns
    (a vector register holds two complex numbers), which needs no transpose; the twiddle
    multiplication can be done in the same pass; then only one exchange before the row FFTs and
    one for the output order remain, two instead of five. If the model of section 2 holds, the
    passes at 2^18 would take about 140 to 420 us in place of 350 to 1,050 us. Not measured; it
    is a change of the algorithm, with a test and a decision entry.
*   FFTW's better scaling is consistent with this (a blocked recursion keeps data in the cache of
    one core for several steps), but that was not examined here.

Limits: one CPU (Zen 2, four L3 slices of three cores), one compiler. The harness runs the
forward transform with `scale_1` and the passes of `part2` and `part3` outside the library's own
parallel region, with the schedule chosen at run time; it times what the library does, but is not
the library. The odd sizes (eight-step) were not analysed. The ownership numbers are for AMD
Zen 2 and say nothing about the Intel notebook (one L3 for all cores) or the 9950X.

Raw results and tools: `docs/benchmark-data/2026-11-24-ryzen3900x-linux/sixstep-analysis/`
(`phases.cpp`, `bw.cpp`, `own.cpp` and `run1` to `run5` for the harness runs; `pin-*` and
`sched-*` for the library runs, with `.load` files for the machine state).

Few-exchanges FFT: prototype (issue #19, R1.6)
------------------------------------------------

The second idea of the analysis above, built as a prototype and measured. **No library change**; the
prototype is `docs/benchmark-data/2026-11-24-ryzen3900x-linux/sixstep-analysis/fewx_prototype.cpp`
(it includes `src/otfft_algo_sixstep.cpp` and uses the library's own row FFT, `OTFFT_FourStep::fwdfft`).
Measured on 2026-11-24 on the Ryzen 9 3900X, threads pinned to cores (`OMP_PROC_BIND=true
OMP_PLACES=cores`), quiet machine.

**The algorithm** (N = n * n, forward, `scale_1`): view x as an n by n matrix, row j1, column j2 (index
n * j1 + j2). Pass A: for strips of 4 adjacent columns (one 64 byte cache line), gather the strip into a
thread-local buffer, do the n-point FFTs down the 4 columns, multiply by the twiddle factor
W_N^(j2 * k1) from a table read in the order it is used, and write the result to the scratch array y as
rows. Pass C: for blocks of 4 rows of y, do the row FFTs in place and write the results transposed into x
as full 64 byte lines (4 rows give 4 complex numbers per line). Two passes over the array, two changes of
owner (column strips to rows, rows to output lines), instead of five passes with three transposes. The
output is in natural order. Both passes use `schedule(static)`.

**Correctness:** the maximum difference to the library's own `fwd0` is 1.6e-11 for N = 2^18 (values up
to 1.2e5) and 9.5e-11 for N = 2^20 (values up to 5.1e5), about 1e-16 relative.

**Speed**, time of one forward transform in us, median of 41 calls after refilling the input (the refill
is not timed); `few` is the prototype, `shipped` the library as it is (guided schedule from 2^18),
`static` the library with the static schedule for every size (a local, uncommitted change); each
algorithm in its own process, three rounds per cell:

| log2 N | Threads | Prototype | Shipped | Static | Prototype vs shipped | Prototype vs static |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1 | 397 | 718 | 683 | 1.81x | 1.72x |
| 16 | 2 | 209 | 366 | 365 | 1.75x | 1.75x |
| 16 | 4 | 203 | 271 | 270 | 1.33x | 1.33x |
| 16 | 6 | 159 | 261 | 215 | 1.64x | 1.35x |
| 16 | 12 | 189 | 235 | 223 | 1.24x | 1.18x |
| 18 | 1 | 1,775 | 2,471 | 2,603 | 1.39x | 1.47x |
| 18 | 2 | 912 | 1,311 | 1,317 | 1.44x | 1.44x |
| 18 | 4 | 719 | 981 | 933 | 1.36x | 1.30x |
| 18 | 6 | 593 | 1,046 | 729 | 1.76x | 1.23x |
| 18 | 12 | 614 | 1,207 | 756 | 1.97x | 1.23x |
| 20 | 1 | 11,463 | 16,636 | 16,807 | 1.45x | 1.47x |
| 20 | 2 | 8,096 | 10,227 | 10,339 | 1.26x | 1.28x |
| 20 | 4 | 6,170 | 6,274 | 5,940 | 1.02x | 0.96x |
| 20 | 6 | 4,291 | 5,766 | 4,317 | 1.34x | 1.01x |
| 20 | 12 | 2,229 | 4,723 | 2,805 | 2.12x | 1.26x |
| 22 | 1 | 57,651 | 67,324 | 67,223 | 1.17x | 1.17x |
| 22 | 2 | 38,945 | 45,292 | 45,628 | 1.16x | 1.17x |
| 22 | 4 | 33,492 | 39,341 | 38,830 | 1.17x | 1.16x |
| 22 | 6 | 25,900 | 37,801 | 37,488 | 1.46x | 1.45x |
| 22 | 12 | 25,224 | 34,454 | 32,874 | 1.37x | 1.30x |

*   **At 12 threads the prototype is 1.2x to 2.1x faster than the shipped code** (2^18 1.97x, 2^20 2.12x,
    2^22 1.37x, 2^16 1.24x) and **1.2x to 1.3x faster than the static six-step** (2^18 1.23x, 2^20 1.26x,
    2^22 1.30x). Most of the 2.0x at 2^18 and 2^20 is the guided schedule (1.4x to 1.8x slower than static
    in the analysis above); the algorithm itself is worth 1.2x to 1.3x at 12 threads.
*   **On one thread** it was 1.4x to 1.5x faster at 2^18 and 2^20 and 1.2x at 2^22, but this was measured
    against the slow variant of the library code; see "Why the one-thread speed ... varies" below: against the
    fast variant the prototype is not faster on one thread. At 4 threads at 2^20 it is not faster
    (1.02x and 0.96x); the rounds agree.
*   **Scaling from one thread** (prototype, 2^18): 1,775 us to 614 us with 12 threads (2.9x); the static
    six-step 2,603 to 756 (3.4x). The prototype is faster at every thread count but does not scale better,
    and the model of the analysis (five passes at 40 to 120 GB/s) predicted more. Pass A takes 234 us and pass
    C 203 us at 12 threads (2^18, back to back calls in one process), 437 us together; the row FFTs of both
    passes would take about 110 us if they scaled perfectly (about half of the library's one-thread time of
    2,600 us, divided by 12). Gather, scatter and the exchange take the rest.
*   **Strip width:** 4 is best (475 us at 2^18); 8 gave 499 us and 16 gave 591 us, so address translation
    (a strip touches 512 pages) is not the limit.
*   Not measured: a version with 2 rows interleaved per FFT, ymm-based gather and scatter, non-temporal
    stores for the output, and other thread counts above 12. The passes still take about 4 times the
    compute-only bound, so tuning of the gather and scatter code is the next candidate.

**Correction to the analysis above (section 1).** The one-thread numbers of the table in section 1 (1,380 us
at 2^18) and the 33 GFLOPS row FFT come from a test program that was compiled faster than the library:
the library's own `fwd0` takes 1,400 us in that program, but about 2,500 us in other programs built from
the same source (one thread, 2^18; `ffttune` gives 5,094 us for a forward plus inverse, so 2,550 us per
transform). So "12 threads are only 1.6x faster than one" is wrong for the library: static six-step
2,603 us to 756 us is 3.4x, the shipped guided one 2,471 to 1,207 us is 2.0x. The 12-thread rows, the
measurements of section 2 (sweeping data of another thread) and the comparison of the schedules in section
4 (in one program) are not affected. A smaller fraction of the 12-thread time is communication than I
wrote: with the library's one-thread time, perfect scaling would be about 215 us for the whole transform at
2^18, against 756 us (static) and 1,207 us (guided) measured.

**A separate finding:** the one-thread speed of the library's six-step code depends on the program it is
compiled into, by up to 1.8x (1,400 to 2,600 us at 2^18) and on inlining parameters by 1.3x
(`run8-compile-context.txt`). The cause was found afterwards (inlining of the kernels; it does not help at
2 or more threads): see the next section.

Limits: forward transform with `scale_1` only (no inverse, no `scale_length`, no unitary scaling); even log2 N
only (the odd sizes would need an n by 2n version); one CPU, one compiler; the prototype keeps its
twiddle table (N entries, 4 MiB at 2^18) in addition to the library's own tables. Comparisons are
within one program for each row; absolute times differ between programs for the reason above.

Raw results and the prototype: `docs/benchmark-data/2026-11-24-ryzen3900x-linux/sixstep-analysis/`
(`fewx_prototype.cpp`, `run6-fewx-same-process.txt`, `run7-fewx-isolated.txt`, `run8-compile-context.txt`).

Why the one-thread speed of the six-step code varies, and why it is not fixed (R1.6, issue #19)
---------------------------------------------------------------------------------------------

Follow-up to the finding of the prototype section above: the library's six-step code takes 1,400 us
or 2,500 us for the same transform (one thread, 2^18) depending on the program it is compiled into.
Measured on 2026-11-24 on the Ryzen 9 3900X, GCC 15.2.0, `-O3`, machine quiet (busiest other process
`gnome-shell` at about 6%). **The library is not changed.** All data and tools are in
`docs/benchmark-data/2026-11-24-ryzen3900x-linux/compile-context/`.

**Cause found.** `transpose_kernel` and `mult_twiddle_factor_kernel` in `src/otfft_sixstepsq.h` are
inlined into the big loops of `part2` and `part3` in some builds and not in others. With the kernels
inlined the transform takes about 2,500 us at 2^18; with `__attribute__((noinline))` on them it takes
about 1,400 us (scratch copy of the source, `off_offset_test.cpp`: 2,440 to 2,488 us against 1,398 to
1,413 us, three alternating runs). What did not matter: the placement of x and y (offsets from 0 to
1 MiB between them, 2,493 to 2,677 us), the tuning flags (`-mtune=znver2`, `haswell`, `skylake`,
`-mno-avx256-split-unaligned-*`, alignment flags: 2,455 to 2,584 us), address space randomisation and
the input data. Instruction counts per function (callgrind, `callgrind-top-*.txt`) differ by 10% at
most between a fast and a slow binary, so the work is the same; the slow variant is slower per
instruction.

**Effect in the library** (`otfft_bench`, forced SixStep for all sizes with a tuning file, complex
FFT, AVX2, three alternating rounds, `noinline-kernels.patch` applied to the six-step and eight-step
kernels against the unchanged source; time of one forward transform plus the benchmark's copy, in us):

| log2 N | 1 thread, now | 1 thread, noinline | Speedup, 1 thread | Speedup, 1 thread, forward plus inverse | Speedup, 12 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 14 | 70.7 | 71.6 | 0.99x | 1.08x | 1.00x |
| 15 | 143.9 | 160.6 | 0.90x | 0.89x | 0.97x |
| 16 | 763.5 | 478.5 | 1.60x | 1.59x | 0.97x |
| 17 | 807.8 | 737.4 | 1.10x | 1.10x | 0.99x |
| 18 | 2,833.1 | 1,620.9 | 1.75x | 1.86x | 0.99x |
| 19 | 8,350.6 | 6,358.9 | 1.31x | 1.48x | 1.01x |
| 20 | 18,814.3 | 16,221.1 | 1.16x | 1.21x | 1.00x |
| 21 | 26,959.5 | 26,796.4 | 1.01x | 1.04x | 1.02x |
| 22 | 75,167.8 | 68,477.2 | 1.10x | 1.02x | 1.04x |
| 23 | 170,104.3 | 172,722.7 | 0.98x | 1.07x | 1.02x |
| 24 | 525,520.5 | 472,014.6 | 1.11x | 1.03x | 1.02x |

*   **At one thread the change is large at some sizes** (2^16 1.60x, 2^18 1.75x, 2^19 1.31x, 2^20
    1.16x; with the inverse 2^18 1.86x) and small or negative at others (2^15 0.90x).
*   **With 2 or more threads it has no effect.** 2 threads: 0.93x to 1.10x; 4 threads: 0.91x to 1.03x; 8
    threads: 0.95x to 1.01x; 12 threads: 0.94x to 1.04x (forward and round trip; all rounds are in the
    data directory; single rounds at 2 and 4 threads show outliers, for example 0.43x at 2^15 and 0.58x at
    2^17 at 2 threads, cause not examined). There the time is spent moving data
    between cores (analysis above), not in the kernels.
*   **The shipped tables never use SixStep with one thread** (DIF4, DIF8 or DIF16 are faster at every
    size; at 2^18 DIF4 takes about 1,100 us against SixStep's 2,600 us, and 1,400 us with the faster
    code). So the speedup does not reach any default code path.

**Decision: not changed** (D24). The gain exists only where SixStep is not used, and it costs about 10%
at 2^15 and 7% at 2 threads for that size. The patch is kept in the data directory.

**Consequences for earlier results:**

*   `ffttune` measures SixStep in its own program (the slow variant): its SixStep times at one thread are
    pessimistic by up to 1.8x. This does not change the tables (the fast variant, 1,400 us, is still
    slower than DIF4, 1,020 us per transform at 2^18).
*   The one-thread numbers of the few-exchanges prototype above (1.2x to 1.7x faster than the library)
    were measured against the slow variant and its own code, which is compiled in the same context. A
    library with the fast kernels takes about 1,400 us at 2^18 against the prototype's 1,775 us. **The
    claim that the prototype is faster on one thread does not hold against the fast variant.** The
    12-thread results (1.2x to 1.3x against the static six-step, up to 2.1x against the shipped code)
    are not affected, since the kernels make no difference there.

Limits: GCC 15.2.0 only (MSVC and Clang not measured; the macro in the patch does nothing on MSVC); one CPU;
the inlining decision itself was not traced to a GCC parameter (more inlining made it slower, 2,447 us).

Raw results, tools and the patch: `docs/benchmark-data/2026-11-24-ryzen3900x-linux/compile-context/`
(`noinline-kernels.patch`, `off_offset_test.cpp`, `callgrind-top-*.txt`, `force-sixstep.txt`,
`build-bench-*`, `build-v1-*` and `build-v2-*` for the benchmark runs with their `.load` files).

Algorithm table change: effect on the Intel notebook
----------------------------------------------------

Roadmap R1.8, decision D14. From the two tuning baselines above, `src/otfft_algo.cpp`
now has two algorithm tables: one for a configured OpenMP thread count of 1
(new, from the data of both machines) and one for more than one thread (the
old table, unchanged). This section measures the change on the Intel notebook
(MSVC, Release), `otfft_bench` of `master` before the change and of the
branch after it, built in the same session and run alternately: complex
transforms, powers of two, `OTFFT` (default algorithm choice), MFLOPS.

| N | 1 thread, before (r1, r2) | 1 thread, after (r1, r2) | Change | 8 threads before | 8 threads after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 22,744 / 26,610 | 27,379 / 24,862 | 1.06x | 22,231 | 24,453 |
| 16,384 | 19,231 / 14,684 | 23,524 / 23,110 | 1.38x | 7,086 | 6,858 |
| 65,536 | 13,092 / 12,234 | 14,541 / 14,697 | 1.15x | 13,286 | 8,786 |
| 262,144 | 10,070 / 9,491 | 11,945 / 13,317 | 1.29x | 18,028 | 18,762 |
| 1,048,576 | 5,511 / 6,576 | 11,593 / 10,964 | 1.87x | 17,661 | 14,829 |
| 4,194,304 | 4,776 / 4,955 | 8,342 / 8,700 | 1.75x | 16,354 | 16,523 |

The change column is the mean of the two "after" runs over the mean of the two
"before" runs.

*   With one thread the new table is faster at every size from 16,384
    (1.15x to 1.87x), in line with the tuning data. At N=4,096 the pick did not
    change (DIT8 in both tables), so the 1.06x there is run noise.
*   With 8 threads the table did not change, so the differences in the last two
    columns (up to 0.66x at N=65,536) are run-to-run noise of one run each: the
    same code runs in both. This is also why the 8-thread table was not
    re-tuned here.
*   One CPU, MSVC, two runs per cell at one thread. On the Ryzen (GCC) the
    tuning data predict gains of 1.5x to 3.3x with one thread above 2^15;
    that run was not repeated with the new library.

Raw results: `docs/benchmark-data/2026-11-24-intel/table-change/`
(`old-*` and `new-*`).

Algorithm table change: effect on the Ryzen 9 9950X
---------------------------------------------------

The same change as above (roadmap R1.8, decision D14), measured on the AMD
Ryzen 9 9950X with GCC. The ffttune data of that machine predicted 1.5x to 3.3x
with one thread from 2^16 and no change with several threads.

Before: `master` at `bbb6c0c` (first parent of the merge of PR #31). After:
`master` at `b548629`. Both were built Release with GCC 15.2.0 in separate
directories, and run alternately (old, new, old, new, ...) as
`otfft_bench --kinds complex --sizes pow2 --min-n 4096 --lib OTFFT`, MFLOPS of
the default `OTFFT` choice. Machine: Linux 7.0.0-44, `amd-pstate-epp` with
governor `powersave` (not changed: `sudo` needs a password), other load a
`uniThreadPool` process (Oxygen) at about 60% of one core and VS Code, load
average about 1.5 to 1.9, threads not pinned. `ctest` on the new build:
`otfft.test` and `ffttune.smoke` passed.

**One thread, three alternating runs (MFLOPS)**

| N | Before r1 / r2 / r3 | Before mean | After r1 / r2 / r3 | After mean | Change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 42,020 / 46,092 / 48,326 | 45,480 | 48,002 / 47,132 / 45,671 | 46,935 | 1.03x |
| 16,384 | 35,963 / 36,651 / 35,887 | 36,167 | 38,727 / 39,453 / 39,734 | 39,305 | 1.09x |
| 65,536 | 11,195 / 11,281 / 11,177 | 11,218 | 33,410 / 33,374 / 33,329 | 33,371 | **2.97x** |
| 262,144 | 12,250 / 12,294 / 11,911 | 12,152 | 35,120 / 35,769 / 35,723 | 35,538 | **2.92x** |
| 1,048,576 | 11,181 / 11,038 / 11,049 | 11,089 | 20,468 / 21,640 / 20,359 | 20,823 | **1.88x** |
| 4,194,304 | 7,870 / 7,872 / 8,060 | 7,934 | 12,592 / 12,743 / 12,933 | 12,756 | **1.61x** |

The change is the mean of the three "after" runs over the mean of the three
"before" runs. Spread between the three runs (highest minus lowest, over the
mean): at most 6% for N >= 16,384, except 14% for "before" at N=4,096.

**12 and 16 threads, three alternating runs each (mean MFLOPS)**

The table for more than one thread did not change, so any difference here is
noise. The first run of each is `old-t12.csv`, `new-t12.csv` (`-t16`); the
other two (`-r2`, `-r3`) were added after the first run showed large
differences.

| N | 12 thr. before | 12 thr. after | Change | Spread before / after | 16 thr. before | 16 thr. after | Change | Spread before / after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 44,974 | 47,231 | 1.05x | 11% / 8% | 46,695 | 47,625 | 1.02x | 10% / 5% |
| 16,384 | 20,418 | 18,276 | 0.90x | 16% / 20% | 16,700 | 17,837 | 1.07x | 8% / 25% |
| 65,536 | 44,150 | 45,325 | 1.03x | 7% / 8% | 40,975 | 42,964 | 1.05x | 4% / 8% |
| 262,144 | 56,363 | 51,237 | 0.91x | 14% / 5% | 56,523 | 55,504 | 0.98x | 5% / 4% |
| 1,048,576 | 55,922 | 54,237 | 0.97x | 6% / 10% | 58,580 | 59,587 | 1.02x | 9% / 22% |
| 4,194,304 | 23,861 | 24,610 | 1.03x | 5% / 4% | 24,705 | 25,311 | 1.02x | 2% / 2% |

**One-thread comparison with FFTW** (one run of the full benchmark with the new
build, `new-fftw-t1.csv`; FFTW 3.3.10 Ubuntu package, `FFTW_MEASURE`; MFLOPS)

| N | OTFFT after | FFTW | OTFFT vs FFTW | Before the change (earlier section) |
| ---: | ---: | ---: | ---: | ---: |
| 65,536 | 33,745 | 37,324 | 0.90x | 0.29x |
| 262,144 | 35,239 | 34,505 | 1.02x | 0.33x |
| 1,048,576 | 21,509 | 17,756 | 1.21x | 0.61x |
| 4,194,304 | 12,986 | 15,049 | 0.86x | 0.54x |

"Before" is the OTFFT over FFTW ratio of the Ryzen benchmark of the tuning
section above (a different run on the same machine).

What this shows:

*   **The predicted gain appeared.** With one thread the new table is 2.97x
    (N=65,536), 2.92x (262,144), 1.88x (1,048,576) and 1.61x (4,194,304)
    faster. The ffttune data predicted 3.1x at 2^16, 3.3x at 2^18, 2.0x at 2^20
    and 1.6x at 2^22, so all four agree within 12%. The three runs agree
    within 6%. At N=16,384 the gain is 1.09x (predicted 1.2x for the old DIT8
    pick); at N=4,096 the pick did not change and the 1.03x is noise (the
    "before" runs alone differ by 14%). No one-thread size got slower.
*   **Multi-thread results are mostly unchanged, with two means at the edge
    of the noise.** Most changes are within 0.97x to 1.07x. At 12 threads the
    means are 0.90x at N=16,384 and 0.91x at N=262,144. The run-to-run spread
    of one cell is 14% to 20% in those cells, so three runs do not separate
    this from noise, but we cannot exclude a small real loss either. The
    table for threads is the same code path, so no cause is known. At
    16 threads no cell is below 0.98x. Spreads in the threaded runs are
    larger than at one thread (up to 25%); the odd N=16,384 and
    N=1,048,576 cells ("after", 16 threads) each have one run far from the other
    two.
*   **Where the new table is still behind FFTW** (one thread): 1.11x at
    N=65,536 and 1.16x at N=4,194,304 (single run each; at 4,096 and 16,384
    FFTW leads by 1.06x and 1.11x). OTFFT is level or ahead at 262,144 and
    1,048,576. This closes most of the gap of 1.6x to 3.4x found before, but
    not all of it. With several threads FFTW was far ahead before (1.2x to 3.7x at
    N=16,384 to 4,194,304 in the 12-thread table of the tuning section above) and this change did not touch that;
    the threaded FFTW numbers were not repeated here.
*   **Limits.** One CPU, GCC 15.2.0, `powersave` governor, other load
    present, threads not pinned. Three runs per one-thread cell, three per
    threaded cell. The FFTW comparison is one run, and its OTFFT numbers differ by
    up to 10% from the means above (51,514 against 46,935 at N=4,096), which
    is the size of the noise at the small N. `--sizes pow2` covers every
    second power of two only (2^12, 2^14, ...), so 2^15, 2^17 and the odd
    exponents above were not measured with the library.

Raw results: `docs/benchmark-data/2026-11-24-ryzen-linux/table-change/`
(`old-*` and `new-*` CSV and log files, `new-fftw-t1.*`).

Radix-7 butterfly: effect on the Intel notebook
-----------------------------------------------

Roadmap R1.5 (first part), issue #18, decision D15. The mixed radix code had
butterflies for the factors 2, 3, 4, 5 and 8 only; a factor 7 went through the
generic O(k^2) loop. It now has a radix-7 butterfly (forward, inverse, and the
OpenMP versions) that uses the symmetry of the 7th roots of unity: 18
multiplications by a real constant instead of 36 complex multiplications.

Same-session comparison on the Intel notebook above (MSVC, Release, one
thread): `otfft_bench` of `master` before the change and of the branch after
it, built the same way and run alternately (two runs each); complex transforms,
MFLOPS.

| N | Factors | Before (r1, r2) | After (r1, r2) | Change | PocketFFT |
| ---: | --- | ---: | ---: | ---: | ---: |
| 480 | 2^5 3 5 | 17,181 / 16,915 | 18,450 / 18,255 | 1.08x | 6,325 |
| 1,000 | 2^3 5^3 | 13,874 / 13,941 | 13,074 / 13,222 | 0.95x | 6,073 |
| 3,000 | 2^3 3 5^3 | 13,197 / 12,730 | 12,030 / 12,646 | 0.95x | 5,519 |
| **10,080** | 2^5 3^2 5 **7** | 7,205 / 7,600 | **14,529 / 14,684** | **1.97x** | 8,330 |
| 100,000 | 2^5 5^5 | 9,611 / 10,168 | 9,624 / 9,771 | 0.98x | 5,177 |
| 1,000,000 | 2^6 5^6 | 8,467 / 9,498 | 8,733 / 9,152 | 1.00x | 5,684 |

Lengths without a factor 7 do not use the new code; their changes (0.95x to
1.08x) are run-to-run noise. The benchmark has only one length with a 7, so a
second, small timing program (`lens.cpp`, kept with the data) times
`createComplexFFT` for more lengths, before and after, one run each:

| N | Factors | Before | After | Change |
| ---: | --- | ---: | ---: | ---: |
| 7 | 7 | 2,852 | 11,874 | 4.2x |
| 49 | 7^2 | 2,779 | 15,375 | 5.5x |
| 2,401 | 7^4 | 3,137 | 15,911 | 5.1x |
| 117,649 | 7^6 (OpenMP) | 7,350 | 36,509 | 5.0x |
| 112 | 2^4 7 | 6,017 | 19,711 | 3.3x |
| 245 | 5 7^2 | 3,753 | 14,518 | 3.9x |
| 3,500 | 2^2 5^3 7 | 7,405 | 14,166 | 1.9x |
| 5,600 | 2^5 5^2 7 | 8,109 | 16,896 | 2.1x |
| 10,080 | 2^5 3^2 5 7 | 8,789 | 17,311 | 2.0x |
| 6,720 | 2^6 3 5 7 | 8,473 | 18,962 | 2.2x |

*   A factor 7 is now 1.9x to 5.5x faster. OTFFT is 1.75x faster than
    PocketFFT at N=10,080 (it was 0.9x).
*   Lengths with a 7 are now as fast per point as lengths with only 3 and 5
    (14,000 to 19,000 MFLOPS, powers of 7 up to 16,000). The remaining gap to
    FFTW (on the Ryzen, 2.8x to 3.5x for N = 480, 1,000, 3,000) comes from the
    radix 3 and 5 butterflies, which are still the plain form with complex
    multiplications; that is the next step of R1.5. FFTW is not available on
    this machine, so no FFTW numbers were measured here.
*   One CPU, one compiler, one thread; the second table is single runs.

Raw results: `docs/benchmark-data/2026-11-24-intel/radix7/`.

Radix-3 and radix-5 butterflies in the symmetric form: effect on the Intel notebook
--------------------------------------------------------------------------------

Roadmap R1.5 (second part), issue #18, decision D16. After the radix-7
butterfly (previous section), the radix-3 and radix-5 butterflies were the
remaining plain ones (4 and 16 complex multiplications per butterfly). They use
the symmetric form with real constants now (2 and 8 multiplications by a real
number), forward and inverse, with and without OpenMP.

Method: a small timing program (`lens.cpp`, kept with the data) times
`createComplexFFT` `fwd0` for each length (best of 7 timed loops of about 30 ms),
of the library before and after the change, one thread, MSVC Release, Intel
notebook as above. The two libraries were run alternately, three times each;
the table shows the median of the three, MFLOPS (5 N log2 N / time).

| N | Factors | Before | After | Change |
| ---: | --- | ---: | ---: | ---: |
| 3 | 3 | 4,716 | 4,294 | 0.91x |
| 27 | 3^3 | 11,299 | 12,105 | 1.07x |
| 2,187 | 3^7 | 14,622 | 15,768 | 1.08x |
| 59,049 | 3^10 (OpenMP) | 16,909 | 15,214 | 0.90x |
| 5 | 5 | 6,530 | 8,715 | 1.33x |
| 25 | 5^2 | 9,999 | 14,168 | 1.42x |
| 125 | 5^3 | 11,546 | 15,676 | 1.36x |
| 15,625 | 5^6 | 12,063 | 15,175 | 1.26x |
| 78,125 | 5^7 (OpenMP) | 19,665 | 24,715 | 1.26x |
| 15 | 3 5 | 9,020 | 10,090 | 1.12x |
| 75 | 3 5^2 | 11,122 | 14,703 | 1.32x |
| 375 | 3 5^3 | 11,803 | 15,466 | 1.31x |
| 3,375 | 3^3 5^3 | 12,415 | 14,539 | 1.17x |
| 480 | 2^5 3 5 | 18,729 | 20,775 | 1.11x |
| 1,000 | 2^3 5^3 | 14,709 | 17,940 | 1.22x |
| 3,000 | 2^3 3 5^3 | 14,391 | 17,311 | 1.20x |
| 12,000 | 2^5 3 5^3 | 14,488 | 16,437 | 1.13x |
| 100,000 | 2^5 5^5 | 22,816 | 28,324 | 1.24x |
| 10,080 | 2^5 3^2 5 7 | 16,286 | 17,879 | 1.10x |
| 1,024 | 2^10 | 47,039 | 48,495 | 1.03x |
| 4,096 | 2^12 | 27,367 | 26,446 | 0.97x |
| 65,536 | 2^16 | 21,921 | 20,559 | 0.94x |

*   Lengths with a factor 5 are 1.1x to 1.4x faster: 5^k alone 1.25x to
    1.42x, mixed lengths such as 75, 375 and 1,000 1.2x to 1.3x, N=100,000
    1.24x. Between the three runs the results of most lengths vary by 10% or less
    (27% for the old library at N=78,125 and 23% at N=100,000).
*   Powers of 3 alone show no measurable change (0.90x to 1.12x, up to 12%
    spread between runs). A likely reason is that the radix-3 pass was already
    cheap per point and the transform is limited by memory access, not by the
    multiplications; this was not investigated.
*   Lengths made of 2 only (the last three rows) do not use the new code; their
    changes (0.94x to 1.03x) show the size of the noise.
*   With the radix-7 change, N=10,080 is now at about 18,000 MFLOPS (it was 8,800
    two steps ago).
*   `otfft_bench` of the same two builds (complex, smooth and power-of-two
    lengths, one thread, three runs each) showed the same direction for lengths with
    a factor 5 (median gains of 1.2x to 1.4x for N = 480, 1,000, 100,000 and
    1,000,000), but its run-to-run spread was up to 2x to 3x on this machine
    (probably the hybrid CPU moving the thread between core types) and pure
    powers of 2, which do not use the changed code, came out between 0.84x and
    1.69x. So none of its numbers are quoted; the files are kept
    in `docs/benchmark-data/2026-11-24-intel/radix35/bench-noisy/`.
*   FFTW is not available for MSVC on this machine; the GCC part below has the
    FFTW numbers.

**GCC, with FFTW (WSL2).** The same two builds (old = `master` with the radix-7
butterfly, new = with the radix 3 and 5 butterflies) were also built with
GCC 15.2.0 in WSL2 (Ubuntu 26.04) on the same Intel notebook, against FFTW 3.3.10
(Ubuntu package, SSE2/AVX) and PocketFFT. `otfft_bench`, complex transforms,
one thread, pinned to one logical CPU with `taskset -c 2` (which core type that
is was not checked), `--lib OTFFT`: old and new alternately three times
(medians below; the three runs differ by at most 1.05x for nearly all lengths,
1.20x at the worst); FFTW and PocketFFT from one separate run of the new build.
MFLOPS; "new / FFTW" is the new OTFFT divided by FFTW-measure (below 1 means
FFTW is faster). `ctest` passes with this build, and it has no compiler warnings from the OTFFT sources.

| N | Factors | Before | After | Change | FFTW-measure | New / FFTW | PocketFFT |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 480 | 2^5 3 5 | 14,906 | 18,693 | 1.25x | 41,163 | 0.45 | 6,651 |
| 1,000 | 2^3 5^3 | 11,217 | 16,251 | 1.45x | 35,524 | 0.46 | 8,537 |
| 3,000 | 2^3 3 5^3 | 10,797 | 15,314 | 1.42x | 30,495 | 0.50 | 7,419 |
| 10,080 | 2^5 3^2 5 7 | 13,585 | 15,549 | 1.14x | 28,658 | 0.54 | 10,468 |
| 100,000 | 2^5 5^5 | 8,787 | 12,951 | 1.47x | 26,608 | 0.49 | 8,384 |
| 1,000,000 | 2^6 5^6 | 8,051 | 10,691 | 1.33x | 11,669 | 0.92 | 6,694 |
| 16 | 2^4 | 33,589 | 32,768 | 0.98x | 30,752 | 1.07 | 1,694 |
| 256 | 2^8 | 37,611 | 38,457 | 1.02x | 45,756 | 0.84 | 7,488 |
| 1,024 | 2^10 | 37,106 | 37,328 | 1.01x | 46,483 | 0.80 | 8,980 |
| 4,096 | 2^12 | 23,915 | 25,034 | 1.05x | 36,245 | 0.69 | 9,274 |
| 65,536 | 2^16 | 17,018 | 17,197 | 1.01x | 26,400 | 0.65 | 6,798 |
| 262,144 | 2^18 | 13,872 | 15,030 | 1.08x | 20,712 | 0.73 | 6,276 |
| 1,048,576 | 2^20 | 10,252 | 10,361 | 1.01x | 16,070 | 0.64 | 5,426 |
| 4,194,304 | 2^22 | 7,885 | 7,870 | 1.00x | 4,008 | 1.96 | 4,745 |

*   Under GCC the lengths with a factor 5 are 1.25x to 1.47x faster
    (N = 1,000: 1.45x, N = 3,000: 1.42x, N = 100,000: 1.47x, N = 10,080 with the 7:
    1.14x); powers of 2, which use none of the changed code, differ by 0.98x to
    1.08x. The Windows/MSVC timing program above gave 1.1x to 1.4x.
*   FFTW is still faster: OTFFT reaches 0.45 to 0.54 of FFTW's speed for N = 480,
    1,000, 3,000, 10,080 and 100,000 (FFTW is 1.9x to 2.2x faster), and 0.92 at
    N=1,000,000. Before this change the same lengths were 0.32 to 0.36 (2.8x
    to 3.2x slower) for N = 480, 1,000 and 3,000. N=10,080 was about 11x behind on
    the Ryzen before the radix-7 change; this machine was not measured against
    FFTW before it. Powers of 2: 0.80 to 0.86 of FFTW for N = 64 to 1,024
    (OTFFT is ahead at N=16), 0.65 to 0.73 for N = 4,096 to 262,144, 0.64 at
    1,048,576, and OTFFT is ahead at N=4,194,304 (1.96x; FFTW measured slower
    than OTFFT there, and sizes that large vary by up to 30% between runs).
*   Limits: WSL2 on a hybrid CPU, one logical CPU, one run of FFTW and
    PocketFFT; the machine had a load average of about 2.6 when the runs
    started (builds just before) and was otherwise idle. The numbers are
    not comparable with the Ryzen tables.

Raw results: `docs/benchmark-data/2026-11-24-intel/radix35/` (MSVC timing
program, `bench-noisy/`) and `docs/benchmark-data/2026-11-24-intel/radix35-wsl-gcc/`
(GCC and FFTW in WSL2, with `machine.txt`).

Thread break-even and the OpenMP thresholds
-------------------------------------------

Roadmap R1.6 (first part), issue #19, decision D17. The question: from which
length does a transform run faster with several threads than with one? Each
AVX algorithm class decides this with its own constant `OMP_THRESHOLD` (below
it: one thread). The constants were 2^11 (DIF8, DIT16), 2^12 (DIF16), 2^13 (DIF4,
DIT4, DIT8) and 2^14 (SixStep); they came from upstream and were never measured
for this fork.

Method: `ffttune --backend avx2 --threads T` times every algorithm for each
length with T threads; dividing by the time with one thread gives the ratio
below (below 1 = threads help). Two data sets: the AMD Ryzen 9 9950X (native
Linux, GCC 15.2, 12 threads, one run; 1-thread times are the mean of three runs,
`docs/benchmark-data/2026-11-24-ryzen-linux/tune/`) and the Intel Core Ultra 7
268V (WSL2, GCC 15.2, 2, 4 and 8 threads, two runs each,
`docs/benchmark-data/2026-11-24-intel/threads/`).

**Ratio time(12 threads) / time(1 thread), Ryzen 9950X, AVX2**

| log2 N | DIF4 | DIT4 | DIF8 | DIT8 | DIF16 | DIT16 | SixStep |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 1.02 | 1.01 | 3.16 | 1.05 | 1.02 | 2.44 | 1.01 |
| 12 | 0.99 | 1.00 | 2.09 | 0.99 | 1.27 | 1.00 | 1.00 |
| 13 | 2.22 | 2.10 | 1.76 | 1.58 | 1.15 | 1.04 | 1.20 |
| 14 | 2.17 | 1.83 | 1.58 | 1.31 | 0.97 | 0.86 | 0.49 |
| 15 | 2.12 | 1.48 | 1.12 | 1.10 | 0.77 | 0.72 | 0.76 |
| 16 | 1.40 | 1.37 | 1.00 | 0.97 | 0.41 | 0.46 | 0.17 |
| 17 | 1.64 | 0.99 | 0.96 | 0.91 | 0.50 | 0.47 | 0.35 |
| 18 | 0.96 | 0.84 | 0.89 | 0.89 | 0.57 | 0.56 | 0.14 |
| 19 | 1.82 | 1.33 | 1.08 | 0.91 | 0.57 | 0.53 | 1.09 |
| 20 | 0.70 | 0.64 | 0.64 | 0.61 | 0.37 | 0.36 | 0.11 |
| 21 | 0.58 | 0.54 | 0.43 | 0.38 | 0.44 | 0.43 | 0.93 |
| 22 | 0.70 | 0.68 | 0.64 | 0.61 | 0.64 | 0.63 | 0.26 |
| old threshold | 2^13 | 2^13 | 2^11 | 2^13 | 2^12 | 2^11 | 2^14 |
| **new threshold** | **2^18** | **2^16** | **2^16** | **2^16** | **2^15** | **2^14** | **2^14** |

*   Threading starts far too early for DIF4, DIT4, DIF8 and DIT8: they are 1.1x
    to 3.2x slower with 12 threads up to 2^17 and only clearly faster from 2^18 to
    2^20. DIF16 and DIT16 break even at 2^15 and 2^14. SixStep scales from 2^14
    (but see the odd powers of 2 below).
*   On the Intel notebook with 2 threads the break-even sizes are lower (about
    2^14 for DIF4, DIT4, DIF16, 2^13 for DIT16, 2^15 for DIF8 and DIT8); with
    4 and 8 threads they are between 2^12 and 2^16 where the run was not
    disturbed (see "Limits").

**Best threaded time / best serial time (any algorithm), per length**

This is what a user gets: with threads, is the transform faster than with one
thread at all? (below 1 = yes)

| log2 N | Intel, 2 threads | 4 threads | 8 threads | Ryzen, 12 threads |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 0.90 | 0.77 | 0.93 | 1.00 |
| 13 | 1.01 | 0.72 | 2.06 | 1.48 |
| 14 | 0.92 | 0.72 | 0.74 | 1.21 |
| 15 | 0.75 | 0.59 | 0.62 | 0.95 |
| 16 | 0.65 | 0.37 | 0.40 | 0.51 |
| 17 | 0.62 | 0.45 | 0.43 | 0.75 |
| 18 | 0.53 | 0.30 | 0.37 | 0.46 |
| 19 | 0.49 | 0.29 | 0.42 | 0.81 |

On the Ryzen the best threaded transform is slower than the best serial one at
2^13 (1.48x) and 2^14 (1.21x) and breaks even at 2^15 (0.95x); on the Intel
notebook threads help from about 2^14.

**The change** (`src/otfft_algo.cpp` and the six `src/otfft_avx*.h`):

*   `OMP_THRESHOLD` per class: DIF4 2^13 to 2^18, DIT4 2^13 to 2^16, DIF8 2^11 to
    2^16, DIT8 2^13 to 2^16, DIF16 2^12 to 2^15, DIT16 2^11 to 2^14; SixStep stays
    at 2^14. The radix-4 and radix-8 classes break even at 2^18 to 2^20 on the
    Ryzen but at 2^14 to 2^16 on the Intel notebook; 2^16 is a compromise
    (removes the slowdowns of 1.5x to 3.2x below it, keeps most of the Intel gain,
    leaves 1.0x to 1.4x losses at 2^16 to 2^17 on the Ryzen).
*   With more than one thread the threaded table of D14 is used only from 2^15
    (`THREADED_MIN_LOG`); below it the serial table, and the classes of it do not
    use threads there.

**Effect on the Intel notebook (WSL2, GCC 15.2)**, `otfft_bench` of `master` and
of the branch, alternately, three runs each, medians, MFLOPS, complex
transforms; old / new:

| N | 2 threads | 4 threads | 8 threads |
| ---: | ---: | ---: | ---: |
| 1,024 | 36,180 / 34,481 | 35,850 / 37,145 | 37,149 / 35,302 |
| 4,096 | 22,734 / 24,308 | 23,170 / 25,035 | 22,895 / 24,145 |
| 16,384 | 20,456 / 28,155 | 149 / 26,822 | 72 / 25,699 |
| 65,536 | 16,288 / 16,407 | 28,784 / 26,718 | 18,066 / 315 |
| 262,144 | 16,441 / 15,073 | 29,396 / 29,701 | 20,049 / 20,429 |
| 1,048,576 | 13,289 / 12,981 | 25,809 / 25,518 | 6,183 / 6,190 |
| 4,194,304 | 9,838 / 10,359 | 19,228 / 19,073 | 19,884 / 18,474 |

*   N=16,384 is the case of the issue. With 4 and 8 threads the old code
    collapsed there (149 and 73 MFLOPS, one run of the old code even gave 52 or 76
    at 8 threads) while the new code gives 25,000 to 27,000, as with one thread;
    with 2 threads it is 1.38x faster. The old code behaved erratically there
    (a run at 8 threads gave 18,000 and the next 76).
*   N = 1,024, 4,096 and 262,144 to 4,194,304 are unchanged within the noise
    (0.92x to 1.08x).
*   N=65,536 with 8 threads is erratic in the unchanged code: with
    `OMP_WAIT_POLICY=active` the clean `master` build gave 852, 18,016 and 17,325
    MFLOPS in three runs, and the old and the new build both alternate between
    a few hundred and about 17,000. The plan chooses SixStep there in all
    builds, so the median of three runs in the table (316 for the new build, 18,066
    for the old) shows this erratic effect, not the thresholds (details in
    `docs/benchmark-data/2026-11-24-intel/threads/NOTES.txt`).

**Limits**

*   Not run on the Ryzen with the changed library: the thresholds for DIF4,
    DIT4, DIF8, DIT8 are a compromise between the two machines, based on
    one 12-thread run (with odd results at 2^19, 2^21 and 2^23, see below).
*   On this Intel notebook in WSL2, runs with 4 or 8 threads at small lengths
    were slow by factors of 40 to 2,800 and often erratic (a call takes
    milliseconds); on native Linux (Ryzen) the same cases cost 1.0x to 3.2x. This
    looks like the wake-up latency of the OpenMP threads in the VM and the
    hybrid CPU, so those numbers are not used for the thresholds, only to
    show that the old thresholds make it worse. The first length where a class
    threads can still show it after the change (for example DIT16 at 2^14).
*   Not done: scaling above the break-even (R1.6 asks for better than 1.8x at
    4M points), the thresholds of the eight-step (2^13 and 2^19) and of the mixed
    radix, real FFT, DCT and Bluestein code, and the choice of the algorithm for
    threads. SixStep does not scale for odd powers of 2 from 2^19 (ratio 0.93 to
    1.09 at 2^19, 2^21, 2^23 on the Ryzen), where the eight-step path is used;
    that is part of the threaded table retune of R1.8.
*   One CPU with 2 to 8 threads and one 12-thread run on another: the
    break-even depends on the thread count and the CPU (cross-CCD cost on the
    Ryzen). A run-time calibration would be the general solution.

Exp kernels (R1.9): effect on the Intel notebook
------------------------------------------------

Roadmap R1.9, decision D19. From N = 2^18 the classes DIF8, DIT8, DIF16 and DIT16 use
the "exp" kernels ported from upstream 11.6e (`src/otfft_avx{dif,dit}{8,16}exp.h`):
they compute the twiddle factors in registers and read no weight table. Below 2^18
nothing changed (the same code runs), so the sizes 2^15 to 2^17 in the tables show the
noise of the measurement. `init_Wq` and `init_Wr`, named in the roadmap item, are not
used anywhere in upstream 11.6e (only defined in `otfft_misc.h`), so they were not ported.

Method: `ffttune --backend avx2 --threads 1 --min-log 15 --max-log 22`, one library built
from `master` before the change and one with the exp kernels, run alternately, three runs
each, median of the three. The cells are the time of the old build divided by the time of
the new build for the same class (above 1: the new build is faster). Intel Core Ultra 7
268V, MSVC on Windows 11 and GCC 15.2 in WSL2 (`taskset -c 2`, one core). Raw logs in
`docs/benchmark-data/2026-11-24-intel/exp/`.

**Per class, 1 thread, old time / new time**

| log2 N | DIF8 MSVC | DIF8 GCC | DIT8 MSVC | DIT8 GCC | DIF16 MSVC | DIF16 GCC | DIT16 MSVC | DIT16 GCC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 1.10 | 0.90 | 1.27 | 0.81 | 0.87 | 1.05 | 1.26 | 1.05 |
| 19 | 1.11 | 0.88 | 0.99 | 0.91 | 0.75 | 1.35 | 1.20 | 1.17 |
| 20 | 1.06 | 0.95 | 1.05 | 0.96 | 0.81 | 1.28 | 1.08 | 1.15 |
| 21 | 1.13 | 0.92 | 1.17 | 0.96 | 1.01 | 1.35 | 1.28 | 1.21 |
| 22 | 1.09 | 0.92 | 1.10 | 0.95 | 0.94 | 1.33 | 1.16 | 1.18 |
| noise (2^15 to 2^17, same code) | 0.94 to 1.05 | 0.79 to 1.10 | 0.96 to 0.97 | 0.97 to 1.12 | 0.93 to 0.99 | 0.98 to 1.20 | 0.92 to 1.04 | 0.95 to 1.02 |

**Best class per length (the one `ffttune` would pick), 1 thread**

| log2 N | MSVC old best | MSVC new best | MSVC ratio | GCC old best | GCC new best | GCC ratio |
| ---: | --- | --- | ---: | --- | --- | ---: |
| 18 | DIF8 | DIF8 | 1.10 | DIT8 | DIT16 | 0.93 |
| 19 | DIF16 | DIF8 | 1.01 | DIT8 | DIT16 | 1.03 |
| 20 | DIF8 | DIF8 | 1.06 | DIT8 | DIT16 | 1.03 |
| 21 | DIF8 | DIF8 | 1.13 | DIF8 | DIT8 | 0.93 |
| 22 | DIF8 | DIF8 | 1.09 | DIT8 | DIT16 | 1.08 |

With 8 threads (MSVC, `ffttune --threads 8`) the best class is 1.36x faster at 2^18, 1.09x
at 2^19, 1.02x at 2^20, 0.99x at 2^21 and 0.97x at 2^22.

What this shows:

*   The exp kernels are correct (`otfft_exp_test`, all backends, all six functions) and
    **do not change the speed of the best class by more than the noise** on this CPU:
    0.93 to 1.13 with one thread, depending on the compiler.
*   The effect depends on the class and on the compiler. DIT16 is faster on both
    compilers (1.05 to 1.28). DIF16 is faster with GCC (1.05 to 1.35) and slower with MSVC
    at 2^18 to 2^20 (0.75 to 0.87). DIF8 and DIT8 are faster with MSVC (up to 1.27) and a
    little slower with GCC (0.81 to 0.96).
*   The large gain that upstream's table showed for N = 2^16 to 2^20 (+28% to +94%, see
    `docs/upstream-comparison.md`) came from the algorithm table (R1.8), not from the exp
    kernels. The upstream table picks DIF16 for most lengths above 2^15; with the exp kernels that choice is
    where GCC gains most here.

Limits:

*   One CPU. The target of the item is the Ryzen (GCC), where the fork is 1.6x to 3x behind
    FFTW at large N; it was not run there. A prompt for that run is in the pull request.
*   The algorithm table was **not** changed. Under GCC the table (DIF8 for 2^18 to 2^21,
    tuned with the old kernels) now picks a class that is 5% to 12% slower than DIF16 or
    DIT16 at 2^19 to 2^22; the table has to be tuned again for the new kernels (R1.8) on
    more than one machine and compiler. At 2^15 to 2^17 the noise reached 0.79 to 1.20, so
    differences below about 20% in single cells are not reliable.
*   Three runs per cell, no end-to-end measurement through `createComplexFFT` with the
    library table and no run with the real FFT, DCT or Bluestein code that use these classes.
*   The exp kernels start an OpenMP parallel region on every call, also with one thread.
    The cost of that was not separated from the effect of the kernels.

OpenMP structure of the eight-step and six-step code (R1.10): effect on the Intel notebook
------------------------------------------------------------------------------------------

Roadmap R1.10, issue #19, decision D20. The power-of-two class SixStep runs the square
six-step code for even log2 N and the eight-step code for odd log2 N. Three changes from
upstream 11.6e: (1) the eight-step code from N = 2^19 runs in **one** `omp parallel` region;
(2) the six-step square code has a static schedule from 2^14 and a guided schedule above a
second threshold; (3) the eight-step code uses `omp sections` for its eight sub-transforms
below 2^19.

**The bug behind (1).** From 2^19 the fork called the six-step `part2` eight times *outside*
any parallel region. `part2` consists of orphaned `omp for` loops, which run on one thread
when no region is open, so most of the eight-step transform ran serially while the other
threads waited. That is the "SixStep does not scale at odd powers of 2 from 2^19" seen on the
Ryzen (ratio 0.93 to 1.09 with 12 threads at 2^19, 2^21, 2^23). Upstream wraps the whole
step in one region.

Method: `ffttune --backend avx2 --threads T` (T = 4 and 8) and `otfft_bench --kinds
complex,real,dct --sizes pow2 --min-n 65536 --lib OTFFT --threads 8`, a library built from
`master` before the change against the changed one, alternately, 3 runs each, medians; MSVC,
native Windows (Core Ultra 7 268V, 8 cores). Raw data in
`docs/benchmark-data/2026-11-24-intel/omp/`.

**SixStep class, odd log2 N (eight-step code), time old / time new**

| log2 N | 4 threads | 8 threads |
| ---: | ---: | ---: |
| 19 | 9,331 us -> 4,112 us (2.27x) | 9,401 -> 6,294 (1.49x) |
| 21 | 41,013 -> 16,733 (2.45x) | 40,433 -> 21,664 (1.87x) |
| 23 | 237,009 -> 151,628 (1.56x) | 256,416 -> 126,689 (2.02x) |

The run-to-run ranges do not overlap (2^21 with 4 threads: 39,983 to 43,328 old, 16,652 to
18,771 new). Below 2^19 (2^14 to 2^17, sections instead of an `omp for` over the eight
blocks) nothing measurable changed (0.86x to 1.42x with wide ranges; 0.98x in the repeat).

**SixStep class, even log2 N (six-step code, guided schedule from 2^18)**

| log2 N | 4 threads | 8 threads |
| ---: | ---: | ---: |
| 18 | 0.84x, 0.96x | 1.27x, 1.11x |
| 20 | 0.91x | 1.13x |
| 22 | 1.14x | 1.44x |

(Two numbers: the first full run and the repeat after the threshold change below.) With 4
threads the guided schedule is neutral to slightly slower at 2^18 to 2^20, with 8 threads
faster; upstream's own threshold is 2^16, where the guided schedule was **0.70x (8 threads)
and 0.81x (4 threads) of the static speed**, so the threshold is 2^17 here, which means
"from 2^18" (the square code exists for even log2 N only). After that change SixStep at 2^16
is 0.98x (8 threads) and 1.10x (4 threads) of the old speed, the same code as before.

**Through the library (`otfft_bench`, 8 threads, MFLOPS, final build against `master`)**

| N | complex | real | DCT |
| ---: | ---: | ---: | ---: |
| 65,536 | 1.14x | 1.01x | 1.01x |
| 262,144 | 0.98x | 0.90x | 1.10x |
| 1,048,576 | 1.09x | 1.19x | 1.38x |
| 4,194,304 | 1.19x | 1.82x | 1.58x |

65,536 is the median of 15 alternating pairs; the other rows are 3 runs, with ranges up to
1.4x at 262,144 (real: 13,877 to 19,156 MFLOPS old, 12,439 to 18,470 new; 2.9x in the
first round), so 0.90x to 1.10x there is noise. The threaded table of D14 uses SixStep from 2^19 up, which is where the gains
are; at N = 4,194,304 the real FFT goes from 8,397 to 15,253 MFLOPS.

What this shows:

*   The eight-step code now scales: 1.5x to 2.5x faster SixStep from 2^19 with 4 and 8 threads.
    That is the item "scale better above the break-even" of R1.6 and issue #19 for the lengths
    where the library uses SixStep. Complex N = 4,194,304 on 8 threads: 1.19x, real 1.82x,
    DCT 1.58x.
*   The best class per length mostly did not change (DIF8 wins most large lengths on this CPU
    with 4 and 8 threads, before and after), so the library gain depends on the table: SixStep
    is still **not** the fastest class at 2^19 to 2^23 with 4 or 8 threads here (DIF8 or DIF16
    are, by 1.1x to 2.1x). The threaded table (the upstream table) is therefore still wrong for
    this CPU above 2^19 (R1.8); the gain above is the gain for a table that picks SixStep.

Limits:

*   One CPU with 4 and 8 threads, MSVC. Not run on the Ryzen with 12 or 16 threads, where the
    problem was seen, and not with GCC (the build passes with GCC 15.2, see the pull request).
*   The target in the roadmap item (real and DCT with 12 threads from N = 262,144 at 0.5 to 0.8
    of upstream) was not compared with upstream again; at 262,144 the library did not change
    measurably.
*   The thresholds 2^14 (static) and 2^17 (guided) are from this CPU. The guided threshold is
    a deviation from upstream (2^16).
*   `firstprivate` clauses on the parallel regions (fork specific, not in upstream) are kept.

AVX2 backend: FMA with GCC and Clang (R1.7)
-------------------------------------------

Roadmap R1.7, decision D21. The question: is the AVX2 backend worth keeping, since the first
benchmarks (R1.1) showed no gain over AVX?

**Why there was no gain.** The AVX and AVX2 backends share all of their code
(`src/otfft_avx.h` and `src/otfft_avx2.h` differ only in the namespace name); they differ in the
compiler flags. The only code that depends on the instruction set is the complex multiplication,
which uses a fused multiply-add where `__FMA__` is defined (`src/otfft_misc.h`). MSVC defines
`__FMA__` for `/arch:AVX2` (through `inc/otfft_complex.h`). GCC and Clang do **not** enable FMA with
`-mavx2`, and the flags had no `-mfma`, so with them the AVX2 backend was the AVX backend with
different code generation.

**Existing data** (`docs/benchmark-data/*`, OTFFT-avx against OTFFT-avx2 in the same run, geometric
mean of the MFLOPS ratio over sizes):

| Machine, compiler | complex | real | DCT |
| --- | ---: | ---: | ---: |
| Ryzen 9 3900X, GCC, 1 thread / 12 threads | 1.00 / 0.98 | 1.00 / 1.00 | 1.00 / 1.01 |
| Ryzen 9 3900X, Clang, 1 thread / 12 threads | 1.03 / 1.02 | 1.02 / 1.01 | 1.01 / 1.00 |
| Ryzen 9 9950X, GCC, 1 thread / 12 threads | 1.00 / 1.01 | | |
| Core Ultra 7 268V, MSVC, 1 thread / 8 threads | 1.06 / 1.10 | | |

On MSVC (FMA) 10 of 18 sizes are more than 5% faster (up to 1.25x with one thread and 1.61x with 8);
on GCC and Clang the ratio is 1.00 within the noise.

**Experiment.** GCC 15.2 in WSL2 on the Core Ultra 7 268V, one thread pinned (`taskset -c 2`),
`otfft_bench --kinds complex,real,dct --sizes pow2`, two builds alternating, 5 runs, medians: A =
`master` flags, B = the same with `-mfma` added to the AVX2 backend. Data:
`docs/benchmark-data/2026-11-24-intel/avx2/gcc-fma/`.

| | complex | real | DCT |
| --- | ---: | ---: | ---: |
| AVX2 without FMA (A) over AVX, geometric mean | 0.975 | 0.995 | 0.970 |
| AVX2 with FMA (B) over AVX2 without (A), all sizes | 1.061 | 1.066 | 1.049 |
| same, N = 64 to 4,096 (per size) | 1.18, 1.17, 1.10, 1.12 | 1.10, 1.18, 1.17, 1.14 | 1.08, 1.12, 1.10, 1.03 |
| AVX2 with FMA (B) over AVX, all sizes | 1.034 | 1.061 | 1.017 |
| AVX2 with FMA (B) over AVX, N = 64 to 4,096 | 1.14, 1.11, 1.18, 1.10 | 1.05, 1.18, 1.17, 1.12 | 0.99, 1.11, 1.12, 1.04 |
| through the library (`createComplexFFT` etc., AVX2 chosen), B over A, all sizes | 1.058 | 1.056 | 1.022 |
| same, N = 64 to 4,096 | 1.12 | 1.13 | 1.05 |
| noise: the AVX backend of B over the AVX backend of A (same code) | 1.021 | 1.022 | 0.988 |

Single cells vary by about 5% (0.94 to 1.08 for the unchanged AVX backend); from N = 16,384 up
(memory-bound) the effect is 1.0 within that. The gain is in the cache-resident sizes.

What this shows:

*   "No gain" was a build flag gap on GCC and Clang, not a property of AVX2: without FMA the
    GCC AVX2 backend is up to 3% *slower* than AVX (0.975, 0.995, 0.970); with FMA it is faster by
    5% to 7% over all sizes and by 10% to 18% for N = 64 to 4,096. That is the size of the gain MSVC already had.
*   So the AVX2 backend is worth keeping, with FMA in every compiler. `-mfma` is now in the GCC and
    Clang flags, and the AVX2 backend is chosen at run time only if the CPU has AVX2 *and* FMA
    (D21). A new test (`otfft_backend_test`) fails if a backend loses its instruction set flags.

Limits:

*   One CPU, GCC only, one thread. Not run on the Ryzen (Zen has FMA units, but the gain there is
    not measured), not with Clang (the flag is the same) or with the Intel compiler (its flags
    were not changed: `-mavx2` only, untested).
*   FMA rounds once instead of twice, so AVX2 results differ from AVX results in the last bits
    (they already did with MSVC). The unit tests pass with a tolerance of `1e-9 * N`.
*   The recheck "after R2.1" of the roadmap item stays: AVX-512 may change the picture.

Problems found
--------------

1.  **Prime lengths with `createComplexFFT`** ([#17](https://github.com/DEWETRON/otfft/issues/17),
    [#16](https://github.com/DEWETRON/otfft/issues/16)). Only radix 2, 3, 4, 5 and 8 have
    butterflies; every other factor uses a naive O(k^2) DFT (`fwdfftany` in
    `src/otfft_mixedradix.h`). That gives 12 MFLOPS at N=1,009 and 2 MFLOPS at
    N=10,007 (434 ms), and 48 s at N=100,003. From a prime factor of 46,341
    the index `(i*j)%k` overflows `int`, so the result is wrong (correct at
    N=30,011, wrong at 50,021) and the twiddle table is read at a negative
    offset. The unit tests did not cover primes. **Fixed** (roadmap R1.4,
    D13): lengths with a prime factor above 100 now use Bluestein's algorithm.
    One run on the Intel notebook above (MSVC, one thread): N=1,009 gives
    2,069 MFLOPS (was 39), N=10,007 gives 1,110 (was 5) and N=100,003 is correct
    and gives 901 (was wrong). The real FFT and DCT are not routed yet.
2.  **Factor 7** ([#18](https://github.com/DEWETRON/otfft/issues/18)). N=10,080 is 11x
    slower than FFTW and 3.4x slower than PocketFFT, much worse than
    neighbouring sizes. There was no radix-7 butterfly; 7 went to the generic
    code above. **Fixed** (roadmap R1.5, D15): there is a radix-7 butterfly
    now; N=10,080 is 2.0x faster on the Intel notebook and faster than
    PocketFFT. The radix 3 and 5 butterflies are still plain; see "Radix-7
    butterfly: effect on the Intel notebook".
3.  **Threading** ([#19](https://github.com/DEWETRON/otfft/issues/19)). OpenMP is used for N=16,384 where it makes OTFFT 2.5x
    slower, and scales to only 1.8x at N=4,194,304. **Partly fixed** (roadmap R1.6,
    D17): the class thresholds are at the measured break-even now and the
    serial table is used below 2^15 with several threads; the scaling above is
    not improved yet. See "Thread break-even and the OpenMP thresholds".
    The exp kernels of roadmap R1.9 (large N) are ported; on the Intel notebook they
    change the best class by 0.93x to 1.13x, see "Exp kernels (R1.9)". The eight-step
    code from N = 2^19 ran its six-step parts on one thread (a missing `omp parallel`);
    fixed in R1.10: SixStep 1.5x to 2.5x faster there, complex N = 4,194,304 with 8
    threads 1.19x, real 1.82x, DCT 1.58x (see "OpenMP structure of the eight-step and
    six-step code (R1.10)").
4.  **AVX2.** No gain over AVX in these tests, so the AVX2 backend added
    build time for no measured benefit. **Fixed** (roadmap R1.7, D21): the GCC and
    Clang builds of the AVX2 backend had no FMA (`-mavx2` does not enable it); with
    `-mfma` it is 5% to 7% faster over all sizes and 10% to 18% faster at N = 64 to 4,096
    (see "AVX2 backend: FMA with GCC and Clang (R1.7)").
5.  **DCT scale.** OTFFT's DCT-II output is 0.5 times FFTW's and PocketFFT's
    (they compute 2 * sum, OTFFT computes sum). Not a bug, but callers moving
    between libraries need to know.
6.  **Real FFT and DCT of length 2** (found on 2026-11-30). `createRealFFT(2)` and `createDCT(2)` crash with a
    segmentation fault in the first forward transform (`RFFT::fwd0`; the half-length complex FFT has length 1
    and no object for it, by reading the code). Length 4 and 8 work. **Fixed** (D54): the complex FFT of length 1
    leaves its value as it is, and the real FFT and the DCT of length 2 work.

Caveats
-------

*   The CPU governor was `schedutil` and other work was running. Sizes at N >= 1,048,576
    are memory-bound and vary by up to 30% between runs (FFTW-estimate at
    N=4,194,304 gave 2,054 to 4,976 MFLOPS in separate one-thread runs). Treat
    differences under 30% there as noise.
*   In the runs before 2026-11-30 FFTW's planning was limited to 10 s. At N = 4,194,304 the plans were worse
    than without a limit, and the `FFTW_ESTIMATE` plans were not estimates (D37).
*   One machine, one compiler, one run per setting. No ARM64 or AVX-512 numbers
    yet (roadmap R2.1 and R2.2).
*   PocketFFT is called through its high-level API, which looks up its plan cache
    and allocates temporary memory on each call. A hand-managed plan could be
    faster for small N.
*   FFTW is GPL licensed. It is linked only into the benchmark tool, never into
    the OTFFT library, and is not vendored in this repository.

Reproduce
---------

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DOTFFT_BUILD_BENCHMARKS=ON
cmake --build build --parallel --target otfft_bench
build/Release/otfft_bench --threads 1  --csv bench-t1.csv
build/Release/otfft_bench --threads 12 --csv bench-t12.csv
python3 benchmarks/report.py bench-t1.csv bench-t12.csv > tables.md
```

FFTW is found with pkg-config (`libfftw3-dev` on Debian and Ubuntu); its
OpenMP threading library `libfftw3_omp` is used when it is found next to it.
Without FFTW the benchmark runs the other libraries. To compare with an unpacked
upstream OTFFT release, configure with `-DOTFFT_UPSTREAM_DIR=<path to otfft-11.6e>`
and run `otfft_bench_upstream` with the same options; `benchmarks/compare_upstream.py`
turns pairs of CSV files into the ratio tables above. `--min-n N` skips
smaller sizes, `--max-n N` larger ones. Options: `--kinds complex,real,dct,roundtrip`,
`--sizes pow2,pow2all,smooth,prime`, `--lib NAME`, `--samples S`, `--quick`,
`--input fresh,resident`, `--fftw-time-limit SECONDS`, `--fragment GIB`, `--scatter GIB` or `--contiguous` (the
physical page layout, Linux only, D51, D53). `--kinds real` or `dct` together with
`--sizes pow2all` stopped at N = 2 before D54 (see "Problems found"); older scans use `--min-n 4`.

To compare two builds or two option sets where the time moves between processes (TwoPhase from 2^21 with one
thread, D53), `benchmarks/ab.py` (D55) runs each variant in many fresh processes, in random order, in each page
layout, and compares the distributions:

```bash
python3 benchmarks/ab.py --variant base=build-a/otfft_bench --variant new=build-b/otfft_bench \
    --processes 20 --states none,scatter,contiguous --pin 2 --max-load 1.0 --out ab-run \
    -- --kinds complex --sizes pow2all --min-n 2097152 --lib OTFFT-avx2 --threads 1 --input resident
```

It writes one CSV and log per process, `runs.csv` and `summary.md`: per state the ratio of the medians, its 95%
bootstrap interval, the chance that a process of the variant is faster, the spread of each variant, the processes
needed for an interval of about +-2.5%, and a verdict with the keep rule's limits. `--resume` continues a run that
was stopped, `--summarize DIR` recomputes the summary (`--library NAME` for one library), `--dry-run` prints the
commands. `python3 benchmarks/ab.py --help` describes every option.

The raw results and logs of this run are in
`docs/benchmark-data/2026-11-23/`; the upstream comparison is in
`docs/benchmark-data/2026-11-24/` (`up-*` main runs, `large-*` repeats).

### Threaded table: DIF4 at 2^16 and 2^17 (R1.8, D25)

Ryzen 9 3900X, GCC 15.2.0, AVX2, 12 threads, 2026-11-25. Library with the new table against the
same library with `old-table.txt` (a tuning file that sets the old picks, SixStep at 2^16 and DIT8
at 2^17), `otfft_bench --kinds complex --sizes pow2all --lib OTFFT-avx2 --threads 12 --min-n 65536`,
alternating, three rounds. Time for one forward plus one inverse transform, median of 3 rounds.

| log2 N | Old pick | New pick | Old (us) | New (us) | Speedup | Rounds (old / new) |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 16 | SixStep | DIF4 | 368.3 | 218.5 | 1.69x | 368, 372, 367 / 228, 219, 218 |
| 17 | DIT8 | DIF4 | 1,146.7 | 537.2 | 2.13x | 1,169, 1,147, 1,147 / 537, 515, 538 |

Which class is fastest per thread count (`ffttune`, two runs each for 2, 4, 8, 12 and 24 threads):
DIF4 at 2^16 and 2^17 for 4 or more threads in every run; the winner at 2^15, 2^19, 2^20 and 2^24
changes with the thread count or between runs. The earlier tuning-file A/B had 2.51x at 2^17; this run
gives 2.13x (the cause of the difference was not investigated). Limits: one CPU,
one compiler; the load of the machine was not logged for this run.

Raw results: `docs/benchmark-data/2026-11-24-ryzen3900x-linux/threaded-table/` (`tT-rN.txt` and
`.log` from `ffttune`, `old-rN.csv` and `new-rN.csv`).

Where the time goes in the mixed radix code, and what AVX passes would give (R1.5, issue #18)
----------------------------------------------------------------------------------------------

Question left open above: where does the remaining gap to FFTW (1.6x to 2.3x, lengths with
factors 3, 5 and 7) come from? Measured on 2026-11-25 on the Ryzen 9 3900X (GCC 15.2.0, `-O3
-mavx2 -mfma`, one thread, `schedutil` governor, about 0.6 load average before the runs).
**Nothing was changed in the library.**

Method: two small programs that include `src/otfft_mixedradix.h` as the AVX2 backend does
(`docs/benchmark-data/2026-11-25-ryzen3900x-linux/mixed-radix-passes/`).

1.  `passes.cpp` runs the passes of the forward transform in the order `fwdfft` chooses them
    (radix 8, 4, 2, 5, 3, 7 by divisibility) and times each pass alone on its own arrays, best of 9
    batches of at least 3 ms. Three runs (`passes-r1..r3.txt`); run-to-run differences are below 3%.
2.  `proto.cpp` has a prototype of `fwdcore3`, `fwdcore5` and `fwdcore7` that works on two values of
    `q` at once with 256-bit registers (`ymm`: `getpz2`, `mulpz2`, `jxpz2` of `otfft_misc.h`, the
    twiddle factor broadcast with `duppz2`), for even `s`. It is checked against the existing pass
    on the same input (maximum difference 0 in every case) and timed against it
    (`proto-r1..r3.txt`).

**Time per pass, forward transform, one thread** (run 2; ns/point = pass time over N)

| N | Pass (radix, `s`) | Time (us) | ns per point |
| ---: | --- | ---: | ---: |
| 10,080 | 8, s=1 | 13.6 | 1.35 |
| | 4, s=8 | 3.1 | 0.31 |
| | 5, s=32 | 10.0 | 0.99 |
| | 3, s=160 | 7.1 | 0.70 |
| | 3, s=480 | 7.1 | 0.70 |
| | 7, s=1440 (last pass) | 7.2 | 0.72 |
| | sum of the passes | 48.0 | 4.76 |
| 100,000 | 8, s=1 | 136.2 | 1.36 |
| | 4, s=8 | 36.8 | 0.37 |
| | 5, s=32, 160, 800, 4000 | 98.8 to 100.9 | 0.99 to 1.01 |
| | 5, s=20000 (last pass) | 58.7 | 0.59 |
| | sum of the passes | 630.7 | 6.31 |

The sum for N = 10,080 (48 us) is close to the 53 us that the 12,635 MFLOPS of the table above
mean for N = 10,080 (the transform also scales the result by 1/N, one more pass).

**Two-values-at-once prototype against the existing pass** (median of 3 runs, speedup of the pass)

| Pass | N | Existing (us) | Prototype (us) | Speedup (runs 1, 2, 3) |
| --- | ---: | ---: | ---: | --- |
| radix 3, s=160 | 10,080 | 7.3 | 3.9 | 1.89x, 1.90x, 1.91x |
| radix 3, s=480 | 10,080 | 7.4 | 3.9 | 1.89x, 1.92x, 1.91x |
| radix 5, s=32 | 10,080 | 10.2 | 5.1 | 2.01x, 1.96x, 1.98x |
| radix 5, s=160 | 100,000 | 103.7 | 52.3 | 1.98x, 1.96x, 1.92x |
| radix 5, s=4000 | 100,000 | 99.6 | 48.7 | 2.04x, 2.00x, 1.93x |
| radix 7, s=160 | 10,080 | 12.7 | 5.9 | 2.16x, 2.15x, 2.12x |
| radix 7, s=4 | 196 | 0.25 | 0.14 | 1.84x, 1.86x, 1.84x |
| radix 3, s=2 | 18 | 0.01 | 0.01 | 1.08x, 1.09x, 1.00x |

What this shows:

*   **The passes of radix 3, 5 and 7 are the time.** At N = 10,080 they are 31 of the 48 us, at
    N = 100,000 the five radix-5 passes are 458 of 631 us. Each costs 0.7 to 1.0 ns per point, about
    3 to 4 cycles at the clock of this CPU, and the code works on one complex number (128 bits) at a
    time, with a 256-bit CPU.
*   **Two values at once make the pass 1.9x to 2.2x faster**, and the result is bit-identical. The
    gain is the same at `s` = 4 to 4,000, so it does not depend on the size of the data (an array is 160 KB at
    N = 10,080 and 1.6 MB at N = 100,000, so both sizes are served from L2 and L3, not L1). With `s` = 2 there is nothing to gain (the loop over `p`
    dominates).
*   **The first pass (radix 8, `s` = 1) is the second largest cost**: 1.35 ns per point at both
    lengths, 28% of the passes at N = 10,080, and 3 to 4 times slower per point than the radix-8 or
    radix-4 passes with `s` = 8 (0.3 to 0.46 ns). With `s` = 1 the loop over `q` has one iteration, so
    nothing vectorises over `q`, and the twiddle factors are loaded for every butterfly. The cause
    was not isolated (not measured). The inputs of this pass at neighbouring `p` are adjacent in
    memory, so a version over two values of `p` looks possible; it was not prototyped.
*   **Estimate, not measured**: with the radix-3, 5 and 7 passes at 1.9x to 2.0x (the passes of
    the table above, N = 10,080), the sum of the passes falls from 48 us to about 33 us, the whole
    forward transform from about 53 us to about 37 us (about 18,000 MFLOPS against FFTW's 22,753),
    that is from 1.8x to about 1.3x behind FFTW. The last pass (radix 7 with `s` = 1,440 here, no
    twiddle factors, "end" form), the inverse transform and the OpenMP variants of the passes (the
    transform uses them from N = 2^15, also with one thread) were not prototyped.

Limits: one CPU, GCC 15.2.0, AVX2 build, two lengths, forward transform only, passes timed alone
with the data in cache (in the transform each pass reads what the previous one wrote). A pass
that is faster alone may gain less in the transform. The `proto.cpp` passes have no tests beyond
the comparison above. The SSE2 backend has no 256-bit registers; its passes stay as they are.

Raw results and the two programs: `docs/benchmark-data/2026-11-25-ryzen3900x-linux/mixed-radix-passes/`.


AVX passes in the library (R1.5, D28)
-------------------------------------

The prototype of the section above is in `src/otfft_mixedradix.h` for the radix-3, 5 and 7 core
passes (forward and inverse, serial and OpenMP), for even `s`. Measured on 2026-11-25, Ryzen 9
3900X, GCC 15.2.0, Release, `schedutil` governor, one thread. `otfft_bench --kinds complex
--sizes smooth --lib OTFFT-avx2 --threads 1`, the benchmark binary of the library before the
change (`master` at `80d928f`) and after, alternately, five rounds, OTFFT rows only. Time for one
forward transform (`fwd0`, without the 1/N scaling), median of the 5 rounds. The inverse
transform has the same kind of passes (`invcore3`, `invcore5`, `invcore7`) but was not timed.

| N | Factors | Before (us) | After (us) | Speedup | Per round |
| ---: | --- | ---: | ---: | ---: | --- |
| 480 | 2^5 3 5 | 1.5 | 1.3 | 1.15x | 1.20, 1.15, 1.18, 1.15, 1.15 |
| 1,000 | 2^3 5^3 | 4.1 | 3.2 | 1.26x | 1.25, 1.27, 1.30, 1.24, 1.27 |
| 3,000 | 2^3 3 5^3 | 14.7 | 10.8 | 1.37x | 1.36, 1.35, 1.41, 1.35, 1.39 |
| 10,080 | 2^5 3^2 5 7 | 51.5 | 40.7 | 1.27x | 1.25, 1.23, 1.31, 1.26, 1.28 |
| 100,000 | 2^5 5^5 | 732.9 | 548.9 | 1.34x | 1.35, 1.36, 1.34, 1.35, 1.30 |
| 1,000,000 | 2^6 5^6 | 16,208.6 | 16,701.5 | 0.97x | 0.98, 0.97, 1.01, 0.98, 0.97 |

What this shows:

*   **1.15x to 1.37x faster for the lengths up to 100,000**, the rounds agree within 0.1x. At
    N = 10,080 the sum of the passes fell from 48 to 37 us when timed alone (the harness of the
    section above, rerun with the library code), and the transform from 51.5 to 40.7 us: both fall by about
    11 us. The estimate of the section above (53 to 37 us for the forward transform with the
    1/N scaling) was a little too high for the gain (the end pass of radix 7 stays scalar).
*   **N = 1,000,000 did not change** (0.97x, rounds from 0.97x to 1.01x): the arrays are 16 MB and
    the passes wait for memory, not for the arithmetic.
*   **The gap to FFTW** (N = 10,080: 1.8x, FFTW 29.5 us) is not re-measured here; against the same
    FFTW time it would be 40.7 / 29.5 = about 1.4x. Not measured: FFTW was not run after the change.

Limits: one CPU, one compiler, AVX2, one thread. The other passes (end passes, radix 2, 4 and 8, the
first pass) are unchanged. The OpenMP variants are used from N = 2^15 also with one thread (as in
the 100,000 and 1,000,000 rows); runs with several threads were not made.

Raw results: `docs/benchmark-data/2026-11-25-ryzen3900x-linux/mixed-radix-avx-passes/`
(`old-rN.csv` and `new-rN.csv`).

First pass (s = 1) of radix 8 and 4 with two values of p at once (R1.5, D29)
-----------------------------------------------------------------------------

Measured on 2026-11-25, Ryzen 9 3900X, GCC 15.2.0, Release, one thread (load average 4.9 before
the runs, mostly the editor). Two steps.

1.  **Prototype of the pass alone** (`proto2.cpp`, output `proto2-run.txt`): the `s` = 1 pass with two
    values of `p` in one register, against the existing pass on the same input. With the
    twiddle factors as products of w1 (same arithmetic as the scalar code): result bit-identical,
    1.40x faster (radix 8: N = 5,040 from 6.6 to 4.7 us, N = 10,080 from 13.2 to 9.4 us, N = 100,000
    from 134 to 96 us). With
    all seven twiddle factors loaded from the table: 1.7x to 2.0x faster (N = 10,080: 13.2 us to
    7.1 us), differences to the old result about 2.5e-14. Radix 4 (table twiddle factors, odd `m`
    with a scalar tail): 1.44x to 1.63x (N = 1,260: 1.03 us to 0.64 us).
2.  **In the library**, `otfft_bench --kinds complex --sizes smooth --lib OTFFT-avx2 --threads 1`,
    binary of `master` (after D28, `8ca0c36`) and after the change, alternately, five rounds, OTFFT
    rows only, one forward transform, median:

| N | Factors | First pass | Before (us) | After (us) | Speedup | Per round |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 480 | 2^5 3 5 | radix 8, odd m | 1.30 | 1.05 | 1.23x | 1.26, 1.25, 0.82, 1.22, 1.22 |
| 1,000 | 2^3 5^3 | radix 8, odd m | 3.22 | 2.69 | 1.20x | 1.20, 1.25, 1.18, 1.18, 1.20 |
| 3,000 | 2^3 3 5^3 | radix 8, odd m | 10.65 | 9.08 | 1.17x | 1.22, 1.20, 1.17, 1.16, 1.18 |
| 10,080 | 2^5 3^2 5 7 | radix 8, even m | 40.73 | 35.06 | 1.16x | 1.19, 1.18, 1.15, 1.13, 1.13 |
| 100,000 | 2^5 5^5 | radix 8, odd m | 549.25 | 493.95 | 1.11x | 1.13, 1.14, 1.11, 1.05, 1.10 |
| 1,000,000 | 2^6 5^6 | radix 8, even m | 16,399 | 16,528 | 0.99x | 0.99, 1.00, 1.00, 0.96, 1.06 |

The variant with all seven twiddle factors from the table (not kept) gave 1.31x, 1.26x, 1.23x, 1.19x,
1.10x and 0.93x at the same lengths (rounds 0.90 to 0.98 at N = 1,000,000), files `*-alltable-r*.csv`.

What this shows:

*   **1.11x to 1.23x faster for N = 480 to 100,000** on top of the AVX passes of D28. Against the
    library before D28 (table in the section "AVX passes in the library", other runs, same
    machine) the two changes together give 1.43x (N = 480), 1.52x (1,000), 1.62x (3,000), 1.47x
    (10,080: 51.5 to 35.1 us) and 1.48x (100,000). The "before" of this table (40.7 us at N =
    10,080) is the "after" of that one (40.7 us).
*   **N = 1,000,000 is unchanged**, which is why the twiddle factors w4 to w7 stay products: the
    table is 16 MB and the pass is memory bound.
*   **FFTW**: 29.5 us at N = 10,080 (earlier section); 35.1 us is 1.19x of it (the earlier gap was 1.8x).
    FFTW was not run again, so this compares with the old FFTW measurement.

Limits: one CPU, one compiler, AVX2, one thread, forward transform only (the inverse passes were
tested but not timed); the rounds at N = 480 have one outlier (0.82x). The radix-2 first pass, the
end passes and the passes with an odd `s` are still scalar.

Raw results: `docs/benchmark-data/2026-11-25-ryzen3900x-linux/mixed-radix-first-pass/`
(`before-rN.csv`, `after-rN.csv`, the table variant `*-alltable-rN.csv`, `proto2.cpp`, `proto2-run.txt`).

Lengths with factors 3, 5 and 7 against FFTW after the AVX passes (R1.5, D28, D29)
------------------------------------------------------------------------------------

The FFTW comparison of the section "Lengths with factors 3, 5 and 7 against FFTW on the Ryzen 9
3900X", repeated after the AVX passes of D28 and D29 (library at `1929f76`). Measured on 2026-11-25,
same machine and settings: GCC 15.2.0, Release, `schedutil` governor, one thread, FFTW 3.3.10 (the
distribution package `sse2-avx`, `FFTW_MEASURE`, the same as before), `otfft_bench --kinds complex
--sizes smooth --lib NAME --threads 1`, `OTFFT-avx2` and `FFTW-measure` run alternately, three
rounds. Load average 0.6 to 0.95 at the start of each run (`load.txt`). One forward transform,
median of the 3 rounds. "Before" is the table of that section (the library before D15 and D16 had
the earlier numbers, listed there).

| N | Factors | OTFFT now (us) | OTFFT now (MFLOPS) | FFTW now (us) | FFTW now (MFLOPS) | OTFFT time over FFTW now | before | Per round (now) | OTFFT time over PocketFFT now | before |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 480 | 2^5 3 5 | 1.06 | 20,194 | 0.76 | 28,154 | 1.39x | 2.09x | 1.39, 1.36, 1.40 | 0.29x | 0.45x |
| 1,000 | 2^3 5^3 | 2.69 | 18,496 | 1.95 | 25,497 | 1.38x | 2.15x | 1.37, 1.36, 1.38 | 0.35x | 0.56x |
| 3,000 | 2^3 3 5^3 | 9.12 | 18,992 | 6.53 | 26,525 | 1.40x | 2.31x | 1.38, 1.38, 1.40 | 0.37x | 0.62x |
| 10,080 | 2^5 3^2 5 7 | 35.34 | 18,965 | 28.92 | 23,180 | 1.22x | 1.80x | 1.22, 1.18, 1.23 | 0.22x | 0.31x |
| 100,000 | 2^5 5^5 | 493.37 | 16,833 | 380.02 | 21,854 | 1.30x | 1.99x | 1.30, 1.27, 1.32 | 0.27x | 0.42x |
| 1,000,000 | 2^6 5^6 | 16,657 | 5,983 | 10,766 | 9,256 | 1.55x | 1.58x | 1.58, 1.45, 1.55 | 0.54x | 0.54x |

What this shows:

*   **The gap to FFTW is now 1.2x to 1.4x for N = 480 to 100,000** (before 1.8x to 2.3x for these
    lengths), N = 10,080 1.22x (before 1.80x). The rounds agree within 0.05x (0.1x at N = 100,000).
*   **N = 1,000,000 did not change**: 1.55x (before 1.58x), rounds from 1.45x to 1.58x. D28 and D29
    do not help there (one thread, memory bound); this is now the largest gap in the table.
*   **PocketFFT**: OTFFT needs 0.22x to 0.37x of its time up to N = 100,000 (before 0.31x to 0.62x) and
    0.54x at N = 1,000,000 (unchanged).
*   With these numbers the "2x" of the roadmap item R1.5 is about 1.2x to 1.4x up to N = 100,000.

Limits: same as the earlier section: one CPU, one thread, one compiler, AVX2 backend; the FFTW package
is `sse2-avx`, not an AVX2 build with FMA. Six lengths
only; lengths with factors 11 and 13 were not run. The "before" column is the earlier measurement,
not repeated with the old library today (its own rounds agreed within 0.15x). The FFTW MFLOPS differ
from the earlier table by up to 3% (N = 10,080: 23,180 against 22,753) between the two runs.

Raw results: `docs/benchmark-data/2026-11-25-ryzen3900x-linux/fftw-after-avx-passes/`
(`otfft-rN.csv`, `fftw-rN.csv`, logs, `load.txt`).

OpenMP break-even of the mixed radix code, the real FFT and the DCT (R1.6, issue #19, D30)
------------------------------------------------------------------------------------------

Question left open by D17: where do threads start to pay off for the code that D17 did not change
(mixed radix, real FFT, DCT, Bluestein)? Measured on 2026-11-25 on the Ryzen 9 3900X (12 cores, 24
threads, one NUMA node), GCC 15.2.0, Release, AVX2, `schedutil` governor, threads not pinned,
library at `1929f76` (before) and with the thresholds of D30 (after).

Method: `thr.cpp` (`docs/benchmark-data/2026-11-25-ryzen3900x-linux/omp-thresholds/`) uses the public
API only. For each kind, length and thread count it sets `omp_set_num_threads`, makes the plan,
and times `fwd0` (median of 11 batches of at least 4 ms), for **four plans** per thread count with the
addresses of the buffers shifted by a dummy allocation; the best of the four is used. The thread
counts are 1, 2, 4 and 12 (`sweep2.txt` before, `sweep3.txt` after; the table below is 12 threads, 2 and 4
threads give a similar picture, see the sweep files). A first sweep without the four plans (`sweep-r1.txt`, `sweep-r2.txt`)
showed why they are needed.

**The speed depends on where the buffers are.** The same mixed radix transform of N = 15,360 took 72
us with one placement of the buffers and 44 us with another, N = 30,720 167 us and 119 us, with one
thread and no threading code involved (below 2^15). Over four placements the worst/best ratio of
the one-thread time was up to 2.0 (N = 98,304, 3 * 2^15), typically 1.2 to 1.5 for the mixed radix
code, 1.0 to 1.4 for the real FFT, DCT and Bluestein (`spread` in the sweep files). It is the same
machine and the same code, so it is not NUMA (one node), and the cause was not isolated; 4 KB
aliasing between the input and the work buffer would fit but is **not shown**. This also means
that single numbers of this document that compare two binaries are only comparable when both run
the same allocation sequence, as the D28 and D29 comparisons did.

**Mixed radix, N = 15 * 2^k** (12 threads; time in us for one forward transform; "1 thread" is the best of 4 placements of the run before the change)

| N | 1 thread | 12 threads before | 12 threads after | After over 1 thread | Before over 1 thread |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 30,720 | 121.7 | 123.3 | 123.2 | 0.99x | 0.99x |
| 61,440 | 284.7 | 491.6 | 256.7 | 1.11x | 0.58x |
| 122,880 | 639.5 | 1,012.5 | 484.5 | 1.32x | 0.63x |
| 245,760 | 1,212.7 | 1,965.2 | 955.5 | 1.27x | 0.62x |
| 491,520 | 3,599.9 | 3,828.0 | 3,659.0 | 0.98x | 0.94x |
| 983,040 | 16,454.5 | 9,536.7 | 9,328.8 | 1.76x | 1.73x |
| 1,966,080 | 35,489.3 | 23,014.2 | 23,851.7 | 1.49x | 1.54x |

**Mixed radix, N = 3 * 2^k** (12 threads; time in us for one forward transform; "1 thread" is the best of 4 placements of the run before the change)

| N | 1 thread | 12 threads before | 12 threads after | After over 1 thread | Before over 1 thread |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24,576 | 81.2 | 80.6 | 80.0 | 1.02x | 1.01x |
| 49,152 | 213.8 | 410.3 | 177.3 | 1.21x | 0.52x |
| 98,304 | 438.1 | 745.9 | 443.6 | 0.99x | 0.59x |
| 196,608 | 1,021.5 | 1,618.0 | 934.0 | 1.09x | 0.63x |
| 393,216 | 2,384.6 | 3,154.0 | 2,200.4 | 1.08x | 0.76x |
| 786,432 | 10,725.1 | 5,936.9 | 5,929.1 | 1.81x | 1.81x |
| 1,572,864 | 27,937.4 | 16,575.7 | 15,451.0 | 1.81x | 1.69x |

**Real FFT, N = 2^k** (12 threads; time in us for one forward transform; "1 thread" is the best of 4 placements of the run before the change)

| N | 1 thread | 12 threads before | 12 threads after | After over 1 thread | Before over 1 thread |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 31.5 | 31.5 | 29.3 | 1.08x | 1.00x |
| 32,768 | 86.1 | 148.4 | 61.2 | 1.41x | 0.58x |
| 65,536 | 179.0 | 282.7 | 149.6 | 1.20x | 0.63x |
| 131,072 | 307.3 | 675.8 | 274.7 | 1.12x | 0.45x |
| 262,144 | 925.6 | 1,158.4 | 639.9 | 1.45x | 0.80x |
| 524,288 | 2,394.9 | 2,364.1 | 2,355.7 | 1.02x | 1.01x |
| 1,048,576 | 7,303.6 | 5,834.0 | 6,255.1 | 1.17x | 1.25x |
| 2,097,152 | 21,528.3 | 9,108.3 | 8,911.8 | 2.42x | 2.36x |
| 4,194,304 | 44,492.0 | 24,596.2 | 25,052.3 | 1.78x | 1.81x |

**DCT, N = 2^k** (12 threads; time in us for one forward transform; "1 thread" is the best of 4 placements of the run before the change)

| N | 1 thread | 12 threads before | 12 threads after | After over 1 thread | Before over 1 thread |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 44.0 | 42.2 | 39.7 | 1.11x | 1.04x |
| 32,768 | 92.0 | 197.5 | 81.9 | 1.12x | 0.47x |
| 65,536 | 192.3 | 381.9 | 196.1 | 0.98x | 0.50x |
| 131,072 | 379.5 | 744.0 | 369.6 | 1.03x | 0.51x |
| 262,144 | 1,085.2 | 1,561.7 | 1,036.4 | 1.05x | 0.69x |
| 524,288 | 3,511.5 | 3,101.9 | 3,316.1 | 1.06x | 1.13x |
| 1,048,576 | 10,577.8 | 7,458.1 | 7,331.9 | 1.44x | 1.42x |
| 2,097,152 | 26,553.4 | 14,680.9 | 14,568.3 | 1.82x | 1.81x |
| 4,194,304 | 58,727.7 | 36,197.5 | 36,461.9 | 1.61x | 1.62x |

What this shows (12 threads):

*   **Mixed radix: threads lose from 2^15 to about 400,000 and win from about 800,000.** With the old
    threshold 2^15, N = 61,440 took 492 us with 12 threads against 285 us with one (0.58x), N = 49,152 0.52x,
    N = 393,216 0.76x. At N = 491,520 it is 0.94x, at N = 786,432 1.81x and at 983,040 1.73x. The new
    threshold 2^19 puts the break-even between the two.
*   **Real FFT and DCT: the loss is 0.45x to 0.8x from 2^15 to 2^18, break-even at 2^19 to 2^20.**
    N = 131,072: real 676 us with 12 threads against 307 us with one (0.45x), DCT 0.51x. The loops
    around the complex FFT (OMP_THRESHOLD 2^15) were threaded far below the length where it pays off; with
    2^20 the 12-thread time is the one-thread time (1.0x to 1.1x) up to 2^19 and the gain from 2^20
    (1.4x to 2.4x) is unchanged. At N = 2^19 the DCT with 12 threads is 7% slower with the new
    threshold (3,316 us against 3,102 us; the real FFT 2,356 against 2,364 us).
*   **Not changed**: Bluestein (gains from N = 65,537 on, 1.6x to 2.6x with 12 threads; at N = 32,771 12 threads give
    0.91x and 2 threads 1.45x, one length), the power-of-two complex FFT (control: 0.95x to 1.06x at 2^14
    to 2^16 as D17 intended, 1.3x to 3.3x from 2^18 with 4 and 12 threads; 2^17 shows 1.6x for every thread count, which is a placement effect of the one-thread run) and the eight-step code (reached by the factory only from
    2^15 and measured as part of the power-of-two control).
*   **Two threads**: at N = 2^18 the power-of-two FFT is 0.83x with 2 threads (SixStep) and 1.3x
    with 4 and 12; the real FFT of N = 2^19 (complex FFT of 2^18) is 0.75x with 2 threads
    after the change (4 threads 0.94x). The threaded table is not per thread count (D14).

Limits: one CPU, one compiler, AVX2, threads not pinned (the 3900X has four L3 groups, which can
change the scaling between 4 and 12 threads), the "1 thread" column of each run is its own best of 4
placements and moved by up to 40% between the two sweeps for the same length (placement, load average 1
to 4 during the runs: the sweeps load all cores themselves), so the 12-thread columns are compared
in absolute time and the ratios use the "before" one-thread time. The Intel notebook was not run; D17 found
a break-even of the same class that differed by up to 2^4 between two CPUs, so the values are the
ones of this CPU and a compromise only in the sense that they lose nothing on it. The eight-step thresholds
and the Bluestein thresholds were not changed.

Raw results: `docs/benchmark-data/2026-11-25-ryzen3900x-linux/omp-thresholds/` (`thr.cpp`, `sweep*.sh`,
`sweep-r1.txt`, `sweep-r2.txt`, `sweep2.txt` before, `sweep3.txt` after, `load*.txt`).

Where the work buffer sits: the speed depends on its distance to the input (R1.5, D31)
------------------------------------------------------------------------------------

The side finding of the section "OpenMP break-even of the mixed radix code, the real FFT and the DCT": the
same transform takes up to 3.4x longer depending on the addresses of its buffers. Measured on 2026-11-25
on the Ryzen 9 3900X (one NUMA node, 12 cores; GCC 15.2.0, Release, AVX2, one thread, `schedutil`
governor). Raw data and programs: `docs/benchmark-data/2026-11-25-ryzen3900x-linux/work-buffer-placement/`.

**1. One pass sequence, buffers placed by hand** (`place.cpp`, `place1.cpp`: `fwdfft` of the mixed radix code
on three buffers x, y (the work buffer) and W (the twiddle table) at chosen offsets inside one 4096-byte
aligned allocation, best of 25 runs for each offset).

*   N = 15,360: 41.2 to 57.9 us over the offsets (x 1.40); with a step of 16 bytes 43.8 us at best, 65.4 us at
    worst (1.49x), slow when y is 16 to 150 bytes above x (modulo 4096), fast at 0. The offset of
    W had no effect (every W offset has a fast y offset).
*   N = 98,304: 291 us at best; slow (to 1.61x) for y 0 to 448 bytes and 3,840 to 4,032 bytes above x.
*   N = 10,080 and 100,000: no offset is more than 10% slower than the best. N = 15,360, 30,720 and
    98,304 have eight input streams in the first pass that are 2,048 or 4,096 bytes apart (N/8 times 16
    bytes); N = 10,080 and 100,000 have not. That fits 4 KB aliasing or the sets of the L1 cache,
    but the cause was **not isolated**.

**2. Through the library, the work buffer at a chosen distance** (`scanlib.cpp` with the patch
`experiment-env-offset.patch` that reads the distance from an environment variable; `scan-complex.txt`:
71 lengths, 64 offsets each, one thread, best of 40 runs; `scan-heldout.txt`: 93 random lengths
2^a 3^b 5^c 7^d from 600 to 1.2 million and powers of two, 80 of them new).

*   104 of the 151 distinct lengths vary by more than 10% over the offsets (median of the 71 chosen lengths
    1.93x, of the 93 held-out lengths 1.15x), the largest 3.43x (N = 86,016). Offset 0 (the work buffer page
    aligned to the input) is among the worst: median 1.10x, largest 3.43x over the best.
*   Over the 71 lengths the fixed distance 1728 bytes (modulo 4096) is within 1.06x of the best for
    each; for the 80 other lengths within 1.07x (mean 1.030x). Offsets 1216 and 2368 are as good; 19 of 64
    offsets are within 1.10x of the best for all 71 lengths. Offsets next to 1728 are not all good
    (1536 and 1792 are 2.0x slower for one length each), so the value was checked on the lengths it was
    not chosen on.

**3. With the change (D31)**, `sweep4.txt` (`thr.cpp`, one thread, four plans per length with the buffers
shifted by a dummy allocation, best and worst of the four) against `sweep2.txt` (the same, before the
change, run earlier the same day, not alternated):

| Kind | N | Before: best / worst of 4 (us) | After: best / worst of 4 (us) | Worst before over worst after | Best before over best after |
| --- | ---: | ---: | ---: | ---: | ---: |
| bluestein | 2,053 | 89.3 / 115.2 | 74.6 / 85.0 | 1.35x | 1.20x |
| bluestein | 8,209 | 394.8 / 414.5 | 315.7 / 334.6 | 1.24x | 1.25x |
| bluestein | 65,537 | 7,069.9 / 7,140.6 | 5,841.8 / 5,900.2 | 1.21x | 1.21x |
| dct | 16,384 | 44.0 / 48.8 | 38.6 / 43.2 | 1.13x | 1.14x |
| dct | 65,536 | 192.3 / 205.8 | 164.4 / 189.1 | 1.09x | 1.17x |
| mixed15 | 15,360 | 56.7 / 71.4 | 43.3 / 44.6 | 1.60x | 1.31x |
| mixed15 | 61,440 | 284.7 / 424.2 | 194.8 / 218.2 | 1.94x | 1.46x |
| mixed15 | 245,760 | 1,212.7 / 1,479.5 | 864.3 / 907.5 | 1.63x | 1.40x |
| mixed15 | 491,520 | 3,599.9 / 5,543.8 | 3,087.2 / 3,241.6 | 1.71x | 1.17x |
| mixed3 | 12,288 | 35.7 / 45.0 | 32.9 / 34.2 | 1.31x | 1.09x |
| mixed3 | 49,152 | 213.8 / 265.1 | 149.2 / 155.2 | 1.71x | 1.43x |
| mixed3 | 98,304 | 438.1 / 876.2 | 318.0 / 333.9 | 2.62x | 1.38x |
| mixed3 | 196,608 | 1,021.5 / 1,879.6 | 700.6 / 728.6 | 2.58x | 1.46x |
| mixed3 | 393,216 | 2,384.6 / 4,101.5 | 1,714.4 / 1,731.5 | 2.37x | 1.39x |
| pow2 | 8,192 | 27.7 / 31.9 | 25.1 / 25.9 | 1.23x | 1.10x |
| pow2 | 16,384 | 43.7 / 58.6 | 36.7 / 52.5 | 1.12x | 1.19x |
| pow2 | 65,536 | 204.1 / 224.5 | 179.0 / 188.0 | 1.19x | 1.14x |
| pow2 | 131,072 | 718.4 / 747.1 | 507.0 / 512.1 | 1.46x | 1.42x |
| real | 16,384 | 31.5 / 43.8 | 40.6 / 42.2 | 1.04x | 0.78x |
| real | 65,536 | 179.0 / 195.1 | 168.4 / 176.8 | 1.10x | 1.06x |
| real | 262,144 | 925.6 / 999.6 | 864.6 / 899.2 | 1.11x | 1.07x |

Over all 54 lengths of the sweep (mixed radix, real FFT, DCT, Bluestein, power of two): worst of four placements, before over after: median 1.12x, largest 2.62x; best of four: median 1.10x, from 0.78x to 1.51x; worst over best placement: before median 1.07, largest 2.00; after median 1.04, largest 1.43.

What this shows:

*   **Mixed radix lengths with a large power-of-two factor gain the most**: 1.6x to 2.6x in the worst case
    (N = 98,304: 876 to 334 us), 1.3x to 1.5x in the best case. Real FFT, DCT and Bluestein gain 1.0x to 1.35x.
    Lengths that were not sensitive (N = 3,072, 6,144, 3,840) do not change.
*   **Remaining**: the power-of-two FFT of N = 16,384 varies by 1.43x between the four placements after the
    change (36.7 to 52.5 us; 1.34x before); the real FFT of N = 16,384 lost its lucky placement (best 31.5 us
    before, 40.6 us after; the worst 43.8 us before, 42.2 us after); the DCT of N = 32,768 and 65,536 varies
    by 1.15x. The twiddle table and the buffers of the real FFT and the DCT are not placed.
*   **Compared with FFTW (R1.5)** (`fftw-after-fix/`, the benchmark of the section "Lengths with factors 3, 5 and
    7 against FFTW after the AVX passes", three rounds, one thread, same FFTW): OTFFT time over FFTW before and
    after the change: N = 480 1.39x and 1.42x, 1,000 1.38x and 1.42x, 3,000 1.40x and 1.41x, 10,080 1.22x and 1.25x,
    **100,000 1.30x and 1.13x** (493 to 424 us), 1,000,000 1.55x and 1.55x. These six lengths are mostly not
    sensitive to the placement, so the earlier FFTW comparison stands; the lengths with a large power-of-two
    factor (3 * 2^k, 15 * 2^k) were not compared with FFTW.

Limits: one CPU, one compiler, one thread; the "before" columns come from an earlier sweep of the same day
(each value moves by up to 10% between runs of the same binary); 1728 bytes was chosen on this CPU and **is not
known to be good on others** (4 KB aliasing exists on Intel CPUs too, but the offsets of the bad bands depend on
the CPU); the cause was not isolated; the real FFT, DCT and Bluestein were not scanned for their own best
distance, they only got the one of the complex FFT.

Local AVX2 dispatch profile on Core Ultra 7 268V
------------------------------------------------

The 2026-12-02 measurements in this and the following WSL sections used the
library and benchmark before the TwoPhase algorithm (D35) and the benchmark
input-handling changes (D37) were merged. They are not measurements of the
current default dispatch or current benchmark input handling.

On 2026-12-02, the Windows MSVC Release build was measured with `otfft_bench`,
explicitly selecting `OTFFT-avx2`. Three alternating default/profile rounds at
one and eight threads covered 2^15 to 2^24, with nine samples and a 10 ms
target batch. The benchmark times one forward complex transform **including
the input copy** and checks it against PocketFFT. FFTW was not available in
this build. MSVC does not define `__OPTIMIZE__`, so the benchmark's "optimised
build: NO" message is misleading here; the Release project enables MaxSpeed.

The following are medians of the three per-run median times; individual paired
ratios are included because the laptop was noisy. The profile used for this
sweep selected DIF8 at every listed length.

| Threads | log2 N | Default (us) | Profile (us) | Default / profile | Per-round ratios |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 16 | 413 | 378 | 1.09x | 0.97, 1.00, 1.10 |
| 1 | 22 | 69,841 | 52,292 | 1.34x | 1.45, 1.32, 1.44 |
| 1 | 23 | 140,175 | 97,475 | 1.44x | 1.34, 1.37, 2.08 |
| 8 | 15 | 235 | 171 | 1.37x | 0.69, 1.34, 1.38 |
| 8 | 16 | 610 | 496 | 1.23x | 0.70, 1.23, 0.99 |
| 8 | 17 | 1,636 | 652 | 2.51x | 1.37, 2.51, 2.87 |
| 8 | 18 | 1,421 | 1,153 | 1.23x | 1.00, 1.11, 1.37 |
| 8 | 19 | 4,146 | 2,544 | 1.63x | 1.20, 1.83, 1.64 |
| 8 | 20 | 6,842 | 5,541 | 1.23x | 0.86, 1.36, 1.36 |
| 8 | 21 | 14,701 | 10,913 | 1.35x | 0.72, 1.37, 1.41 |
| 8 | 22 | 30,098 | 28,184 | 1.07x | 0.84, 1.12, 1.19 |
| 8 | 23 | 69,079 | 57,985 | 1.19x | 0.76, 1.22, 1.19 |
| 8 | 24 | 128,864 | 115,582 | 1.11x | 1.08, 1.21, 1.09 |

At eight threads and 2^16, five further alternating pairs compared DIF8 with
DIF16, using 15 samples and a 20 ms target batch. DIF16 was faster in every
pair: DIF8 / DIF16 time ratios were 1.11-1.41 for a forward transform and
1.21-1.37 for a round trip. The local profile now selects DIF16 there. Earlier
direct tuner runs had mixed winners, so the magnitude remains workload- and
environment-dependent. Neither these results nor the profile establish a
portable default or an FFTW comparison.

Core Ultra 7 268V: OTFFT and FFTW on WSL2
-----------------------------------------

On 2026-12-02, Ubuntu 26.04 under WSL2, GCC 15.2 Release, FFTW 3.3.10
(`sse2-avx`, OpenMP) and the explicitly selected OTFFT AVX2 backend were
compared on the same laptop. `ffttune` was run separately on GCC for 2^14-2^22
with one thread and 2^15-2^22 with eight threads, nine batches of about 20 ms.
Its picks were combined into an exploratory WSL profile; several were ties and
the threaded tuning showed very large outliers. This is not the Windows/MSVC
profile.

`otfft_bench --kinds complex --sizes pow2 --min-n 65536 --samples 9
--target-ms 10` was run in three alternating rounds each for default OTFFT,
the WSL profile and `FFTW-measure`, at one and eight threads. A second
eight-thread comparison set `OMP_WAIT_POLICY=PASSIVE` for all three variants;
the profile was not retuned for this policy. Times below are microseconds,
medians of the three run medians. Ratios divide those medians, not the paired
ratios.

| Threads / wait | log2 N | Default OTFFT | Tuned OTFFT | FFTW | Tuned / FFTW | Per-round tuned / FFTW |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 / default | 16 | 429 | 403 | 291 | 1.38x | 1.66, 1.41, 1.03 |
| 1 / default | 18 | 2,412 | 1,881 | 1,224 | 1.54x | 1.39, 1.58, 1.69 |
| 1 / default | 20 | 11,194 | 11,518 | 8,469 | 1.36x | 1.13, 1.35, 1.38 |
| 1 / default | 22 | 69,790 | 55,421 | 127,261 | 0.44x | 0.36, 0.43, 0.52 |
| 8 / default | 16 | 592 | 215 | 134 | 1.60x | 80.82, 1.40, 1.62 |
| 8 / default | 18 | 12,832 | 8,127 | 783 | 10.38x | 4.56, 1.45, 10.40 |
| 8 / default | 20 | 13,187 | 19,155 | 4,303 | 4.45x | 4.07, 5.56, 4.53 |
| 8 / default | 22 | 28,272 | 33,014 | 43,854 | 0.75x | 0.58, 0.85, 0.82 |
| 8 / passive | 16 | 475 | 692 | 489 | 1.42x | 1.53, 1.34, 1.42 |
| 8 / passive | 18 | 1,851 | 1,774 | 887 | 2.00x | 1.49, 2.71, 2.05 |
| 8 / passive | 20 | 8,078 | 6,307 | 4,129 | 1.53x | 1.20, 1.59, 1.60 |
| 8 / passive | 22 | 37,668 | 20,792 | 38,897 | 0.53x | 0.60, 0.68, 0.41 |

These are exploratory results, not stable rankings: default-wait threaded
outliers and the variation between rounds are especially large. The 2^22 FFTW
plans reached the benchmark's 10-second planning limit, so their times need not
represent FFTW's best plan. OTFFT's timed forward transform includes an input
copy; FFTW's out-of-place transform does not. Each result was checked against
PocketFFT. No affinity, host isolation or CPU frequency control was applied.
The benchmark does not establish a cause for the WSL timing variance.

Raw CSVs, tuning files and tuner logs:
`docs/benchmark-data/2026-12-02-intel-wsl/`.

Copy cost and kernel samples on WSL2
-----------------------------------

On 2026-12-02, the same GCC 15.2 Release / FFTW 3.3.10 WSL2 build was
measured with one thread and the exploratory WSL AVX2 profile above (DIF16
at 2^18, DIF8 at 2^20). The accompanying `measure.cpp` uses aligned buffers
and checks both in-place results against FFTW out-of-place. FFTW uses
`FFTW_MEASURE` with the same 10-second limit. Each cell below is the median
of five independent runs, each the median of 11 batches (20 executions per
batch at 2^18, six at 2^20). The size order alternated between runs; the
measurement modes within each run were executed in a fixed order.

| log2 N | Copy only | OTFFT in-place | OTFFT copy + FFT | FFTW in-place | FFTW copy + FFT | FFTW out-of-place |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 217 | 1,892 | 2,212 | 1,260 | 1,670 | 1,349 |
| 20 | 619 | 11,691 | 13,118 | 11,449 | 11,635 | 8,526 |

All times are microseconds. The in-place-only tests reset the input by copying
it **outside** the timer, which affects cache state. The copy-only test repeatedly
copies the same buffers; it is not necessarily the incremental cost of a copy
in a transform. The total columns are separately timed, not sums of the other
columns. At 2^18 OTFFT's matched in-place time was 1.20-1.50x FFTW's across
the five pairs; at 2^20 it was 0.96-1.09x. FFTW's out-of-place plan was faster
than its in-place plan in all five 2^20 runs. Thus the original out-of-place
comparison cannot attribute the whole difference to either copying or FFT
arithmetic; buffer placement and FFTW's plan also matter.

For kernel profiling, `perf` was unavailable. A separate non-PIE build of the
harness sampled instruction addresses using `ITIMER_PROF` and resolved
executable symbols with `addr2line` and shared-library modules with `dladdr`.
Each profile ran for 25 seconds, repeatedly copying input and executing the
OTFFT forward transform. At 2^18, four DIF16 exponential `fwdcore` variants
accounted for 4,506 of 6,140 samples; at 2^20, six DIF8 exponential `fwdcore`
variants accounted for 4,351 of 6,154. The samples include the copy, runtime
and profiling overhead, and do not resolve individual operations inside a
kernel. Approximately 6% and 16%, respectively, landed in unresolved `libm`
code; 13% and 7% landed in unresolved `libc` code. The hot exponential kernels
compute twiddles using `expj`, and inspected hot compiled variants call
`sincos`, but the samples do not establish which unresolved library functions
were responsible. This suggests testing twiddle-generation cost, not assuming
it is the sole bottleneck.

These are single-machine, unpinned measurements with noticeable run-to-run
variation. They do not measure FFTW's kernel profile, hardware counters or
multithread scaling. Harness, per-run timings and sample counts:
`docs/benchmark-data/2026-12-02-intel-wsl-copy-profile/`.

FFTW source and twiddle-path follow-up
-------------------------------------

The installed Ubuntu package is FFTW 3.3.10; the following source inspection
used the matching upstream `fftw-3.3.10` tag, not the package's patched source.
In FFTW's [twiddle management](https://github.com/FFTW/fftw3/blob/fftw-3.3.10/kernel/twiddle.c)
and [direct twiddled solver](https://github.com/FFTW/fftw3/blob/fftw-3.3.10/dft/dftw-direct.c),
the relevant solver prepares reusable twiddles when a plan is awakened and
passes them to its codelet during execution. FFTW also has
[buffered direct solvers](https://github.com/FFTW/fftw3/blob/fftw-3.3.10/dft/direct.c)
and chooses decomposition based on the input and output problem; this does not
mean every FFTW plan uses the same twiddle or buffering strategy.

Separate plan captures from the installed package, using the same harness and
10-second planning limit as above, show different plans for the two buffer
arrangements. At 2^20 the captured in-place plan starts with a radix-1024
decomposition and a tiled in-place operation; the out-of-place plan starts with
radix 256 and a tiled out-of-place operation. These captures were made in new
planning runs, not recovered from the five timing runs. The difference is
consistent with placement affecting planning, but does not by itself identify
the cause of the timing difference.

The sampled OTFFT exponential kernels call `expj` inside their loop. For
example, in the radix-16 `fwdcore<64,4096>` the expression for a twiddle uses
the same value of `p` for 256 consecutive iterations; for radix-8
`fwdcore<256,4096>` it is the same for 512. The inspected GCC binary calls
`sincos` within the latter loop. Hoisting or reusing twiddles is therefore a
specific candidate, but it must preserve thread partitioning and numerical
accuracy, and its performance must be measured.

As a first test, `twiddle-paths.cpp` directly compared OTFFT's **existing**
table-based OpenMP kernels against its exponential kernels. It uses the same
radix as the WSL profile, one thread, the same buffers, input reset outside
the timed region, and validates each result against FFTW. Each run interleaved
the two paths and reports the median of 11 batches; five processes alternated
the length order. These are different kernel implementations, not a controlled
change of only twiddle generation.

| log2 N | Radix | Table (us) | Exponential (us) | Table / exponential, per round |
| ---: | ---: | ---: | ---: | --- |
| 18 | 16 | 2,778 | 2,021 | 1.31, 1.35, 1.37, 1.30, 1.34 |
| 20 | 8 | 13,861 | 15,277 | 0.87, 0.90, 0.89, 0.97, 0.91 |

The first two time columns are medians across the five run medians. Setup
of the table was outside the timed transform. Absolute times varied
substantially across runs, but the paired results show that switching wholesale
to the existing table kernel would regress radix-16 at 2^18 in this experiment;
the radix-8 result at 2^20 warrants further testing. This is compatible with
the earlier class-dependent exp-versus-table measurements, not evidence that
table lookup alone caused the difference. No dispatch or algorithm was changed.

Plan captures, harness and raw results:
`docs/benchmark-data/2026-12-02-intel-wsl-copy-profile/`.

Twiddle-reuse prototype on WSL2
------------------------------

On the same notebook, GCC 15.2 and AVX2, a scratch-only change cached the
scalar twiddle and previous `p` in each thread's invocation of the general
forward DIF8 and DIF16 exponential cores. The existing static OpenMP loop
distribution was preserved; `h == 1` still computes every twiddle. The
specialized `s == 1` cores and inverse cores were unchanged.

The original and modified forward kernels were compiled into the same
benchmark process with distinct namespaces and identical `-O3 -fopenmp
-mavx2 -mfma -frounding-math -fno-finite-math-only -fsignaling-nans` flags.
The benchmark resets input outside the timed transform, alternates the
versions each execution, and validates each against FFTW. Each run has 11
batches, with eight pairs per batch at 2^18 and four at 2^20. Each batch
ratio is candidate total time divided by baseline total time; the results
below are medians and ranges of the per-run median batch ratios, not ratios
of independently selected times.

| log2 N | Radix | Threads | Runs | Median candidate / baseline | Range |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 16 | 1 | 9 | 0.992 | 0.936-1.026 |
| 20 | 8 | 1 | 9 | 0.944 | 0.937-0.988 |
| 18 | 16 | 3 | 3 | 1.011 | 0.751-1.080 |
| 20 | 8 | 3 | 9 | 0.987 | 0.883-1.039 |
| 18 | 16 | 8 | 3 | 1.105 | 0.737-1.167 |
| 20 | 8 | 8 | 3 | 0.961 | 0.929-1.062 |

The 2^20 one-thread result suggests a modest benefit, but the 2^18 result
does not, and threaded results vary too much to establish an improvement.
These are direct kernel measurements, not FFTW speedups or end-to-end library
measurements; the inverse, other sizes, CPUs and compilers were not tested.
No CPU affinity or host isolation was used. The prototype was not added to
the library.

The wrapper, benchmark, scratch patch and raw results are in
`docs/benchmark-data/2026-12-02-intel-wsl-copy-profile/` as
`twiddle-reuse-wrapper.cpp`, `twiddle-reuse.cpp`, `twiddle-reuse.patch` and
`twiddle-reuse-results.csv`. Apply the patch with `git apply --unidiff-zero`
to a separate copy of the source tree; it is not part of the production build.

DIF8 table follow-up on WSL2
---------------------------

The existing DIF8 table and exponential OpenMP kernels were compared at
2^19, 2^20 and 2^21 on the same laptop with GCC 15.2 and AVX2. Both
unnormalized forward and inverse transforms were tested with one and eight
threads. The new `dif8-table-followup.cpp` calls each kernel directly and
compares it with FFTW 3.3.10, using a separate in-place `FFTW_MEASURE` plan
for each direction, the same thread count and a 10-second planning limit.
Every timed execution includes a copy from the same input into the in-place
work buffer. Both OTFFT outputs were checked against FFTW in each process.
The three paths are interleaved, with seven batches per direction per round
and five rounds per process. Each batch contains four executions of each path
at 2^19, three at 2^20 and two at 2^21.

The table below gives, for each process, the median of its five per-round
median batch ratios. The initial process covered all sizes; three fresh
processes repeated 2^19 and 2^20 at one thread and 2^20 at eight threads.
Smaller ratios mean the table path was faster.

| log2 N | Threads | Direction | Table / exponential, process medians |
| ---: | ---: | --- | --- |
| 19 | 1 | forward | 0.937, 0.967, 0.910, 0.936 |
| 19 | 1 | inverse | 0.922, 0.931, 0.905, 0.888 |
| 20 | 1 | forward | 0.925, 0.956, 0.906, 0.951 |
| 20 | 1 | inverse | 0.920, 0.909, 0.937, 0.929 |
| 21 | 1 | forward | 0.974 |
| 21 | 1 | inverse | 0.972 |
| 19 | 8 | forward | 0.983 |
| 19 | 8 | inverse | 0.979 |
| 20 | 8 | forward | 0.980, 1.004, 1.003, 1.084 |
| 20 | 8 | inverse | 1.022, 1.060, 1.048, 0.815 |
| 21 | 8 | forward | 0.917 |
| 21 | 8 | inverse | 1.065 |

At 2^20 and one thread, the process medians for table / FFTW in-place
were 1.011-1.044 forward and 0.952-0.990 inverse; exponential / FFTW was
1.050-1.124 and 1.016-1.071 respectively. At 2^19 they were 1.053-1.235
and 1.059-1.187 for the table path, versus 1.150-1.274 and 1.172-1.283
for exponential. These are matched in-place comparisons, not comparisons
to FFTW's potentially different out-of-place plan. The 2^21 FFTW plans
reached or nearly reached the planning limit, and the eight-thread runs
were particularly variable; neither supports a general ranking.

To check the actual library path as well, `dif8-public-compare.cpp` uses
the public `ComplexFFT` API with a small tuning file selecting AVX2 DIF8 at
2^20. It alternates OTFFT and in-place FFTW, includes the input copy for
both, and validates both directions against FFTW. Three processes per thread
count used fresh FFTW plans. Their median batch-ratio medians for
OTFFT / FFTW were 1.028-1.037 forward and 0.958-1.056 inverse at one
thread, and 1.686-1.834 and 1.656-1.675 at eight threads. Absolute
eight-thread times were much higher than in the earlier direct-kernel run;
the runs were not concurrent, so their times cannot be combined to infer a
public-API overhead or a table-versus-exponential result.

The table setup timer includes allocating and initializing N/8 complex
values: 1 MiB at 2^19, 2 MiB at 2^20 and 4 MiB at 2^21. In four
one-thread processes it ranged from 1.21-3.60 ms at 2^19 and 1.81-12.91 ms
at 2^20. At eight threads the 2^20 range was 18.44-31.49 ms; this is the
first OpenMP operation in the process and may include runtime startup, not
just incremental table cost. Setup is outside the repeated transform times.
The reuse count needed to amortize it therefore depends on the environment
and workload.

The repeated one-thread advantage at 2^19 and 2^20 is worth investigating,
but it does not establish a safe portable dispatch change: the 2^21 gain
was smaller, multithread results were unstable, and no other compiler or
CPU was tested. No library code or dispatch was changed. Raw results,
standalone harnesses and the local public-API tuning file are in
`docs/benchmark-data/2026-12-02-intel-wsl-copy-profile/` with the
`dif8-table-` and `dif8-public-` prefixes. The direct-kernel harness was
built with `-O3 -std=c++17 -fopenmp -mavx2 -mfma -frounding-math
-fno-finite-math-only -fsignaling-nans`, `BUILD_X64`, `USE_AVX2` and
`OTFFT_NAMESPACE=OTFFT_AVX2`, linking `fftw3_omp` and `fftw3`.

AVX-512 backend on the Ryzen 9 9950X
------------------------------------

First run of the AVX-512 backend (D32, roadmap R2.1) on a CPU that has AVX-512. Data:
`docs/benchmark-data/2026-11-26-ryzen9950x-linux/`.

| | |
|---|---|
| CPU | AMD Ryzen 9 9950X, 16 cores / 32 threads, AVX2, FMA, AVX512F/DQ/VL/BW and more |
| Software | Ubuntu 26.04, GCC 15.2, `-DOTFFT_WITH_AVX512=ON`, commit b45cfb0 |
| Program | `tools/avx512_quick.sh --full`, then an ad-hoc program (not in the repository) that plans the same length with `OPTIMIZED_FFT_AVX2` and `OPTIMIZED_FFT_AVX512` and times `fwd0`, one thread, pinned to one core, best of 8 interleaved rounds of 0.3 s |

Correctness: the AVX-512, backend and tuning tests pass (5 of 5 cases), and the whole suite passes (79 of 79 cases,
30,082,563 assertions).

Speed, one thread, complex FFT, microseconds, AVX-512 over AVX2 (`avx512-quick-result.txt`, a first single run):

| N | AVX2 | AVX-512 | ratio |
|---|---|---|---|
| 256 | 0.2 | 0.2 | 0.94 |
| 1,024 | 0.8 | 0.8 | 1.01 |
| 4,096 | 4.1 | 4.1 | 1.00 |
| 16,384 | 18.3 | 16.4 | 0.89 |
| 65,536 | 132.7 | 129.3 | 0.97 |
| 262,144 | 348.9 | 354.0 | 1.01 |
| 1,048,576 | 1244.0 | 1239.3 | 1.00 |
| 1,000 | 1.1 | 1.1 | 1.00 |
| 10,000 | 15.8 | 15.4 | 0.97 |
| 100,000 | 194.3 | 234.9 | 1.21 |

Repeated run (`avx512-vs-avx2-repeat.txt`, best of 8 rounds):

| N | AVX2 | AVX-512 | ratio |
|---|---|---|---|
| 100,000 | 222.8 | 186.8 | 0.84 |
| 99,999 (Bluestein) | 2870.2 | 2339.9 | 0.82 |
| 65,536 | 114.1 | 129.8 | 1.14 |
| 131,072 | 259.9 | 226.4 | 0.87 |
| 50,000 | 104.7 | 103.9 | 0.99 |
| 200,000 | 394.1 | 379.4 | 0.96 |

What this shows:

*   **The backend is correct on AVX-512 hardware and about as fast as AVX2.** It has no 512-bit kernels; it is the
    AVX2 code compiled with AVX-512 enabled, so no gain is expected. (**Corrected by D95:** the radix-8 and radix-16
    kernels use 512-bit vectors with AVX-512 enabled.)
*   **N = 100,000 is not reliably slower.** The first run gave 1.21; two later runs of a separate program gave
    0.97 and 0.84. The same length measured 194 to 235 us (AVX-512) and 187 to 224 us (AVX2) in different
    processes. Run to run the ratio of one length can move by 20% or more; this fits the placement effect of
    D31 (the buffers' addresses change with the process) but that was not checked.
*   **Within one process the numbers are stable** (rounds of one length differ by about 1%), so the spread of
    the ratios over lengths (0.82 to 1.14) is not timing noise inside a run. The cause was not traced.

Limits: one CPU, one compiler (GCC), one thread, forward complex FFT and Bluestein only; the real FFT, DCT, the
inverse and the OpenMP code were not timed; `otfft_bench` cannot select this backend yet, so there is no
comparison with FFTW; the repeated run used a program that is not in the repository. `AUTO` must not choose
the backend on this evidence (D32).

AVX-512 backend against AVX2 and FFTW
-------------------------------------

The measurement that the section "AVX-512 backend on the Ryzen 9 9950X" lacked: `otfft_bench` now has the library
`OTFFT-avx512` (built with `-DOTFFT_WITH_AVX512=ON`; skipped with a message on a CPU that cannot run it).
Data: `docs/benchmark-data/2026-11-26-ryzen9950x-linux/avx512-bench/` (`summary.txt` is the output of `summarize.py`).

| | |
|---|---|
| CPU | AMD Ryzen 9 9950X, `performance` governor, load average 1.0 to 2.8 at the start of each round (`load.txt`) |
| Software | Ubuntu 26.04, GCC 15.2, commit a21e79e plus the benchmark change, FFTW 3.3.10 (distribution package, `FFTW_MEASURE`) |
| One thread | `otfft_bench --kinds complex,real,dct --sizes pow2,smooth,prime --lib NAME --threads 1`, pinned to one core, `OTFFT-avx2`, `OTFFT-avx512` and `FFTW-measure` run one after the other, 3 rounds, median of the 3 medians |
| 16 threads | `--kinds complex --sizes pow2 --min-n 65536 --threads 16`, not pinned, 3 rounds, the same way |

One thread, 51 cases (complex, real, DCT; powers of two, smooth lengths, primes): time of AVX-512 over AVX2 has a
median of 0.97 and ranges from 0.77 to 1.06; AVX-512 is more than 2% faster in 33 cases and more than 2% slower in
2. The rounds of one case differ by 0 to 6% (one case, complex N = 100,000, by 18%). Sizes from 2^18 up and the
Bluestein length gain most:

| Case | AVX2 us | AVX-512 us | AVX-512 over AVX2 | FFTW us |
|---|---|---|---|---|
| complex 262,144 | 907 | 733 | 0.81 | 646 |
| complex 1,048,576 | 5,288 | 4,458 | 0.84 | 5,455 |
| complex 100,003 (prime) | 3,023 | 2,502 | 0.83 | 1,342 |
| real 1,048,576 | 2,402 | 1,937 | 0.81 | 1,719 |
| DCT 262,144 | 566 | 451 | 0.80 | 1,065 |
| complex 4,096 | 4.8 | 4.5 | 0.93 | 4.5 |
| complex 1,024 | 0.8 | 0.9 | 1.06 | 0.8 |

Against FFTW, one thread: OTFFT time over FFTW has a median of 1.00 for AVX-512 and 1.06 for AVX2 over all 51 cases.
The DCT is 0.2x to 0.7x of FFTW's time with both; the complex FFT is mostly 1.0x to 1.3x, 1.6x to 2.2x for the primes
10,007 and 100,003.

16 threads, complex, powers of two from 65,536: AVX-512 over AVX2 is 0.96 to 1.00, no difference. FFTW is 2.3x to 4.3x
faster than both (N = 65,536: 148 against 35 us; 262,144: 430 against 189; 1,048,576: 2,008 against 588; 4,194,304:
17,105 against 6,021).

What this shows:

*   **On one thread the AVX-512 backend is a little faster than AVX2, up to about 20% from N = 2^18, though it has no
    512-bit kernels.** The earlier ad-hoc timing (section "AVX-512 backend on the Ryzen 9 9950X": ratios from 0.82 to 1.14,
    unstable) was not pinned and used one round; with a pinned core and three rounds the ratios are steady. Why it is
    faster was not checked; one possibility is that the compiler uses the 32 vector registers of AVX-512VL and spills
    less, which would show most in the large passes.
*   **With 16 threads the gain disappears**: the time there is set by memory and the threading, not by the kernels.
*   **FFTW is far ahead with 16 threads** (2.3x to 4.3x), as in the comparison of 2026-11-26 with the AVX2 backend.

Limits: one CPU and one compiler (GCC); AVX-512 here is the 256-bit AVX2 code compiled with AVX-512VL (**corrected by
D95:** the radix-8 and radix-16 kernels use 512-bit vectors here too); whether the
gain survives other CPUs (Intel clocks down under 512-bit load, but no 512-bit instructions are used here) is
unknown; the 16-thread rounds were not pinned and the machine was not idle; the forward transform only. `AUTO` still
must not choose the backend (D32): a 3% median gain on one CPU is not enough, and a decision needs Intel hardware.


Two-phase FFT for several threads (R1.6, D35)
---------------------------------------------

Why FFTW is faster with many threads, and what OTFFT took from it. All on the Ryzen 9 9950X (16 cores, GCC 15.2,
Ubuntu 26.04), 2026-11-26. Data in `docs/benchmark-data/2026-11-26-ryzen9950x-linux/two-phase/`.

**What FFTW does.** `fftw_print_plan` (`prototype/fftw_plans.c`, FFTW 3.3.10, `FFTW_MEASURE`, 16 threads) shows the
same shape for every length from 65,536 to 4,194,304: a Cooley-Tukey step N = R x M with R = 16 for N = 65,536 and
R = 256 for N = 2^20 and 2^22. The R child transforms of size M run as a threaded loop; each thread does a whole child
FFT on its own, with its working set in the L2 cache (N/16 = 4,096 points, 64 KB, for N = 65,536). One twiddle and
butterfly pass over the columns follows, also split over the threads (small buffered strips, so the strided access
stays cache friendly). That is two parallel phases and about two sweeps over memory. On one thread the plans use
radix-32 and radix-64 codelets, so 3 passes for N = 4,096. The Ubuntu package uses plain AVX codelets (`t1fv_8_avx`),
not AVX2 or FMA ones, so the gap is not wider instructions.

**Where OTFFT lost.** (1) The OTFFT time in `otfft_bench` includes a copy of the input (13 us at 65,536, 339 us at
2^20, 3,077 us at 2^22; `copy_ns`, section "Method"). (2) The six-step code has about ten barrier-separated loops
and three explicit transposes. A barrier is cheap here (a parallel region 1.5 us, a barrier 0.6 us with 16 threads,
measured), so the cost is the extra passes over memory: at N = 4,194,304 one full read-and-write sweep of 64 MB takes
2.2 ms with 16 threads (61 GB/s, copying 64 MB to 64 MB); FFTW needed 6.0 ms (about 2.7 sweeps), OTFFT 14.5 ms without
the copy (about 6.6 sweeps). This is an estimate from the bandwidth; `perf` counters were not available
(`perf_event_paranoid` 4). (3) The threaded table (D25) was measured on the Ryzen 9 3900X and picks DIF4, which does
not use threads below 2^18, at 2^16 and 2^17: `ffttune --threads 16` on the 9950X finds SixStep fastest from 2^16.

**What was built.** The `TwoPhase` class (`src/otfft_twophase.h`, `src/otfft_algo_twophase.cpp`), algorithm number 8,
for 2^16 to 2^22: N = R x M with M between 512 and 2,048; a work item of phase 1 is a strip of C = 4, 8 or 16 children,
gathered into a tile of M x C values, transformed completely with the Stockham kernel of the DIF8 class (n = M, s = C),
and stored to `y[k*R + r]`; a work item of phase 2 is a strip of C columns: twiddle factors (two small tables, one
complex multiply per value), the kernel with n = R, s = C, and a store to `x[k + q*M]`. One parallel region, one
barrier. Tiles of at most 2^13 values per thread. The scale factor of `fwd`, `fwdu`, `invu` and `invn` is folded into
the twiddle table, so the kernels run unscaled. Shapes per length (log2 M, C): 2^16 (9, 16), 2^17 and 2^18 (9, 4),
2^19 (10, 4), 2^20 (10, 8), 2^21 (10, 4), 2^22 (11, 4).

**Prototype, 16 threads** (a scratch program, `prototype/twophase3.cpp`, which also holds the sweep of ten (M, C)
shapes; only the program was kept, not its printed output). Forward transform in microseconds per call, median of at
least 21 runs, best shape per length, rows of the work array padded by 8 values; "OTFFT now" is the library before
this change without the input copy; FFTW varies by 15% or more between runs, so it is a range:

| N | OTFFT now | Two-phase | FFTW |
| ---: | ---: | ---: | ---: |
| 65,536 | 134 | 64 | 31 |
| 131,072 | 264 | 141 | 73 to 106 |
| 262,144 | 361 | 247 | 158 to 200 |
| 524,288 | 1,041 | 521 | 281 |
| 1,048,576 | 1,464 | 793 | 586 to 617 |
| 2,097,152 | 4,872 | 2,752 | 1,623 to 1,815 |
| 4,194,304 | 14,915 | 7,282 | 6,114 to 7,301 |

An ablation (child FFT, column FFT or twiddle step switched off in turn) showed that 190 us of the 2.1 ms of phase 1
at N = 2,097,152 is compute; the rest is moving data, about twice the bandwidth bound. Huge pages made no difference.
Padding the rows of the work array gave 3% to 15% (not in the library: its work buffer has N values). The sweep of the
shapes moved the results by 10% to 15%; no shape wins everywhere. On one thread the prototype was 1.2x to 2.2x
slower than the existing code, so TwoPhase is a threaded algorithm only.

**In the library** (`otfft_bench --kinds complex --sizes pow2all --lib OTFFT-avx2 --threads T`, forward transform with
the input copy, median of 3 runs, one run at a time, the default table against a tuning file that gives TwoPhase to
2^16 to 2^22; `library/*.csv`, `library/force.txt`). Each cell is default time / TwoPhase time in microseconds
= the ratio (below 1: TwoPhase is faster):

| Threads | 2^16 | 2^17 | 2^18 | 2^19 | 2^20 | 2^21 | 2^22 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 149 / 188 = **1.26** | 328 / 387 = **1.18** | 1,015 / 795 = **0.78** | 2,141 / 1,576 = **0.74** | 4,946 / 3,537 = **0.72** | 14,339 / 11,888 = **0.83** | 33,373 / 26,306 = **0.79** |
| 3 | 147 / 141 = **0.96** | 324 / 282 = **0.87** | 704 / 559 = **0.79** | 1,504 / 1,100 = **0.73** | 3,476 / 2,557 = **0.74** | 11,622 / 8,635 = **0.74** | 26,716 / 19,238 = **0.72** |
| 4 | 147 / 131 = **0.89** | 326 / 359 = **1.10** | 547 / 426 = **0.78** | 1,169 / 966 = **0.83** | 2,758 / 2,193 = **0.79** | 10,221 / 7,504 = **0.73** | 23,743 / 17,214 = **0.73** |
| 6 | 145 / 119 = **0.82** | 326 / 262 = **0.81** | 387 / 367 = **0.95** | 846 / 867 = **1.02** | 2,020 / 1,644 = **0.81** | 8,899 / 5,981 = **0.67** | 21,942 / 14,139 = **0.64** |
| 8 | 151 / 114 = **0.76** | 325 / 217 = **0.67** | 481 / 403 = **0.84** | 912 / 766 = **0.84** | 2,001 / 1,464 = **0.73** | 8,369 / 6,121 = **0.73** | 20,634 / 14,054 = **0.68** |
| 12 | 144 / 102 = **0.71** | 326 / 180 = **0.55** | 412 / 355 = **0.86** | 1,115 / 683 = **0.61** | 1,995 / 1,235 = **0.62** | 7,162 / 4,672 = **0.65** | 18,431 / 11,064 = **0.60** |
| 16 | 144 / 120 = **0.83** | 326 / 191 = **0.59** | 443 / 357 = **0.81** | 1,219 / 730 = **0.60** | 2,045 / 1,466 = **0.72** | 6,020 / 4,693 = **0.78** | 17,723 / 11,473 = **0.65** |

*   **From 2^20, TwoPhase needs 0.60 to 0.83 of the time with every thread count from 2 to 16.**
*   **At 2^18 and 2^19 it wins with 2 or more threads (0.60 to 0.95), with one tie: 1.02 at 2^19 with 6 threads.**
*   **At 2^16 and 2^17 it wins from 8 threads (0.55 to 0.83) and loses with 2 threads (1.26, 1.18) and at 2^17 with
    4 threads (1.10).**

The built-in table follows this (`selectAlgorithm` in `src/otfft_algo.cpp`): with the AVX2 and AVX-512 backends and
more than one thread, TwoPhase from 2^18 to 2^22 and, with 8 or more threads, also at 2^16 and 2^17. A tuning file
overrides it.

Limits: **one CPU and one compiler.** The default rule comes from the AVX2 backend on the 9950X only; the SSE2 and AVX
backends keep the old table (TwoPhase is available there through a tuning file and passes the tests, its speed there
was not measured). The AVX-512 backend gets the AVX2 rule without a measurement. The Ryzen 9 3900X, the Intel notebook
and CPUs with a different cache layout were not measured; the rule may be wrong there (`ffttune` finds the right
choice on a machine). Only the forward complex transform with the input copy was timed in the library; the inverse,
the real FFT and the DCT (which use the complex transform with N/2) were tested for results, not timed. With 16
threads FFTW is still faster at most lengths (prototype: 1.0x to 2.1x of FFTW's time; the library was not compared with FFTW again after this change). Each thread holds
two tiles of up to 2^13 complex values (256 KB) allocated with the plan, and `ffttune --threads T` is the way to
check the choice for T threads. The benchmark runs of the SSE2 and AVX backends were interrupted (the machine was
needed for builds).


Input handling, FFTW planning limit and wisdom (D37)
----------------------------------------------------

The first run of the harness of D37, which treats the input of every library the same way, plans FFTW without
a time limit and clears its wisdom before each plan. Measured on 2026-11-30 on the Ryzen 9 3900X of "Setup"
(Linux 7.0, GCC 15.2.0, Release, `schedutil` governor), OTFFT at `4188cd4` with the built-in algorithm tables.
FFTW is the Ubuntu package 3.3.10, which has **SSE2 and AVX code but no AVX2 and no FMA**; OTFFT uses both. The
tables of "Results" above were made with a self-built FFTW with AVX2, so do not compare them with these
directly. `otfft_bench --threads 1` and `--threads 12`, one run each (11 samples per case). The desktop was left
idle; its programs used a median of 0.8 and at most 1.4 of the 24 CPUs in the samples taken once a minute
(`load.txt`).

**Noise.** `OTFFT` (automatic backend) and `OTFFT-avx2` run the same code on this CPU and are timed separately
(51 cases per mode and thread count). They differ by a median of 1% to 2%, and 90% of the cases by less than 5%.
Single cases differ by up to 20% with 1 thread (complex 256, `fresh`) and 69% with 12 threads (complex 16,
`fresh`).

**Reading the tables.** Each cell is OTFFT's time over the time of the faster of `FFTW-measure` and
`FFTW-estimate`, **fresh / resident**; below 1.00 OTFFT is faster. The `fresh` times include the copy in both
libraries, which pulls the ratio towards 1 (`tables-no-copy.md` has the speeds with the copy taken off).

**Powers of two**

| N | Complex, 1 thr | Complex, 12 thr | Real, 1 thr | Real, 12 thr | DCT, 1 thr | DCT, 12 thr |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.70 / 0.76 | 1.22 / 0.77 | 1.10 / 1.10 | 1.11 / 1.10 | 0.78 / 0.71 | 0.79 / 0.71 |
| 64 | 0.90 / 0.88 | 0.53 / 0.65 | 0.90 / 0.95 | 0.80 / 0.93 | 0.60 / 0.61 | 0.61 / 0.60 |
| 256 | 1.07 / 1.06 | 0.06 / 0.06 | 1.12 / 1.13 | 0.71 / 0.71 | 0.49 / 0.48 | 0.06 / 0.06 |
| 1,024 | 1.03 / 1.08 | 0.21 / 0.19 | 1.19 / 1.22 | 0.32 / 0.32 | 0.53 / 0.52 | 0.18 / 0.18 |
| 4,096 | 0.99 / 0.99 | 0.28 / 0.52 | 1.17 / 1.19 | 0.37 / 0.63 | 0.52 / 0.51 | 0.31 / 0.29 |
| 16,384 | 0.74 / 0.71 | 0.38 / 0.97 | 1.11 / 1.14 | 0.58 / 1.15 | 0.45 / 0.44 | 0.44 / 0.42 |
| 65,536 | 0.75 / 0.73 | 0.92 / 1.99 | 0.91 / 0.97 | 0.72 / 1.64 | 0.39 / 0.39 | 0.50 / 0.48 |
| 262,144 | 1.06 / 1.13 | 0.72 / 1.06 | 1.11 / 1.15 | 1.69 / 3.95 | 0.50 / 0.46 | 1.08 / 0.96 |
| 1,048,576 | 1.17 / 1.23 | 0.91 / 0.80 | 1.59 / 1.65 | 1.05 / 1.58 | 0.90 / 0.92 | 0.92 / 0.88 |
| 4,194,304 | 1.45 / 1.45 | 0.74 / 0.73 | 1.78 / 1.85 | 1.34 / 1.46 | 0.77 / 0.78 | 0.72 / 0.67 |

**Smooth lengths**

| N | Complex, 1 thr | Complex, 12 thr | Real, 1 thr | Real, 12 thr | DCT, 1 thr | DCT, 12 thr |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 480 | 1.19 / 1.32 | 0.14 / 0.16 | 1.58 / 1.63 | 0.19 / 0.18 | 0.62 / 0.61 | 0.12 / 0.11 |
| 1,000 | 1.23 / 1.30 | 0.22 / 0.29 | 1.31 / 1.32 | 0.24 / 0.28 | 0.58 / 0.58 | 0.15 / 0.15 |
| 3,000 | 1.30 / 1.29 | 0.41 / 0.65 | 1.34 / 1.36 | 0.37 / 0.55 | 0.59 / 0.57 | 0.32 / 0.31 |
| 10,080 | 1.14 / 1.14 | 0.56 / 1.13 | 1.29 / 1.34 | 0.67 / 1.20 | 0.53 / 0.52 | 0.48 / 0.47 |
| 100,000 | 1.04 / 1.05 | 0.96 / 2.55 | 1.22 / 1.25 | 0.92 / 1.66 | 0.48 / 0.48 | 0.61 / 0.62 |
| 1,000,000 | 1.29 / 1.41 | 1.89 / 2.62 | 1.67 / 1.68 | 1.98 / 2.92 | 0.92 / 0.96 | 1.50 / 1.54 |

**Prime lengths, complex FFT** (both libraries use another algorithm than for smooth lengths)

| N | 1 thread | 12 threads |
| ---: | ---: | ---: |
| 1,009 | 0.93 / 0.93 | 0.40 / 0.40 |
| 10,007 | 1.81 / 1.84 | 1.89 / 1.92 |
| 100,003 | 2.43 / 2.48 | 1.40 / 1.41 |

With 12 threads FFTW is slower than with one thread at small N (it is told to use 12 threads at every length),
so ratios far below 1.00 there (up to about N = 4,096) say little about a caller who uses one thread for them.

What this shows:

*   **One thread, powers of two.** Complex: OTFFT is faster than or level with FFTW up to N = 65,536 (0.70 to
    1.08) and 1.06x to 1.49x slower from 262,144, 1.45x at 4,194,304 (the old table showed OTFFT ahead there).
    The built-in table is not the best one for this CPU from 2^17 (see "Algorithm selection baseline"); this run
    did not use a tuning file.
*   **One thread, other complex lengths.** 1.04x to 1.41x slower for the six smooth lengths, 1.8x to 2.5x for the
    primes 10,007 and 100,003 (0.93x at 1,009).
*   **One thread, real FFT.** 1.1x to 1.2x slower for most powers of two up to 262,144 and **1.6x to 1.85x at
    1,048,576 and 4,194,304**; 1.2x to 1.6x for the smooth lengths up to 100,000 and about 1.7x at 1,000,000.
    The old harness showed 1.0x to 1.1x at 1,048,576; its FFTW plan there was limited by time (see below).
*   **One thread, DCT.** OTFFT is faster at every length that was run (0.39 to 0.96).
*   **12 threads, complex powers of two.** The input mode decides the result at 65,536 and 262,144: `fresh` 0.92
    and 0.72, `resident` 1.99 and 1.06. From 1,048,576 OTFFT is ahead in both (0.73 to 0.91).
*   **Why the modes differ.** Time with a fresh input (copy taken off) over the resident time, 12 threads: FFTW
    3.0x at 65,536 and 262,144 and 1.3x at 1,048,576; OTFFT 1.4x, 1.9x and 1.4x. So a write of the input by one
    thread costs both libraries more than the copy itself, and at the two smaller lengths FFTW more. The cause (the
    data moving between the caches of the cores) was not measured in this run.
*   **12 threads, where OTFFT is behind in both modes:** complex 1,000,000 (1.9x and 2.6x), real 262,144 (1.7x and
    4.0x), 1,000,000 (2.0x and 2.9x) and 4,194,304 (about 1.4x), DCT 1,000,000 (1.5x), primes 10,007 and 100,003.
*   **OTFFT's real FFT hardly gains from a resident input** at 65,536 and 262,144 (`fresh` over `resident`: 1.00
    and 1.01; FFTW: 2.3x). A likely reason, **not tested**: `RFFT::fwd0` copies the input into its work array on
    one thread before the half-length FFT, so that FFT always gets data written by one thread.
*   **The planning limit.** The same five cases planned by a small program (`planning-limit.c`, one thread, median
    of 21 runs, output in `planning-limit.txt`), run time without a limit and with the old 10 s limit:

| Case | No limit | 10 s limit |
| --- | ---: | ---: |
| Real, 2^20 | 4.98 ms | 7.47 ms |
| Real, 1,000,000 | 4.42 ms | 5.54 ms |
| Real, 2^22 | 24.96 ms | 36.64 ms |
| Complex, 2^22 | 55.66 ms | 80.93 ms |
| DCT, 2^22 | 74.06 ms | 258.67 ms |

Not measured: a tuning file, the SSE2 and AVX backends on their own (they are in the CSV files, not discussed),
`roundtrip` and `pow2all`, an FFTW with AVX2, other CPUs, and a repeat of the full run.

Raw results: `docs/benchmark-data/2026-11-30-ryzen3900x-linux/input-handling/` (`bench-t1.csv` and
`bench-t12.csv` with their logs, `tables.md`, `tables-no-copy.md`, `load.txt`, `planning-limit.c` and `.txt`).

Real FFT: TwoPhase for the inner FFT from 2^18 only (D38)
---------------------------------------------------------

Ryzen 9 3900X, Linux, GCC 15.2.0, Release, `schedutil`, OTFFT-avx2, 2026-12-04. `otfft_bench --kinds
complex,real,dct --sizes pow2all --min-n 32768 --threads T --input fresh,resident --lib OTFFT-avx2`, the binary of
master (d795d02) and the binary with D38 alternating, 3 rounds each, medians of the 3 medians.

**Thread sweep, library before D38** (one run, us, fresh / resident; the inner FFT of the real FFT of N has N/2 points
and gets TwoPhase from 8 threads at N/2 = 2^16 and 2^17):

| Case | 2 thr | 4 thr | 6 thr | 8 thr | 12 thr |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complex 65,536 | 223 / 202 | 208 / 181 | 206 / 187 | 334 / 233 | 333 / 241 |
| Complex 131,072 | 463 / 416 | 438 / 392 | 459 / 410 | 546 / 337 | 526 / 342 |
| Real 131,072 | 287 / 267 | 292 / 267 | 295 / 274 | 460 / 444 | 526 / 505 |
| Real 262,144 | 642 / 625 | 654 / 579 | 659 / 573 | 817 / 764 | 914 / 868 |

**In the library, D38 over before** (fresh / resident):

| Case | 12 threads | 8 threads |
| --- | ---: | ---: |
| Real 131,072 | 0.56 / 0.55 (528 -> 296 us / 496 -> 274 us) | 0.61 / 0.59 |
| Real 262,144 | 0.79 / 0.74 (839 -> 661 us / 794 -> 586 us) | 0.75 / 0.71 |
| DCT 131,072 | 0.62 / 0.58 | 0.65 / 0.63 |
| DCT 262,144 | 0.91 / 0.81 | 0.93 / 0.89 |
| Real, DCT 2^15, 2^16, 2^19, 2^20 (code unchanged) | 0.97 to 1.01 | 0.96 to 1.10, on their own 1.00 to 1.02 |
| Complex 2^15 to 2^20 (code unchanged) | 1.00 to 1.17 | 0.97 to 1.06 |

The complex cases did not change in code; the largest moves (2^20 with 12 threads, 1.16 and 1.17) are bimodal in
both binaries (3.2 ms or 3.7 ms per run). Real 2^19 and 2^20 with 8 threads, run on their own in 3 rounds: 1.00 to 1.02.

**Before the change, a tuning file** (`avx2 threaded 16 DIF4`, `avx2 threaded 17 DIF4`, 12 threads, 3 rounds) showed
the same for the real FFT and the DCT and, for the complex FFT: 2^16 0.61 / 0.83, 2^17 0.84 / **1.12**. So the change
is for the real FFT only.

**Against FFTW** (12 threads, FFTW-measure from the 2026-12-03 baseline run of the same build): real 262,144
661 / 586 us against 729 / 312 us, 0.91x fresh and 1.88x resident (was 1.35x and 3.06x).

What is not measured: 1 to 6 threads (the code path is the same there by construction), other CPUs, the inverse
transform, the SSE2 and AVX backends (they never choose TwoPhase).

Raw results: `docs/benchmark-data/2026-12-04-ryzen3900x-linux/real-inner-twophase/` (`sweep-t*.csv`, `lib-base-*`,
`lib-d38-*`, `iso8-*`, the tuning-file runs `tw-*` with `dif4.txt`, `base-real-t12-*` with FFTW, `compare.py`, and `plan.c`, which prints FFTW's
plan).
TwoPhase shape at 2^16 (D39)
----------------------------

Ryzen 9 3900X, Linux, GCC 15.2.0, Release, `schedutil`, OTFFT-avx2, 2026-12-04. Shapes (log2 M, C) compiled into
separate `otfft_bench` binaries; `--kinds complex --sizes pow2all --min-n 65536 --max-run-ms 2 --input
fresh,resident`, 3 rounds with the binaries in turn, medians of the 3 medians, time over the shape before (9, 16).

**Shape sweep, 2^16** (fresh / resident; all results within 5e-16 of the reference):

| Shape | 8 threads | 12 threads | 16 threads |
| --- | ---: | ---: | ---: |
| (9, 4) | 0.87 / 0.83 | 0.84 / 0.83 | 0.79 / 0.81 |
| **(8, 4)** | **0.80 / 0.60** | **0.84 / 0.63** | **0.80 / 0.54** |
| (8, 8) | 0.81 / 0.65 | 0.81 / 0.68 | |
| (7, 4) | 0.84 / 0.77 | 0.88 / 0.85 | 0.85 / 0.80 |
| (7, 8) | 0.84 / 0.79 | 0.89 / 0.84 | 0.83 / 0.82 |
| (10, 4) | 0.90 / 0.86 | 0.92 / 0.93 | |

**Shape sweep, 2^17** (before: (9, 4)): (10, 4) 0.96 / 0.98 with 8 threads, 0.92 to 0.96 / 0.90 to 0.93 with 12,
**1.10 / 1.03** with 16; (11, 4), (10, 8), (9, 8) and (8, 8) 0.98 to 1.29. Not changed.

**In the library** (`master` against D39, `--kinds complex,real,dct --sizes pow2all --min-n 32768 --max-run-ms 5`,
3 alternating rounds, new over old, fresh / resident):

| Case | 12 threads | 8 threads |
| --- | ---: | ---: |
| Complex 65,536 | 0.75 / 0.56 (342 -> 258 us / 239 -> 135 us) | 0.82 / 0.59 |
| Real 131,072 (inner FFT 2^16) | 0.72 / 0.70 | 0.92 / 0.92 |
| DCT 131,072 | 0.86 / 0.76 | 0.92 / 0.94 |
| Unchanged lengths, same run | 0.76 to 1.05 | 0.95 to 1.06 |
| Unchanged lengths, run on their own (8 threads, 2^18 to 2^20) | | 0.91 to 1.07 |

Against FFTW-measure (12 threads, 2026-12-03 run of the same build): complex 65,536 resident 135 against 107 us
(1.26x, was 2.2x), fresh 258 against 306 us (0.84x).

Not measured: other CPUs, 2 to 6 threads (TwoPhase gets 2^16 from 8 threads only), the inverse transform.

Raw results: `docs/benchmark-data/2026-12-04-ryzen3900x-linux/twophase-shape-2p16/` (`sh-*`: first sweep, variants
v0 = (9,16)/(9,4), v1 = (9,4)/(10,4), v2 = (8,8)/(8,4), v3 = (8,4)/(9,8), v4 = (10,4)/(8,8) for 2^16/2^17; `sh2-*`:
second sweep with v5 = (7,4)/(11,4), v6 = (7,8)/(10,8), v8 = (8,4)/(10,4); `d39-*`: library; `iso39-*`: unchanged
lengths on their own; `compare.py`).
TwoPhaseMixed for lengths that are not a power of two (D40)
-----------------------------------------------------------

Ryzen 9 3900X, Linux, GCC 15.2.0, Release, `schedutil`, OTFFT-avx2, 2026-12-04.

**Before:** the real FFT of 1,000,000 took the same time with 1 and 12 threads (resident 6,538 and 6,301 us; its
complex FFT of 500,000 is below the mixed radix threshold 2^19, D30); the complex FFT of 1,000,000 gained 1.9x with
12 threads (15.4 to 8.2 ms).

**Prototype** (scratchpad program `tpmix.cpp`, public API: per-thread plans of `createComplexFFT(M)` and `(R)`, the
input copied by one thread before each call, blocks of 25 calls, median), time over the library's complex FFT:

| N (R x M) | 2 thr | 4 thr | 12 thr |
| --- | ---: | ---: | ---: |
| 100,000 (400 x 250) | 1.10 | 1.09 | 0.85 |
| 200,000 (400 x 500) | 1.94 | 1.11 | 0.67 |
| 250,000 (500 x 500) | 1.40 | 0.80 | 0.45 |
| 300,000 (500 x 600) | 1.56 | 0.88 | 0.59 |
| 400,000 (625 x 640) | 1.20 | 0.73 | 0.49 |
| 500,000 (500 x 1,000) | 0.85 | 0.54 | 0.33 |
| 1,000,000 (1,000 x 1,000) | 0.74 | 0.45 | 0.23 |

At 12 threads, 10,080 (96 x 105) was 1.1x and 3,000 (60 x 50) 2.0x. 500,000 as 1,000 x 500 was 8% faster than as
500 x 1,000, and as 250 x 2,000 35% slower.

**In the library** (`otfft_bench --kinds complex,real,dct --sizes smooth --threads T --input fresh,resident --lib
OTFFT-avx2`, master and D40 alternating, 3 rounds, medians; new over old, fresh / resident):

| Case | 12 threads | 4 threads | 2 threads |
| --- | ---: | ---: | ---: |
| Complex 1,000,000 | 0.32 / 0.17 (9,662 -> 3,109 us / 8,335 -> 1,429 us) | 0.48 / 0.34 | 0.73 / 0.62 |
| Real 1,000,000 | 0.69 / 0.66 (7,332 -> 5,076 us / 5,765 -> 3,829 us) | 0.79 / 0.77 | 0.92 / 1.00 |
| DCT 1,000,000 | 0.79 / 0.78 | 0.87 / 0.84 | 1.01 / 1.02 |
| 480 to 100,000 (code unchanged) | 0.98 to 1.03 | 0.98 to 1.00 | 0.96 to 1.01 |

**Against FFTW-measure** (12 threads, same build, one run): complex 1,000,000 3,136 / 1,429 us against 4,709 / 2,979
us, **0.67x / 0.48x**; real 1,000,000 1.32x / 1.93x; DCT 1,000,000 1.11x / 1.15x.

Not measured: other CPUs, the SSE2 and AVX backends, lengths between the benchmark's smooth lengths in the library,
the inverse transform.

Raw results: `docs/benchmark-data/2026-12-04-ryzen3900x-linux/twophase-mixed/` (`d40-base-*`, `d40-new-*`,
`d40-fftw-t12.csv`, `sm-t1.csv` and `sm-t12.csv` (1 against 12 threads before), the prototype `tpmix.cpp`,
Bluestein: the kernel's spectrum made in setup (D41)
----------------------------------------------------

Ryzen 9 3900X, Linux, GCC 15.2.0, Release, `schedutil`, OTFFT-avx2, 2026-12-04. `otfft_bench --kinds complex --sizes
prime --threads T --input fresh,resident --lib OTFFT-avx2`, master and D41 alternating, 3 rounds, medians, new over old
(fresh / resident), and the D41 build against FFTW-measure (one run):

| N | 1 thread | 12 threads | vs FFTW, 1 thread | vs FFTW, 12 threads |
| ---: | ---: | ---: | ---: | ---: |
| 1,009 | 0.60 / 0.59 (18.0 -> 10.7 us) | 0.59 / 0.58 | 0.57 / 0.56 | 0.19 / 0.19 |
| 10,007 | 0.64 / 0.63 (385 -> 246 us) | 0.63 / 0.62 | 0.61 / 0.62 | 1.00 / 1.00 |
| 100,003 | 0.58 / 0.61 (6,347 -> 3,648 us) | 0.62 / 0.61 | 1.31 / 1.42 | 1.05 / 0.98 |

A note on the evaluation: with one thread `otfft_bench` also runs the reference (PocketFFT) and writes it to the same
CSV; a script that keys the rows by kind, length and input without the library takes the PocketFFT row. The scripts
in this data folder filter by library.

Raw results: `docs/benchmark-data/2026-12-04-ryzen3900x-linux/bluestein-precompute/` (`d41-base-*`, `d41-new-*`,
`d41-fftw-t1.csv`, `d41-fftw-t12.csv`, `blu.cpp` (direct timing of `createComplexFFT` with 1 and 12 threads),
`compare.py`, `ratio.py`).

Bluestein: a smooth padded length (D42)
---------------------------------------

Ryzen 9 3900X, Linux, GCC 15.2.0, Release, `schedutil`, OTFFT-avx2, 2026-12-04.

**FFT of candidate padded lengths** (scratch program `lpad.cpp`, `createComplexFFT(L)->fwd0`, median of 100 calls, us):

| L | 1 thr | 2 thr | 4 thr | 12 thr |
| ---: | ---: | ---: | ---: | ---: |
| 65,536 = 2^16 | 188 | 198 | 197 | 225 |
| 40,960 = 2^13 5 | 138 | 135 | 135 | 133 |
| 131,072 = 2^17 | 522 | 431 | 423 | 452 |
| 81,920 = 2^14 5 | 278 | 275 | 267 | 273 |
| 262,144 = 2^18 | 1,573 | 1,284 | 811 | 645 |
| 204,800 = 2^13 25 | 819 | 821 | 829 | 773 |
| 163,840 = 2^15 5 | 589 | 587 | 569 | 557 |
| 524,288 = 2^19 | 4,418 | 2,922 | 1,792 | 1,503 |
| 409,600 = 2^14 25 | 2,192 | 2,189 | 2,146 | 2,144 |

Other forms with one thread, ns per value: 2^a 3 3.0 to 3.6, 2^a 9 3.0 to 3.4, 2^a 15 3.3 to 3.8, 2^a 27 3.2 to 3.8,
2^a 45 3.3 to 3.6, 2^12 7^2 3.8, 2^2 3^4 5^4 4.5.

**In the library** (`otfft_bench --kinds complex --sizes prime --threads T --input fresh,resident --lib OTFFT-avx2`,
D41 and D42 alternating, 3 rounds, medians, D42 over D41, fresh / resident):

| N | L (1 thr / 12 thr) | 1 thread | 4 threads | 12 threads |
| ---: | --- | ---: | ---: | ---: |
| 1,009 | 2,048 / 2,048 | 1.01 / 1.02 | 1.01 / 1.00 | 1.01 / 1.01 |
| 10,007 | 20,480 / 20,480 | 0.64 / 0.67 (242 -> 155 us) | 0.64 / 0.63 | 0.63 / 0.63 |
| 100,003 | 204,800 / 262,144 | 0.57 / 0.56 (3,589 -> 2,058 us) | 1.04 / 1.05 | 0.97 / 1.01 |

100,003 with 4 threads (the same length in both), 4 rounds on its own: 0.998 / 0.995.

**Against FFTW-measure** (from the D41 run of the same machine): 1 thread 0.57x (1,009), 0.39x (10,007), 0.72x
(100,003); 12 threads 0.19x, 0.62x, 1.05x / 0.98x.

Raw results: `docs/benchmark-data/2026-12-04-ryzen3900x-linux/bluestein-smooth-length/` (`d42-base-*` = D41,
`d42-new-*`, `d42i-*` (100,003 with 4 threads on its own), `lpad.cpp`, `compare.py`, `ratio.py`).
TwoPhase with one thread (D43)
------------------------------

Ryzen 9 3900X, Linux, GCC 15.2.0, Release, `schedutil`, OTFFT-avx2, 1 thread, 2026-12-04.

**All algorithms through a tuning file** (`otfft_bench --kinds complex --sizes pow2all --min-n 131072 --threads 1
--tuning tuning-<A>.txt`, one run each, time over DIF8's, fresh / resident):

| N | DIF8 (us) | TwoPhase | SixStep | DIF16 |
| ---: | ---: | ---: | ---: | ---: |
| 2^17 | 543 / 501 | 1.82 / 1.89 | 1.45 / 1.50 | 1.39 / 1.47 |
| 2^18 | 1,624 / 1,554 | 1.29 / 1.25 | 1.68 / 1.64 | 1.28 / 1.21 |
| 2^19 | 5,051 / 4,380 | 1.17 / 1.15 | 1.56 / 1.67 | 1.03 / 1.01 |
| 2^20 | 15,583 / 14,385 | **0.81 / 0.79** | 1.15 / 1.14 | 1.02 / 1.01 |
| 2^21 | 33,141 / 30,247 | **0.83 / 0.81** | 0.81 / 0.80 | 1.27 / 1.30 |
| 2^22 | 78,768 / 74,116 | **0.68 / 0.66** | 0.91 / 0.90 | 1.08 / 1.08 |

The table chose DIF8 at 2^20 and 2^21 and DIF16 at 2^22 (TwoPhase: 0.63 / 0.61 of DIF16 there). The files list
2^17 to 2^22 only (TwoPhase exists up to 2^22).

**In the library** (master against D43, alternating, 2 rounds, medians, `OTFFT-avx2` rows, D43 over master,
fresh / resident; FFTW-measure with 1 thread from one run):

| Kind | N | master (us) | D43 / master | OTFFT / FFTW before | after |
| --- | ---: | ---: | ---: | ---: | ---: |
| complex | 2^18 | 1,705 / 1,549 | 0.95 / 0.97 (same code) | 1.03 / 1.08 | 0.98 / 1.04 |
| complex | 2^19 | 5,278 / 4,572 | 0.96 / 0.98 (same code) | 0.77 / 0.83 | 0.74 / 0.81 |
| complex | 2^20 | 16,159 / 14,858 | **0.77 / 0.75** | 1.10 / 1.15 | **0.85 / 0.86** |
| complex | 2^21 | 34,185 / 31,888 | **0.79 / 0.76** | 1.21 / 1.24 | **0.95 / 0.94** |
| complex | 2^22 | 82,526 / 79,115 | **0.69 / 0.65** | 1.41 / 1.49 | **0.97 / 0.97** |
| complex | 2^23 | 167,133 / 158,339 | 1.00 / 1.01 | 1.34 / 1.43 | 1.35 / 1.43 |
| complex | 2^24 | 317,848 / 304,478 | 0.99 / 0.96 | 1.26 / 1.32 | 1.25 / 1.27 |
| real | 2^18 to 2^20 | | 0.97 to 1.01 | | |
| real | 2^21 | 22,416 / 20,735 | **0.81 / 0.80** | | |
| real | 2^22 | 47,505 / 44,589 | **0.82 / 0.81** | | |
| real | 2^23 | 104,137 / 98,566 | **0.79 / 0.78** | | |
| real | 2^24 | 211,770 / 205,336 | 1.01 / 0.98 | | |
| dct | 2^18 to 2^20 | | 0.98 to 1.06 | | |
| dct | 2^21 | 28,160 / 26,798 | **0.84 / 0.84** | | |
| dct | 2^22 | 60,801 / 58,056 | **0.86 / 0.86** | | |
| dct | 2^23 | 129,436 / 123,613 | **0.89 / 0.90** | | |
| dct | 2^24 | 254,559 / 243,998 | 1.00 / 0.99 | | |

The DCT of 2^18 (1.06 fresh, same code) on its own, 3 alternating rounds: 1.056, 1.002, 1.007 fresh; 0.989, 0.976,
1.013 resident.

FFTW's one-thread plans (`fftw-plans-t1.txt`): 2^20 `dft-ct-dit/128` with `dftw-genericbuf/64-128-8192` over a
tiled transposition (`dft-indirect-before`) and 128 sub-transforms of 8,192; 2^22 the same with radix 512.

Raw results: `docs/benchmark-data/2026-12-04-ryzen3900x-linux/twophase-serial/` (`algo-*.csv` with `tuning-*.txt`,
`ab_base_*`, `ab_d43_*`, `dct_*`, `fftw.csv`, `fftw-plan.c`, `fftw-plans-t1.txt`, `cmp.py`). The `ab_*` files also
hold the SSE2, AVX and PocketFFT rows: filter by library.
Real FFT: the split writes the mirrored half (D44)
--------------------------------------------------

Ryzen 9 3900X, Linux, GCC 15.2.0, Release, `schedutil`, OTFFT-avx2, 2026-12-04.

**Phases of the real FFT of 2^22 with 12 threads** (scratch program `phases2.cpp`, the steps of `RFFT::fwd0` rebuilt
on the public API, blocks of 50 calls, medians, us; the library row is the first D44 version):

| Variant | Total | Copy | Inner FFT | Split | Mirror |
| --- | ---: | ---: | ---: | ---: | ---: |
| library | 16,623 | | | | |
| parallel split, then parallel mirror (as master) | 18,555 | 3,406 | 7,665 | 4,544 | 2,969 |
| split and mirror in one parallel loop | 16,110 | 3,704 | 7,704 | 4,725 | 0 |

With 1 thread: 38,015 against 35,336 us. At 2^17 to 2^19 with 12 threads the merged loop is fastest on all threads
(317, 506, 866 us) and the library's one-thread version was slow (526, 819, 2,077 us).

**In the library** (`otfft_bench --kinds real,dct --sizes pow2all,smooth --input fresh,resident --lib OTFFT-avx2`,
master and D44 alternating, 2 rounds, medians, D44 over master, fresh / resident):

| Kind | N | 12 threads | 4 threads | 2 threads | 1 thread |
| --- | ---: | ---: | ---: | ---: | ---: |
| real | 32,768 | 0.97 / 0.97 | 0.95 / 0.96 | 0.96 / 0.96 | 0.96 / 0.96 |
| real | 131,072 | **0.74 / 0.73** | 0.96 / 0.96 | 0.96 / 0.96 | 0.99 / 1.02 |
| real | 262,144 | **0.80 / 0.78** | 0.96 / 0.95 | 0.95 / 0.95 | 0.98 / 0.99 |
| real | 524,288 | **0.69 / 0.74** | **0.76 / 0.80** | 0.88 / 0.93 | 1.00 / 0.97 |
| real | 1,000,000 | 0.93 / 0.92 | 0.95 / 0.95 (alone, 3 rounds) | 0.95 / 0.93 | 0.96 / 0.94 |
| real | 2^20 | **0.85 / 0.81** | **0.81 / 0.81** | 0.97 / 0.94 | 0.93 / 0.92 (alone, 3 rounds) |
| real | 2^21 | **0.83 / 0.81** | **0.85 / 0.82** | 0.91 / 0.90 | 0.93 / 0.93 |
| real | 2^22 | **0.88 / 0.87** | **0.87 / 0.85** | 0.91 / 0.90 | 0.93 / 0.94 |
| real | 2^24 | 0.92 / 0.90 | 0.92 / 0.91 | 0.94 / 0.94 (alone, 3 rounds) | 0.94 / 0.94 |
| dct | 131,072 | **0.83 / 0.84** | 0.94 / 0.94 | 0.98 / 0.96 | 1.02 / 0.99 |
| dct | 262,144 | **0.85 / 0.85** | 0.97 / 0.97 | 0.97 / 0.97 | 0.93 / 0.90 |
| dct | 524,288 | **0.89 / 0.86** | **0.88 / 0.87** | 0.98 / 0.97 (alone, 3 rounds) | 1.00 / 1.00 |
| dct | 2^20 | **0.85 / 0.85** | 0.91 / 0.87 | 1.02 / 1.01 | 0.99 / 0.97 |
| dct | 2^22 | 0.94 / 0.94 | 0.86 / 0.86 | 0.95 / 0.95 | 0.95 / 0.94 |

The 1-thread column is from the first D44 version, whose code is the same with one thread. Below 32,768 (1 and 12
threads, first version) real and DCT need 0.91 to 1.00 of the time.

**Against FFTW, real FFT, 12 threads** (FFTW-measure, one run, OTFFT medians from above, fresh / resident):

| N | master | D44 |
| ---: | ---: | ---: |
| 131,072 | 1.52 / 3.54 | 1.13 / 2.60 |
| 262,144 | 1.08 / 2.64 | 0.86 / 2.06 |
| 524,288 | 1.07 / 2.27 | 0.74 / 1.69 |
| 1,000,000 | 1.93 / 3.34 | 1.80 / 3.07 |
| 2^20 | 1.04 / 1.68 | 0.88 / 1.37 |
| 2^21 | 1.07 / 1.15 | 0.89 / 0.92 |
| 2^22 | 1.16 / 1.22 | **1.02 / 1.06** |
| 2^23 | 1.16 / 1.25 | 1.03 / 1.06 |
| 2^24 | 1.60 / 1.71 | 1.46 / 1.53 |

These are master's numbers without D38 and D40 (other branches), which change 2^18 and 1,000,000.

Raw results: `docs/benchmark-data/2026-12-04-ryzen3900x-linux/rfft-fused-mirror/` (`ab_*`: first version, 1 and 12
threads; `b_*`: final, 2, 4 and 12 threads; `c1`-`c4`: single cases rerun; `fftw_real_t12.csv`; `phases2.cpp`;
`cmp9.py`).

Real FFT: TwoPhase reads the input directly (D45)
-------------------------------------------------

Ryzen 9 3900X, Linux, GCC 15.2.0, Release, `schedutil`, OTFFT-avx2, 2026-12-04. `otfft_bench --kinds real,dct
--sizes pow2all --min-n 131072 --input fresh,resident --lib OTFFT-avx2`, D44 and D45 alternating, 2 rounds, medians,
D45 over D44, fresh / resident. Below 2^20 the code is the same as D44 (those cells show the noise).

| Kind | N | 12 threads | 4 threads | 2 threads | 1 thread |
| --- | ---: | ---: | ---: | ---: | ---: |
| real | 2^19 | 0.99 / 1.04 | 0.91 / 0.99 | 1.06 / 0.98 | 1.02 / 1.02 |
| real | 2^20 | **0.82 / 0.62** | **0.86 / 0.71** | **0.83 / 0.78** | 1.01 / 0.99 |
| real | 2^21 | **0.83 / 0.70** | **0.85 / 0.78** | 0.92 / 0.88 | 1.01 / 1.01 |
| real | 2^22 | **0.86 / 0.85** | **0.87 / 0.83** | 0.91 / 0.88 | 1.01 / 1.01 |
| real | 2^23 | **0.90 / 0.87** | **0.87 / 0.85** | 0.90 / 0.89 | 1.00 / 1.00 |
| real | 2^24 | 0.98 / 0.98 | 1.03 / 1.03 | 1.01 / 1.01 | 1.00 / 1.00 |
| dct | 2^19 | 0.95 / 0.95 | 0.99 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| dct | 2^20 | **0.72 / 0.66** | **0.86 / 0.84** | **0.89 / 0.87** | 0.98 / 0.99 |
| dct | 2^21 | 0.91 / 0.91 | 0.96 / 0.96 | 0.96 / 0.95 | 1.01 / 1.01 |
| dct | 2^22 | **0.86 / 0.86** | 0.90 / 0.89 | 0.89 / 0.88 | 1.00 / 1.00 |
| dct | 2^23 | **0.86 / 0.85** | 0.88 / 0.88 | 0.89 / 0.88 | 1.01 / 1.01 |
| dct | 2^24 | 1.02 / 1.02 | 1.00 / 1.01 | 0.95 / 0.97 | 0.99 / 0.99 |

The first version read the input directly at every length and used `memcpy` for the fallback (files `a_*`): with 12
threads real 2^17 to 2^19 fresh 1.05 to 1.08 (resident 0.66 to 0.75) and DCT 2^17 to 2^19 1.08 to 1.22; real and DCT
2^24 with 2 threads 1.08 to 1.09.

Against FFTW-measure, real, 12 threads (FFTW from the D44 run, `rfft-fused-mirror/fftw_real_t12.csv`): 2^20 0.78 /
0.87, 2^21 0.78 / 0.69, 2^22 0.94 / 0.92, 2^23 0.94 / 0.95 (D44: 0.88 / 1.37, 0.89 / 0.92, 1.02 / 1.06, 1.03 / 1.06).

Raw results: `docs/benchmark-data/2026-12-04-ryzen3900x-linux/rfft-direct-input/` (`a_*` first version, `b_*` final;
`base` is D44; `cmp9.py`).
TwoPhase for 2^23 and 2^24 (D46)
--------------------------------

Ryzen 9 3900X, Linux, GCC 15.2.0, Release, `schedutil`, OTFFT-avx2, 2026-12-04.

**Forced through a tuning file** (`avx2 serial|threaded 23|24 TwoPhase`, one run each, time over the built-in choice:
SixStep with threads, DIF16 with one thread; fresh / resident):

| Threads | N | built-in (us) | M = 2^11 | M = 2^12 |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 2^23 | 86,422 / 77,251 | 0.49 / 0.41 | 0.49 / 0.42 |
| 12 | 2^24 | 196,630 / 177,290 | 0.47 / 0.40 | 0.47 / 0.40 |
| 4 | 2^23 | 87,355 / 82,067 | 0.56 / 0.47 | 0.57 / 0.48 |
| 4 | 2^24 | 192,718 / 174,110 | 0.54 / 0.48 | 0.56 / 0.50 |
| 1 | 2^23 | 164,406 / 154,714 | 0.74 / 0.73 | 0.76 / 0.72 |
| 1 | 2^24 | 335,821 / 305,266 | 0.77 / 0.81 | 0.76 / 0.75 |

**In the library** (master against D46, alternating, 2 rounds, medians, D46 over master, fresh / resident):

| Kind | N | 12 threads | 4 threads | 2 threads |
| --- | ---: | ---: | ---: | ---: |
| complex | 2^22 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.99 |
| complex | 2^23 | **0.53 / 0.46** | **0.56 / 0.50** | **0.63 / 0.59** |
| complex | 2^24 | **0.43 / 0.37** | **0.54 / 0.48** | **0.68 / 0.65** |
| real | 2^22 | 0.93 / 0.92 | 0.99 / 1.00 | 1.00 / 1.01 (alone, 3 rounds) |
| real | 2^23 | 0.97 / 0.98 | 0.99 / 1.00 | 1.00 / 0.99 (alone, 3 rounds) |
| real | 2^24 | **0.66 / 0.63** | **0.70 / 0.68** | **0.79 / 0.79** |
| dct | 2^22 | 0.97 / 0.98 | 0.97 / 0.97 | 0.91 / 0.90 (alone, 3 rounds) |
| dct | 2^23 | 0.98 / 0.97 | 0.95 / 0.95 | 1.01 / 1.00 |
| dct | 2^24 | **0.91 / 0.89** | **0.88 / 0.87** | **0.84 / 0.83** |

Real and DCT 2^22 with 2 threads (same code) first showed 1.05 to 1.09; on their own, 3 rounds, 0.90 to 1.01.

**Against FFTW-measure, complex, 12 threads** (one FFTW run): 2^23 master 1.36 / 1.46, D46 **0.72 / 0.67**; 2^24 master
1.59 / 1.74, D46 **0.69 / 0.64**.

Raw results: `docs/benchmark-data/2026-12-04-ryzen3900x-linux/twophase-2p24/` (`def_*`, `s11_11_*`, `s12_12_*` with
`tp.txt`; `a_*` library A/B; `c_*` rerun; `fftw_c_t12.csv`).

Real FFT: threaded split for TwoPhaseMixed (D47)
------------------------------------------------

Ryzen 9 3900X, Linux, GCC 15.2.0, Release, `schedutil`, OTFFT-avx2, 2026-12-04. Base: the local integration branch
(D38 to D46 merged). `otfft_bench --kinds real,dct --sizes smooth --min-n 100000 --input fresh,resident
--lib OTFFT-avx2`, alternating, 3 rounds, medians, D47 over base, fresh / resident:

| Kind | N | 12 threads | 4 threads | 2 threads |
| --- | ---: | ---: | ---: | ---: |
| real | 100,000 | 1.00 / 1.00 | 1.01 / 1.01 | 0.99 / 0.98 |
| real | 1,000,000 | **0.58 / 0.59** | **0.68 / 0.68** | **0.83 / 0.81** |
| dct | 100,000 | 0.97 / 0.97 | 1.00 / 1.01 | 0.99 / 0.98 |
| dct | 1,000,000 | **0.83 / 0.74** | **0.85 / 0.83** | **0.92 / 0.91** |

Against FFTW-measure with 12 threads (FFTW from the integration run): real 1,000,000 1.43 / 2.06 -> **0.84 / 1.20**,
DCT 1,000,000 1.26 / 1.56 -> **1.05 / 1.16**.

Raw results: `docs/benchmark-data/2026-12-04-ryzen3900x-linux/rfft-split-mixed/`.

TwoPhaseMixed reads the real input directly (D48)
-------------------------------------------------

Ryzen 9 3900X, Linux, GCC 15.2.0, Release, `schedutil`, OTFFT-avx2, 2026-12-04. Base: D47. `otfft_bench --kinds
real,dct --sizes smooth --min-n 100000 --input fresh,resident --lib OTFFT-avx2`, alternating, 3 rounds, medians, D48
over base, fresh / resident:

| Kind | N | 12 threads | 4 threads | 2 threads |
| --- | ---: | ---: | ---: | ---: |
| real | 100,000 | 1.03 / 1.00 | 1.01 / 1.00 | 0.96 / 0.97 |
| real | 1,000,000 | **0.87 / 0.64** | **0.87 / 0.68** | **0.89 / 0.78** |
| dct | 100,000 | 1.03 / 1.02 | 1.00 / 1.01 | 1.00 / 1.01 |
| dct | 1,000,000 | **0.90 / 0.88** | **0.90 / 0.87** | **0.92 / 0.92** |

The 100,000 lengths run the same code as before (their inner FFT is not TwoPhaseMixed). Against FFTW-measure with
12 threads (FFTW from the integration run): real 1,000,000 0.87 / 1.22 -> **0.76 / 0.78**, DCT 1,000,000
1.06 / 1.10 -> **0.95 / 0.96**.

Raw results: `docs/benchmark-data/2026-12-04-ryzen3900x-linux/mixed-direct-input/`.

TwoPhaseMixed from 100,000 with 8 or more threads (D49)
-------------------------------------------------------

Ryzen 9 3900X, Linux, GCC 15.2.0, Release, `schedutil`, OTFFT-avx2, 2026-12-04. One binary (D48 plus a scratch
environment switch for the rule), so both variants run the same code apart from the rule. `otfft_bench --kinds
complex --sizes smooth,prime --min-n 100000 --input fresh,resident --lib OTFFT-avx2`, alternating, 3 rounds,
medians, new rule over old, fresh / resident:

| Kind | N | 8 threads | 12 threads |
| --- | ---: | ---: | ---: |
| complex | 100,000 | 0.97 / **0.75** | 0.95 / **0.71** |
| complex | 100,003 (alone) | 0.99 / 1.00 | |
| complex | 1,000,000 | 0.99 / 0.99 | 0.98 / 0.98 |
| real | 100,000 | 1.01 / 1.01 | 1.00 / 1.01 |
| dct | 100,000 | 1.00 / 1.00 | 1.00 / 1.00 |

Lengths the bench does not have, scratch program on the public API (fresh: input rewritten by one thread before each
call; resident: input already in the cache), 3 rounds, medians:

| Kind | N | 8 threads | 12 threads |
| --- | ---: | ---: | ---: |
| complex | 150,000 | **0.65 / 0.65** | **0.65 / 0.65** |
| complex | 200,000 | **0.63 / 0.64** | **0.68 / 0.66** |
| real | 150,000 (inner 75,000, unchanged) | 0.99 / 1.01 | 1.04 / 1.03 |
| real | 200,000 | **0.83 / 0.69** | **0.86 / 0.72** |

Rejected bounds (same method): 100,000 with 4 threads, complex 100,000 1.27 / 1.04; 50,000 (real and DCT of 100,000
get it too) real 1.13 / 0.75 and DCT 1.35 / 1.37 with 12 threads, 1.33 / 0.94 and 1.52 / 1.53 with 4.

Against FFTW-measure with 12 threads (FFTW from the integration run): complex 100,000 0.83 / 2.44 -> **0.82 / 1.8**.

Raw results: `docs/benchmark-data/2026-12-04-ryzen3900x-linux/twophasemixed-100k/` (`a_*`: bounds 100,000 and 50,000
with 4 and 12 threads; `b_*`, `c_*`: 8 and 12 threads; `p_*`: 100,003 alone; `t200.txt`: 150,000 and 200,000).

Real FFT by decimation in time with one thread (D50)
----------------------------------------------------

Ryzen 9 3900X, Linux, GCC 15.2.0, Release, `schedutil`, OTFFT-avx2, 2026-12-07. Master (`b039176`) and the branch
built the same way in scratch directories. The branch binary had a wider A/B rule (one thread, 2^19 to 2^24, N a
multiple of 32), narrowed afterwards to 2^20 to 2^22. `otfft_bench --kinds real,dct --sizes pow2all,smooth --min-n
262144 --input fresh,resident --lib OTFFT-avx2 --threads 1`, alternating, 3 rounds, medians, new over master, fresh /
resident:

| N | real | dct |
| ---: | ---: | ---: |
| 262,144 (not selected) | 1.00 / 0.99 | 1.01 / 1.02 |
| 524,288 (rejected) | 1.26 / 1.21 | 1.16 / 1.19 |
| 1,000,000 (rejected) | 1.16 / 1.28 | 1.08 / 1.08 |
| 2^20 | **0.83 / 0.77** | **0.87 / 0.87** |
| 2^21 | **0.87 / 0.88** | **0.91 / 0.91** |
| 2^22 | **0.84 / 0.84** | **0.91 / 0.91** |
| 2^23 (rejected) | 1.03 / 1.05 | 0.85 / 0.84 |
| 2^24 (rejected) | 1.13 / 1.13 | 0.76 / 0.74 |

Against FFTW-measure with one thread (FFTW measured once with the branch binary), OTFFT / FFTW, master -> D50:

| N | real | dct |
| ---: | ---: | ---: |
| 2^20 | 1.51 / 1.56 -> **1.25 / 1.21** | 0.87 / 0.86 -> 0.75 / 0.74 |
| 2^21 | 1.32 / 1.35 -> **1.15 / 1.18** | 0.78 / 0.77 -> 0.72 / 0.70 |
| 2^22 | 1.41 / 1.44 -> **1.19 / 1.21** | 0.61 / 0.60 -> 0.56 / 0.55 |

The several-thread variant (2^15 to 2^19, rejected) is in `docs/perf-loop.md`, iteration 21.

Raw results: `docs/benchmark-data/2026-12-04-ryzen3900x-linux/real-dit-serial/` (`s50-base-*`, `s50-new-*`: the
A/B rounds; `s50-fftw-t1.csv`: FFTW).

### Second CPU: Core Ultra 7 268V (Lunar Lake)

Measured 2026-12-08 on a notebook on mains power: 4 performance cores and 4 low-power efficiency cores, no SMT,
12 MiB L3. Windows 11, power plan "Ultimate Performance". Master before D50 (`a75c0c5`) against master with D50
(`6f6828a`), the same `otfft_bench` arguments as above, alternating, 3 rounds, medians, new over master, fresh /
resident. Two builds:

*   **WSL:** WSL 2 (Ubuntu), GCC 15.2.0, Release, FFTW 3.3.10. Pinned with `taskset` inside the virtual machine
    only; noisier (single rounds up to 17% off the median).
*   **Windows:** MSVC 19.44, Release, without FFTW. Pinned to one performance core (by its Windows CPU-set efficiency
    class) at high priority.

Lengths outside 2^20 to 2^22 run the same code in both binaries; their spread (0.92 to 1.08) is the noise floor.

| N | real, WSL | real, Windows | dct, WSL | dct, Windows |
| ---: | ---: | ---: | ---: | ---: |
| 262,144 | 0.99 / 0.94 | 0.95 / 0.96 | 0.98 / 0.98 | 0.93 / 0.92 |
| 524,288 | 1.00 / 1.00 | 0.99 / 1.00 | 1.01 / 1.01 | 0.95 / 0.93 |
| 1,000,000 | 1.00 / 1.08 | 0.97 / 0.99 | 1.08 / 0.92 | 0.98 / 0.98 |
| 2^20 | 0.95 / 0.98 | 1.04 / 1.04 | 0.97 / 1.07 | 1.02 / 1.02 |
| 2^21 | **0.85 / 0.83** | **0.86 / 0.86** | 0.95 / 0.93 | **0.89 / 0.88** |
| 2^22 | **0.76 / 0.66** | **0.69 / 0.67** | **0.85 / 0.84** | **0.90 / 0.88** |
| 2^23 | 1.00 / 0.98 | 0.97 / 0.97 | 1.02 / 1.01 | 0.96 / 0.97 |
| 2^24 | 1.02 / 1.02 | 1.01 / 1.00 | 1.01 / 0.97 | 0.96 / 0.99 |

Against FFTW-measure (WSL, FFTW measured once with the D50 binary), OTFFT / FFTW, master -> D50:

| N | real | dct |
| ---: | ---: | ---: |
| 2^20 | 1.45 / 1.50 -> 1.46 / 1.50 | 0.86 / 0.80 -> 0.84 / 0.85 |
| 2^21 | 1.44 / 1.27 -> **1.22 / 1.14** | 0.95 / 0.91 -> 0.90 / 0.85 |
| 2^22 | 1.69 / 1.83 -> **1.28 / 1.22** | 0.81 / 0.84 -> 0.69 / 0.69 |

D50 holds at 2^21 and 2^22 (12 to 34% faster on both builds). At 2^20 it gains nothing on this CPU: neutral with
GCC, 4% slower with MSVC, against 17 to 23% faster on the Ryzen 9 3900X. The rule stays as it is (see D50, "Revisit
when").

Raw results: `docs/benchmark-data/2026-12-08-coreultra7-268v/` (`wsl/`, `windows/`: `base-r*`, `new-r*` the A/B
rounds, `summary.txt` the medians and spread, `machine.txt` the machine; `wsl/fftw.csv`: FFTW).

Scattered and contiguous physical memory (D51)
----------------------------------------------

**Corrected by D53:** the cause is L2 cache-set conflicts, not the TLB, and contiguous pages are a bad case for
TwoPhase; see "Physical page layout: the cause and a random state (D53)". The measurements below stand.

Ryzen 9 3900X, Linux, GCC 15.2.0, Release, `schedutil`, master `712a68c` with the new options, 2026-12-08, after a day
of use (`--contiguous` used up 4.8 to 5.1 GiB of small free blocks). `otfft_bench --kinds complex,real,dct --sizes
pow2all,smooth --min-n 262144 --input fresh,resident --threads T --lib L`, once with `--contiguous` and once with
`--fragment 8`; with one thread pinned (`taskset -c 2`), also OTFFT with a tuning file that selects DIF16 at 2^22 to
2^24 (`dif16.txt`). One run per case; one-thread runs differ by up to 40% between runs of the same code below 2^22.

One thread, resident, ms, OTFFT / FFTW (ratio):

| N | contiguous | scattered | slower when scattered: OTFFT / FFTW | DIF16 / TwoPhase: contiguous / scattered |
| --- | ---: | ---: | ---: | ---: |
| complex 2^21 | 55 / 28 (1.97) | 101 / 30 (3.42) | 1.84 / 1.06 | (same code) |
| complex 2^22 | 87 / 71 (1.22) | 174 / 76 (2.27) | 1.99 / 1.07 | 0.89 / 0.45 |
| complex 2^23 | 245 / 140 (1.74) | 502 / 118 (4.26) | 2.05 / 0.84 | 0.66 / 0.32 |
| complex 2^24 | 672 / 287 (2.34) | 1,313 / 256 (5.13) | 1.95 / 0.89 | 0.70 / 0.28 |
| real 2^23 | 132 / 65 (2.03) | 269 / 65 (4.14) | 2.04 / 1.00 | 0.85 / 0.42 |
| real 2^24 | 415 / 146 (2.85) | 543 / 140 (3.89) | 1.31 / 0.96 | 0.56 / 0.35 |
| DCT 2^23 | 193 / 154 (1.25) | 198 / 151 (1.31) | 1.03 / 0.98 | 0.81 / 0.58 |
| DCT 2^24 | 391 / 316 (1.24) | 490 / 313 (1.56) | 1.25 / 0.99 | 0.94 / 0.47 |

12 threads, resident, OTFFT / FFTW, and how much slower each library is with scattered memory:

| N | contiguous | scattered | slower when scattered: OTFFT / FFTW |
| --- | ---: | ---: | ---: |
| complex 2^21 | 0.78 | 0.98 | 1.39 / 1.10 |
| complex 2^22 | 0.86 | 1.14 | 1.56 / 1.18 |
| complex 2^23 | 0.77 | 0.90 | 1.45 / 1.25 |
| complex 2^24 | 0.67 | 1.11 | 1.37 / 0.82 |
| real 2^22 | 0.83 | 0.77 | 1.21 / 1.31 |
| real 2^24 | 0.83 | 0.98 | 1.08 / 0.91 |
| DCT 2^22 | 0.56 | 0.61 | 1.13 / 1.05 |
| DCT 2^24 | 0.47 | 0.67 | 1.08 / 0.76 |

FFTW hardly depends on the memory state (0.76 to 1.31, mostly within the noise). OTFFT's TwoPhase does: with one thread
it takes about twice as long from 2^21 on scattered memory, with 12 threads 1.3 to 1.6 times (each core has its own
TLB). With one thread DIF16 is faster than TwoPhase at 2^23 and 2^24 in both states.

Raw results: `docs/benchmark-data/2026-12-08-ryzen3900x-linux/memory-state/` (`contiguous-*`, `fragment-*`: `t1` /
`t12` threads; `*-dif16.*`: OTFFT with `dif16.txt`; the `.log` files hold the environment lines).

DIF16 with one thread at 2^23 and 2^24 (D52)
--------------------------------------------

**Revisited by D53:** both states below are bad for TwoPhase. With pages in random order TwoPhase is faster at 2^23
and 2^24 (DIF16 needs 1.41 to 1.46 times its time); D52 is kept for now, see D53.

Ryzen 9 3900X, Linux, GCC 15.2.0, Release, `schedutil`, 2026-12-08. Base: the D51 branch (`37ea791`, algorithms as
master); new: DIF16 with one thread at 2^23 and 2^24. `otfft_bench --threads 1 --input fresh,resident --kinds
complex,real,dct --sizes pow2all --min-n 2097152 --lib OTFFT-avx2`, pinned to one core, once with `--contiguous` and
once with `--fragment 8`, base and new alternating, 3 rounds, medians, new over base, fresh / resident:

| N | contiguous | scattered |
| --- | ---: | ---: |
| complex 2^21, 2^22 (unchanged) | 1.00 to 1.01 | 0.98 to 0.99 |
| complex 2^23 | **0.67 / 0.65** | **0.34 / 0.33** |
| complex 2^24 | **0.69 / 0.68** | **0.27 / 0.26** |
| real 2^21 to 2^23 (unchanged) | 0.97 to 1.06 | 0.97 to 1.00 |
| real 2^24 (inner 2^23) | **0.56 / 0.55** | **0.34 / 0.33** |
| DCT 2^21 to 2^23 (unchanged) | 0.99 to 1.01 | 0.97 to 1.00 |
| DCT 2^24 | 1.01 / 1.01 | **0.52 / 0.51** |

Base times with scattered memory: complex 2^24 1,267 ms, real 2^24 564 ms; with DIF16 about 330 and 186 ms (FFTW in
the D51 grid: 256 and 140 ms). The real FFT of 2^23 runs the same code in both binaries (1.05 / 1.06 contiguous in all
three rounds, 0.97 / 0.98 scattered).

Raw results: `docs/benchmark-data/2026-12-08-ryzen3900x-linux/serial-dif16/` (`contiguous-*`, `fragment-*`;
`base`, `new`, rounds `r1` to `r3`).

Physical page layout: the cause and a random state (D53)
---------------------------------------------------------

Ryzen 9 3900X, Linux, GCC 15.2.0, Release, `schedutil`, 2026-12-08, right after a reboot (then one build). Master
`1b632e1` with `--scatter`. `otfft_bench --input fresh,resident --kinds complex,real,dct --sizes pow2all --min-n
1048576 --lib OTFFT-avx2 --threads T`, one thread pinned (`taskset -c 2`), in four states, two rounds each: no option,
`--contiguous`, `--fragment 8` (every other page given back), `--scatter 8` (a random half given back).

**Counters**, complex 2^22, one thread (TwoPhase), per transform, from a test program that prepares the free memory
the same way (`counters/layout-driver.cpp`):

| state | time | cycles | TLB misses | L2 misses |
| --- | ---: | ---: | ---: | ---: |
| none (fresh machine) | 51 ms | 224 M | 3.2 M | 4.5 M |
| random half (`--scatter`) | 58 ms | 258 M | 3.2 M | 5.7 M |
| contiguous (`--contiguous`) | 100 to 104 ms | 456 M | 3.2 M | 8.9 M |
| every other page (`--fragment`) | 187 to 195 ms | 839 M | 3.2 M | 14.5 M |

**One thread**, resident, ms, rounds 1 / 2:

| N | none | contiguous | every other | random |
| --- | ---: | ---: | ---: | ---: |
| complex 2^20 | 11.7 / 11.5 | 14.3 / 14.4 | 16.8 / 18.3 | 11.9 / 11.7 |
| complex 2^21 | 26.0 / 25.1 | 78.2 / 78.5 | 97.1 / 110.4 | 25.3 / 25.0 |
| complex 2^22 | 50.2 / 51.4 | 107.9 / 107.2 | 158.6 / 173.5 | 48.1 / 48.1 |
| complex 2^23 (DIF16) | 153.3 / 153.6 | 157.8 / 163.5 | 154.5 / 154.7 | 153.6 / 153.1 |
| complex 2^24 (DIF16) | 336.2 / 325.0 | 466.1 / 464.6 | 326.7 / 327.7 | 318.3 / 316.1 |
| real 2^23 (inner 2^22) | 61.2 / 60.3 | 126.1 / 124.8 | 245.8 / 250.0 | 59.9 / 59.3 |
| real 2^24 (inner 2^23, DIF16) | 187.6 / 187.5 | 233.6 / 232.4 | 183.7 / 190.7 | 188.5 / 188.8 |
| DCT 2^23 | 94.4 / 88.0 | 192.7 / 191.7 | 290.4 / 280.1 | 88.3 / 87.7 |
| DCT 2^24 | 288.0 / 240.5 | 393.2 / 393.1 | 260.2 / 237.2 | 234.9 / 234.7 |

**12 threads**, resident, ms, rounds 1 / 2:

| N | none | contiguous | every other | random |
| --- | ---: | ---: | ---: | ---: |
| complex 2^20 | 1.5 / 1.5 | 2.4 / 2.4 | 3.1 / 3.4 | 1.5 / 1.6 |
| complex 2^22 | 14.9 / 15.5 | 19.9 / 19.8 | 22.5 / 50.9 | 15.6 / 15.4 |
| complex 2^24 | 61.6 / 67.0 | 96.4 / 94.1 | 139.0 / 362.4 | 61.8 / 69.2 |
| real 2^22 | 10.9 / 11.3 | 14.6 / 11.5 | 16.0 / 17.5 | 11.0 / 11.7 |
| real 2^24 | 53.5 / 56.0 | 70.1 / 70.7 | 79.1 / 121.2 | 55.8 / 55.8 |
| DCT 2^24 | 110.6 / 115.2 | 124.5 / 126.7 | 134.8 / 181.4 | 117.2 / 111.4 |

**D52 revisited:** TwoPhase forced at 2^23 and 2^24 with one thread (`twophase-23-24.txt`), DIF16 / TwoPhase (median of
2 rounds, resident): no option complex 2^23 1.43, 2^24 1.41, real 2^24 1.23; random complex 2^23 1.44, 2^24 1.41, real
2^24 1.46, DCT 2^24 1.27. In the contiguous and every-other states DIF16 needs 0.26 to 0.69 of TwoPhase's time (D52).

**Against FFTW**, random pages, one thread, complex, resident (FFTW-measure with `--scatter 8`): 2^20 0.99, 2^21 0.98,
2^22 0.92, 2^23 1.43, 2^24 1.39 (the last two DIF16).

Without an option and with random pages the times agree; contiguous memory makes TwoPhase 1.2 to 3.1 times slower
with one thread and 1.3 to 1.6 times with 12, every other page more. DIF16 depends little on the state. The L2 misses,
not the TLB misses, follow the time.

Raw results: `docs/benchmark-data/2026-12-08-ryzen3900x-linux/page-layout/` (`STATE-tT-rR.csv`; `*-twophase-*`: with
`twophase-23-24.txt`; `scatter-t1-fftw.csv`; `counters/`: the counter runs and their test program).

A/A run of the A/B harness (D55)
--------------------------------

Before `benchmarks/ab.py` decides anything, one binary against itself: how far apart do two identical variants come
out, and how many processes are needed? Master `46979b6`, Ryzen 9 3900X, Linux, GCC 15.2.0, a freshly started machine
(26 minutes up), 2026-12-09. `ab.py --variant a=otfft_bench --variant b=otfft_bench --processes 20 --states
none,scatter,contiguous --pin 2 --max-load 2.5 -- --kinds complex --sizes pow2all --min-n 2097152 --lib OTFFT-avx2
--threads 1 --input resident`: 120 processes, 29 to 35 s each, 60 minutes.

OTFFT (AVX2), one thread, resident; median ms of 20 processes (slowest / fastest process), ratio b / a with its 95%
bootstrap interval:

| state | N | a | b | ratio | interval | verdict |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| none | 2^21 | 23.77 (1.05) | 23.78 (1.04) | 1.000 | 0.997 - 1.009 | same |
| none | 2^22 | 52.65 (1.16) | 53.50 (1.64) | 1.016 | 0.966 - 1.052 | unclear |
| none | 2^23 | 153.03 (1.01) | 153.28 (1.01) | 1.002 | 0.998 - 1.004 | same |
| none | 2^24 | 445.36 (1.41) | 440.09 (1.45) | 0.988 | 0.844 - 1.126 | unclear |
| scatter | 2^21 | 23.73 (1.01) | 23.74 (1.02) | 1.000 | 0.996 - 1.004 | same |
| scatter | 2^22 | 51.09 (1.02) | 51.20 (1.03) | 1.002 | 1.000 - 1.004 | same |
| scatter | 2^23 | 154.06 (1.01) | 154.28 (1.01) | 1.001 | 0.996 - 1.004 | same |
| scatter | 2^24 | 318.72 (1.03) | 318.24 (1.01) | 0.998 | 0.998 - 1.001 | same |
| contiguous | 2^21 | 60.30 (1.41) | 60.39 (1.39) | 1.001 | 0.998 - 1.005 | same |
| contiguous | 2^22 | 94.86 (1.15) | 94.89 (1.10) | 1.000 | 0.999 - 1.002 | same |
| contiguous | 2^23 | 160.29 (1.04) | 160.21 (1.05) | 1.000 | 0.992 - 1.011 | same |
| contiguous | 2^24 | 468.86 (1.55) | 471.06 (1.39) | 1.005 | 0.995 - 1.011 | same |

PocketFFT, in the same processes, came out "same" in all 12 rows (spreads 1.01 to 1.06).

Without an option the machine drifted during the run: 2^24 took either about 330 or about 455 ms (TwoPhase is not
used there, D52; DIF16 still depends on the layout at this size), more often 330 in the later rounds, after the
scatter and contiguous processes had mixed the free memory; 2^22 was slower in the first rounds. Both variants
drifted alike, so the ratios stayed near 1, but the intervals are wide. With `--scatter` and `--contiguous` 20
processes per variant give intervals of +-1% or better: decide there, and read `none` as a check. The spread of up to
3x in iteration 27 (`docs/perf-loop.md`) came from a machine after a day of fragmenting runs; it was not seen here.

Raw results: `docs/benchmark-data/2026-12-09-ryzen3900x-linux/aa-run/` (one CSV and log per process, `runs.csv`,
`summary.md` and `summary.csv` for all libraries, `progress.txt`, `command.txt`).

TwoPhase with strips of 16 for one thread (D56)
-----------------------------------------------

Iteration 27 (`docs/perf-loop.md`) left strips of 16 columns for one-thread TwoPhase plans inconclusive: 3 processes
per variant could not separate the change from the physical pages each process got. Re-run with `benchmarks/ab.py`
(D55): Ryzen 9 3900X, Linux, GCC 15.2.0, against master `a573267`, one thread pinned to CPU 2, resident, 20 fresh
processes per variant and state, `--states scatter,contiguous`, `--kinds complex,real,dct --sizes pow2all --min-n
1048576 --lib OTFFT-avx2 --threads 1 --input resident`. 80 processes, all exit 0, about 100 minutes each run.

First run, 2026-12-10, the branch as in iteration 27 (strips of 16 from 2^21, and TwoPhase again instead of DIF16 at
2^23 and 2^24 with one thread). Second run, 2026-12-12 on a freshly started machine, the kept version (strips of 16
at 2^21 and 2^22 only, DIF16 kept at 2^23 and 2^24, D52). Ratio of the medians variant / master; below 1 is faster:

| kind | N | first run, scatter | first run, contiguous | kept, scatter | kept, contiguous |
| --- | ---: | ---: | ---: | ---: | ---: |
| complex | 2^20 | 1.007 | 1.000 | 0.999 | 0.999 |
| complex | 2^21 | 0.900 | 0.398 | 0.896 | 0.400 |
| complex | 2^22 | 0.870 | 0.657 | 0.872 | 0.655 |
| complex | 2^23 | 1.549 | 0.702 | 1.001 | 1.000 |
| complex | 2^24 | 2.157 | 0.622 | 1.000 | 1.006 |
| real | 2^23 | 0.933 | 0.667 | 0.936 | 0.671 |
| real | 2^24 | 1.421 | 0.616 | 1.000 | 0.999 |
| DCT | 2^23 | 0.913 | 0.539 | 0.912 | 0.541 |
| DCT | 2^24 | 0.731 | 0.468 | 0.998 | 0.997 |

Kept version, median ms of 20 processes, master -> strips: complex 2^21 25.20 -> 22.58 (scatter), 75.18 -> 30.05
(contiguous); 2^22 48.27 -> 42.07, 110.95 -> 72.70; real 2^23 59.88 -> 56.03, 128.26 -> 86.02; DCT 2^23 88.30 ->
80.52, 194.21 -> 105.15. All "faster" rows have 95% intervals within +-2% of the ratio. Every other row of the kept
version (real and DCT at 2^20 to 2^22, all of 2^24) is "same", except DCT 2^24 with `--contiguous`, "unclear" (0.997,
interval 0.942 to 0.999). The real FFT at 2^20 to 2^22 with one thread uses RealDIT (D50) and is unchanged.

The first run shows why 2^23 and 2^24 keep DIF16: with pages in random order (`--scatter`) TwoPhase with strips of 16
needs 1.5 to 2.2 times DIF16's time there, though only 0.6 to 0.7 of it with contiguous pages.

Raw results: `docs/benchmark-data/2026-12-12-ryzen3900x-linux/twophase-strips/` (`ab-from-2p21/`: the first run,
`ab-2p21-2p22/`: the kept version; one CSV and log per process, `runs.csv`, `summary.md`, `summary.csv`,
`progress.txt`, `command.txt`).

Both runs above were made before D57 (`otfft_bench` with glibc's dynamic mmap threshold). Re-check with D57, the same
day: master `8c0d97b` (with D58) against the same source with `SerialShape` off (strips of 4), 16 processes per
variant and state, `--min-n 2097152`, otherwise as above; 64 processes, all exit 0, 88 minutes. Ratio strips of 16 /
strips of 4:

| kind | N | scatter | contiguous |
| --- | ---: | ---: | ---: |
| complex | 2^21 | 0.886 | 1.078 (unclear, 0.440 to 1.312) |
| complex | 2^22 | 0.859 | 0.847 |
| real | 2^23 | 0.887 | 0.926 |
| DCT | 2^23 | 0.937 | 0.544 |

Every other row (complex 2^23 and 2^24; real and DCT 2^21, 2^22 and 2^24) is "same" with `--scatter` (complex 2^24
1.005) and "same" or "unclear" with `--contiguous`. Raw results: `ab-recheck-d57/` in the same directory.

TwoPhase with non-temporal stores for one thread (D58)
------------------------------------------------------

TwoPhase writes the rows of each strip to an array whose rows are a power of two apart (y in phase 1, x in phase 2).
D58 writes them with non-temporal stores in plans made with one thread from 2^20. Ryzen 9 3900X, Linux, GCC 15.2.0,
2026-12-12, master `a0714b8` plus the change with a switch (environment variable, prototype only), the bench with
D57. `benchmarks/ab.py`, one binary in three variants: `base` (plain stores), `nt` (streamed stores), `nt_tp`
(streamed stores and a tuning file with TwoPhase at 2^23 and 2^24 for one thread); 12 processes per variant and state,
`--states scatter,contiguous --pin 2`, `--kinds complex,real,dct --sizes pow2all --min-n 1048576 --lib OTFFT-avx2
--threads 1 --input resident`. 72 processes, all exit 0, about 105 minutes.

Ratio of the medians variant / base; below 1 is faster (`unclear`: the 95% interval reaches past the keep rule's
limits):

| kind | N | nt, scatter | nt, contiguous | nt_tp, scatter | nt_tp, contiguous |
| --- | ---: | ---: | ---: | ---: | ---: |
| complex | 2^20 | 0.852 | 0.647 | 0.851 | 0.512 |
| complex | 2^21 | 0.892 | 0.976 unclear | 0.893 | 1.164 unclear |
| complex | 2^22 | 0.879 | 0.902 | 0.877 | 0.903 |
| complex | 2^23 | 0.999 | 1.030 unclear | 0.650 | 1.351 |
| complex | 2^24 | 1.001 | 1.006 unclear | 0.660 | 0.990 unclear |
| real | 2^23 | 0.876 | 0.881 | 0.875 | 0.876 |
| real | 2^24 | 1.000 | 0.994 unclear | 0.656 | 0.979 unclear |
| DCT | 2^24 | 0.998 | 1.002 unclear | 0.809 | 1.000 unclear |

The other rows (real and DCT at 2^20 to 2^22, DCT 2^23) are "same" or "unclear" with medians of 0.97 to 1.04. Median
ms with `--scatter`, base -> nt: complex 2^20 11.66 -> 9.93, 2^21 22.87 -> 20.39, 2^22 46.66 -> 41.02; real 2^23 60.01
-> 52.57. TwoPhase at 2^23 with one thread stays out: 0.65 of DIF16 with random pages, 1.35 with contiguous pages.
With D57 the `--contiguous` processes spread widely (slowest / fastest up to 3.4 at 2^20), so most of its rows are
"unclear"; `--scatter` spreads 1.01 to 1.07.

A first run of the same A/B without D57 compared the variants' heap histories: `nt` and `nt_tp` run the same code at
2^21 and 2^22 but took 26.0 / 64.7 and 20.4 / 37.3 ms, each consistent over its 12 processes (D57).

Raw results: `docs/benchmark-data/2026-12-12-ryzen3900x-linux/twophase-streamed-stores/` (`ab/`: the A/B with D57;
`ab-heap-history/`: the first run; the wrapper scripts and tuning file of the variants).

TwoPhase with non-temporal stores for several threads (D59)
-----------------------------------------------------------

D58 streamed TwoPhase's strided rows with one thread only. Ryzen 9 3900X, Linux, GCC 15.2.0, 2026-12-12: master
`4e0320c` against the same source with streaming for every thread count from 2^20, `benchmarks/ab.py`, 20 processes
per variant and state, `--states scatter,contiguous --max-load 12` (not pinned), `--kinds complex,real,dct --sizes
pow2all --min-n 1048576 --lib OTFFT-avx2 --threads 12 --input fresh,resident`. 80 processes, all exit 0, 54 minutes.

Ratio of the medians streamed / plain, fresh / resident; below 1 is faster:

| kind | N | scatter | contiguous |
| --- | ---: | --- | --- |
| complex | 2^20 | 1.174 / 1.743 | 0.936 / 0.972 unclear |
| complex | 2^21 | 0.936 / 0.882 | 0.885 / 0.834 |
| complex | 2^22 | 0.819 / 0.706 | 0.842 / 0.760 |
| complex | 2^23 | 0.807 / 0.731 | 0.844 / 0.802 |
| complex | 2^24 | 0.805 / 0.738 | 0.757 / 0.703 |
| real | 2^20 | 1.056 / 1.003 unclear | 0.971 / 0.985 unclear |
| real | 2^21 | 1.023 / 0.984 unclear | 0.967 unclear / 0.927 |
| real | 2^22 | 0.921 / 0.905 | 0.899 / 0.869 |
| real | 2^23 | 0.874 / 0.860 | 0.870 / 0.840 |
| real | 2^24 | 0.869 / 0.851 | 0.823 / 0.794 |

DCT: "same" at every length with `--scatter`, "same" or "unclear" (medians 0.986 to 1.006) with `--contiguous`. Median
ms with `--scatter`, resident, plain -> streamed: complex 2^22 15.09 -> 10.66, 2^24 69.68 -> 51.42; real 2^24 56.84 ->
48.36. At 2^20 the arrays fit in the L3 of 12 threads and streaming them out costs time, so D59 streams from 2^21
(the real FFT of 2^21, inner 2^20, stays as it was).

Raw results: `docs/benchmark-data/2026-12-12-ryzen3900x-linux/twophase-streamed-stores/ab-12-threads/`.

Gap snapshot against FFTW after D57 to D59
------------------------------------------

Where OTFFT stands against FFTW on master `dc8b2eb` (D56 to D59 merged), with the bench of D57. Ryzen 9 3900X, Linux,
GCC 15.2.0, FFTW 3.3.10 (`FFTW_MEASURE`), 2026-12-12. One process per library and thread count (`--lib` takes one
name), `--scatter 8 --kinds complex,real,dct --sizes pow2all,smooth,prime --input fresh,resident`; one thread pinned
to one core, 12 threads not pinned. FFTW's processes took 36 minutes (1 thread) and 49 minutes (12 threads), almost
all of it planning; OTFFT's 2.4 minutes and 42 s.

**A snapshot, not a basis for decisions:** one process per library, so single cases can be off by 10 to 20% (D53,
D55); a change needs an A/B with `benchmarks/ab.py`.

OTFFT-avx2 / FFTW-measure, fresh / resident; bold: 1.10 or more. Lengths from 1,000 (below, FFTW is far slower with
12 threads and the one-thread ratios are listed in the CSVs):

| kind | N | 1 thread | 12 threads |
| --- | ---: | --- | --- |
| complex | 1,000 | **1.23 / 1.29** | 0.18 / 0.24 |
| complex | 1,024 | **1.06 / 1.15** | 0.19 / 0.18 |
| complex | 2,048 | 1.00 / 1.03 | 0.18 / 0.26 |
| complex | 3,000 | **1.25 / 1.28** | 0.39 / 0.63 |
| complex | 4,096 | 0.99 / 0.99 | 0.23 / 0.47 |
| complex | 8,192 | 0.94 / 0.94 | 0.31 / 0.70 |
| complex | 10,007 | 0.43 / 0.44 | 0.42 / 0.42 |
| complex | 10,080 | **1.12 / 1.14** | **0.56 / 1.12** |
| complex | 16,384 | 0.77 / 0.77 | 0.43 / 1.01 |
| complex | 32,768 | 0.98 / 0.98 | **0.83 / 2.44** |
| complex | 65,536 | 0.78 / 0.81 | **0.69 / 1.13** |
| complex | 100,000 | 1.03 / 1.07 | **0.89 / 2.05** |
| complex | 100,003 | 0.49 / 0.50 | 0.58 / 0.56 |
| complex | 131,072 | 0.89 / 0.92 | **0.73 / 1.50** |
| complex | 262,144 | **1.20 / 1.30** | 0.78 / 0.98 |
| complex | 524,288 | 0.79 / 0.84 | **0.73 / 1.49** |
| complex | 1,000,000 | **1.36 / 1.48** | 0.87 / 0.71 |
| complex | 1,048,576 | 0.80 / 0.81 | 0.63 / 0.82 |
| complex | 2,097,152 | 0.79 / 0.81 | 0.82 / 0.83 |
| complex | 4,194,304 | 0.83 / 0.81 | 0.66 / 0.55 |
| complex | 8,388,608 | **1.39 / 1.42** | 0.66 / 0.48 |
| complex | 16,777,216 | **1.36 / 1.37** | 0.61 / 0.52 |
| dct | 1,000 | 0.56 / 0.56 | 0.14 / 0.13 |
| dct | 1,024 | 0.49 / 0.49 | 0.20 / 0.19 |
| dct | 2,048 | 0.51 / 0.50 | 0.27 / 0.27 |
| dct | 3,000 | 0.57 / 0.55 | 0.25 / 0.24 |
| dct | 4,096 | 0.50 / 0.49 | 0.31 / 0.29 |
| dct | 8,192 | 0.53 / 0.52 | 0.36 / 0.34 |
| dct | 10,080 | 0.39 / 0.38 | 0.42 / 0.41 |
| dct | 16,384 | 0.19 / 0.19 | 0.26 / 0.25 |
| dct | 32,768 | 0.23 / 0.22 | 0.30 / 0.29 |
| dct | 65,536 | 0.30 / 0.29 | 0.36 / 0.35 |
| dct | 100,000 | 0.32 / 0.31 | 0.36 / 0.35 |
| dct | 131,072 | 0.28 / 0.28 | 0.35 / 0.34 |
| dct | 262,144 | 0.36 / 0.33 | 0.56 / 0.52 |
| dct | 524,288 | 0.53 / 0.52 | 0.57 / 0.53 |
| dct | 1,000,000 | 0.64 / 0.63 | 0.54 / 0.54 |
| dct | 1,048,576 | 0.59 / 0.59 | 0.42 / 0.35 |
| dct | 2,097,152 | 0.58 / 0.57 | 0.51 / 0.48 |
| dct | 4,194,304 | 0.59 / 0.58 | 0.58 / 0.55 |
| dct | 8,388,608 | 0.58 / 0.57 | 0.62 / 0.61 |
| dct | 16,777,216 | 0.74 / 0.74 | 0.61 / 0.59 |
| real | 1,000 | **1.21 / 1.25** | 0.21 / 0.26 |
| real | 1,024 | 1.09 / 1.09 | 0.17 / 0.23 |
| real | 2,048 | **1.11 / 1.14** | 0.23 / 0.35 |
| real | 3,000 | **1.30 / 1.28** | 0.34 / 0.58 |
| real | 4,096 | **1.09 / 1.11** | 0.32 / 0.53 |
| real | 8,192 | **1.14 / 1.19** | 0.50 / 0.76 |
| real | 10,080 | **1.26 / 1.31** | 0.53 / 1.06 |
| real | 16,384 | **1.16 / 1.16** | 0.50 / 1.08 |
| real | 32,768 | 0.90 / 0.95 | **0.59 / 1.33** |
| real | 65,536 | 0.91 / 0.92 | **1.02 / 2.22** |
| real | 100,000 | **1.22 / 1.25** | **0.93 / 2.22** |
| real | 131,072 | 0.97 / 0.96 | **0.74 / 1.60** |
| real | 262,144 | 1.08 / 1.08 | **0.89 / 1.64** |
| real | 524,288 | **1.38 / 1.31** | **0.87 / 1.60** |
| real | 1,000,000 | **1.34 / 1.30** | **0.91 / 1.14** |
| real | 1,048,576 | **1.27 / 1.20** | 0.78 / 0.96 |
| real | 2,097,152 | **1.23 / 1.24** | 0.86 / 0.78 |
| real | 4,194,304 | **1.24 / 1.29** | 0.84 / 0.79 |
| real | 8,388,608 | 1.01 / 1.04 | 0.75 / 0.73 |
| real | 16,777,216 | **1.50 / 1.54** | 0.76 / 0.73 |

**One thread:** the large gaps are complex 2^23 and 2^24 (DIF16, D52: 1.36 to 1.42), complex 1,000,000 (1.36 / 1.48)
and 262,144 (1.20 / 1.30), and the real FFT at 2^19 to 2^22 (1.20 to 1.38; RealDIT at 2^20 to 2^22, D50), 2^24 (1.50 /
1.54), 100,000 and 1,000,000; also the smooth lengths and the real FFT from 480 to 16,384 (1.09 to 1.51). The DCT is
faster than FFTW at every length from 1,000 (0.19 to 0.74), complex 2^20 to 2^22 too (0.79 to 0.83).

**12 threads:** every length from 2^20 is closed (complex 0.48 to 0.83, real 0.73 to 0.96, DCT 0.35 to 0.62). Open
are the middle lengths with a resident input: complex 32,768 (2.44), 100,000 (2.05), 131,072 and 524,288 (1.50),
65,536 and 10,080 (1.12 to 1.13); real 32,768 to 524,288 (1.33 to 2.22) and 1,000,000 (1.14). With a fresh input all
of them are below 1.10 except real 65,536 (1.02 / 2.22 resident).

Raw results: `docs/benchmark-data/2026-12-12-ryzen3900x-linux/fftw-snapshot/` (`LIBRARY-tT.csv`; the one-thread logs).

The real FFT of 2^22 with one thread: RealDIT against the inner TwoPhase (D60)
------------------------------------------------------------------------------

D50 chose RealDIT for the one-thread forward real FFT at 2^20 to 2^22 before D56 and D58 made the inner TwoPhase
faster. Ryzen 9 3900X, Linux, GCC 15.2.0, 2026-12-12: master `45021e2` with RealDIT against the same binary with
RealDIT switched off by a prototype environment switch (`bench-noreal.sh`; the switch is not in the library),
`benchmarks/ab.py`, 20 processes per variant and state, `--states scatter,contiguous --pin 2 --max-load 2.5`,
`--kinds real,dct --sizes pow2all --min-n 1048576 --lib OTFFT-avx2 --threads 1 --input fresh,resident`. 80 processes,
all exit 0, 103 minutes.

Ratio of the medians inner FFT / RealDIT, fresh / resident; below 1 means the inner FFT is faster:

| kind | N | scatter | contiguous |
| --- | ---: | --- | --- |
| real | 2^20 | 1.153 / 1.172 | 1.369 / 1.477 |
| real | 2^21 | 1.015 / 0.995 same | 0.890 / 0.859 |
| real | 2^22 | 0.901 / 0.884 | 0.727 / 0.700 |
| real | 2^23 | 1.001 / 1.001 same | 0.996 / 0.998 same |
| real | 2^24 | 1.000 / 1.000 same | 0.998 / 1.001 unclear |
| DCT | 2^20 | 1.103 / 1.119 | 1.072 / 1.087 |
| DCT | 2^21 | 1.045 / 1.046 | 1.044 / 1.046 unclear |
| DCT | 2^22 | 0.992 / 0.989 same | 0.858 / 0.850 |
| DCT | 2^23, 2^24 | 1.001 to 1.011 same | 1.011 to 1.039 same or unclear |

Median ms, real 2^22 resident: 29.36 -> 25.95 with `--scatter`, 37.46 -> 26.24 with `--contiguous`. 2^22 passes the
keep rule and leaves RealDIT (D60); 2^20 stays; 2^21 stays because its DCT is 4.5% slower with random pages.

Raw results: `docs/benchmark-data/2026-12-12-ryzen3900x-linux/realdit-vs-twophase/ab/`.

TwoPhaseMixed with one thread (D61)
-----------------------------------

With one thread, complex lengths that are not a power of two ran on the mixed radix class; TwoPhaseMixed (D40) was
used from 2 threads only. Ryzen 9 3900X, Linux, GCC 15.2.0, 2026-12-12: master `b014b48` against the same binary
with TwoPhaseMixed for one thread above 2^19 (prototype environment switch, `bench-tpm.sh`), `benchmarks/ab.py`, 20
processes per variant and state, `--states scatter,contiguous --pin 2 --max-load 2.5`, `--kinds complex,real,dct
--sizes smooth --min-n 100000 --lib OTFFT-avx2 --threads 1 --input fresh,resident`. 80 processes, all exit 0, 17
minutes.

Ratio of the medians TwoPhaseMixed / mixed radix, fresh / resident; below 1 is faster:

| kind | N | scatter | contiguous |
| --- | ---: | --- | --- |
| complex | 1,000,000 | 0.793 / 0.799 | 0.772 / 0.763 |
| complex | 100,000 | 1.001 / 0.990 same | 1.001 / 1.002 same |
| real | 100,000 / 1,000,000 | 0.989 to 0.999 same | 0.92 to 1.03 (unchanged code) |
| DCT | 100,000 / 1,000,000 | 0.977 to 1.001 same or unclear | 0.93 to 1.02 (unchanged code) |

Median ms, complex 1,000,000 resident: 15.15 -> 12.11 with `--scatter`, 15.11 -> 11.53 with `--contiguous`. Only
complex 1,000,000 changes among the benchmark's lengths (the real FFT and the DCT of 1,000,000 run a complex FFT
of 500,000, below the rule); their rows show the noise of unchanged code.

Probes of other lengths, one process each, resident, median of 41 calls (`probe.cpp`), TwoPhaseMixed / mixed
radix: 250,000 1.52, 400,000 1.59, 500,000 1.17, 512,000 1.15 to 1.18; 540,000 0.86 to 0.87, 600,000 0.87 to
0.89, 750,000 0.66, 1,000,000 0.70, 1,500,000 0.66, 2,000,000 0.89 to 0.90, 2,500,000 0.90; 2,880,000 1.16,
3,000,000 1.06 to 1.07, 5,000,000 1.11, 8,000,000 1.03 to 1.04. The mixed radix time jumps between 512,000 (3.7 ms)
and 540,000 (6.0 ms), where its two arrays outgrow 16 MiB. Rule: 2^19 < N <= 2,500,000.

Raw results: `docs/benchmark-data/2026-12-12-ryzen3900x-linux/twophasemixed-one-thread/`.

TwoPhaseMixed with non-temporal stores (D62)
--------------------------------------------

D58 and D59 stream TwoPhase's strided rows; TwoPhaseMixed (D40, D61) wrote its rows with plain stores. Ryzen 9
3900X, Linux, GCC 15.2.0, 2026-12-12: master `847b3cc` against the same binary with phase 1's rows of the work array
streamed (prototype environment switch, `bench-nty.sh`), `benchmarks/ab.py`, 20 processes per variant and state,
`--states scatter,contiguous`, `--kinds complex,real,dct --sizes smooth --min-n 100000 --lib OTFFT-avx2 --input
fresh,resident`; one thread with `--pin 2 --max-load 2.5` (18 minutes), 12 threads with `--max-load 12`, not pinned
(13 minutes). 160 processes, all exit 0.

Ratio of the medians streamed / plain, fresh / resident; below 1 is faster:

| threads | kind | N | scatter | contiguous |
| --- | --- | ---: | --- | --- |
| 12 | complex | 100,000 | 0.990 same / 0.881 | 0.988 same / 0.876 |
| 12 | complex | 1,000,000 | 0.998 same / 0.918 | 0.974 same / 0.895 |
| 12 | real | 1,000,000 | 0.985 same / 0.927 | 0.975 same / 0.926 |
| 12 | real, DCT | 100,000; DCT 1,000,000 | 0.99 to 1.00 same or unclear | 0.99 to 1.01 same |
| 1 | complex | 1,000,000 | 0.951 unclear / 0.894 | 0.963 same / 0.923 |
| 1 | others | | same or unclear | same |

Median ms, 12 threads, resident, `--scatter`: complex 100,000 0.29 -> 0.26, complex 1,000,000 1.46 -> 1.34, real
1,000,000 1.68 -> 1.56.

Probes (`probe.cpp`, resident, median of 41 calls; `probe-results.txt`), streamed / plain:

*   one thread, y: 1.00 at 540,000, 1.07 to 1.08 at 600,000, 0.88 to 0.89 at 750,000 and 1,000,000, 0.97 to 1.02
    at 1,500,000 to 2,500,000; x: 1.16 to 1.18 at 540,000, 0.91 to 0.92 at 1,000,000, else 0.99 to 1.02
*   12 threads, y: 0.86 to 0.93 at 100,000 to 2,000,000 (500,000 0.92 / 1.00), 1.00 at 3,000,000; x: 2.10 to 2.18
    at 250,000 and 1,000,000, 0.83 to 0.85 from 3,000,000

D62 streams y with several threads only; with one thread the gain is limited to 750,000 and 1,000,000.

Raw results: `docs/benchmark-data/2026-12-12-ryzen3900x-linux/twophasemixed-streamed-stores/`.

Gap snapshot against FFTW after D60 to D62
------------------------------------------

The same run as "Gap snapshot against FFTW after D57 to D59", on master `bd4d48d` (D60 to D62 merged), 2026-12-13,
right after a reboot. Ryzen 9 3900X, Linux, GCC 15.2.0, FFTW 3.3.10 (`FFTW_MEASURE`). One process per library and
thread count, `--scatter 8 --kinds complex,real,dct --sizes pow2all,smooth,prime --input fresh,resident`; one thread
pinned to one core, 12 threads not pinned. FFTW's processes took 35 minutes (1 thread) and 49 minutes (12 threads);
OTFFT's 3 minutes and 1 minute.

**A snapshot, not a basis for decisions:** one process per library, so single cases can be off by 10 to 20% (D53,
D55).

OTFFT-avx2 / FFTW-measure, fresh / resident; bold: 1.10 or more. Lengths from 1,000:

| kind | N | 1 thread | 12 threads |
| --- | ---: | --- | --- |
| complex | 1,000 | **1.24 / 1.30** | 0.20 / 0.28 |
| complex | 1,024 | 1.03 / 1.09 | 0.25 / 0.19 |
| complex | 2,048 | 1.01 / 1.00 | 0.20 / 0.29 |
| complex | 3,000 | **1.27 / 1.29** | 0.37 / 0.60 |
| complex | 4,096 | 0.97 / 0.98 | 0.27 / 0.51 |
| complex | 8,192 | 0.94 / 0.94 | 0.31 / 0.75 |
| complex | 10,007 | 0.44 / 0.43 | 0.40 / 0.40 |
| complex | 10,080 | **1.10 / 1.11** | **0.54 / 1.16** |
| complex | 16,384 | 0.79 / 0.77 | 0.47 / 1.07 |
| complex | 32,768 | 0.89 / 0.88 | **1.02 / 2.70** |
| complex | 65,536 | 0.79 / 0.78 | **0.82 / 1.25** |
| complex | 100,000 | 1.02 / 1.04 | **0.83 / 1.78** |
| complex | 100,003 | 0.48 / 0.47 | 0.56 / 0.53 |
| complex | 131,072 | 0.89 / 0.88 | **0.90 / 1.90** |
| complex | 262,144 | **1.06 / 1.14** | 0.79 / 1.00 |
| complex | 524,288 | 0.73 / 0.81 | **0.84 / 1.64** |
| complex | 1,000,000 | **1.05 / 1.16** | 0.94 / 0.72 |
| complex | 1,048,576 | 0.81 / 0.82 | 0.65 / 0.67 |
| complex | 2,097,152 | 0.79 / 0.77 | 0.89 / 0.87 |
| complex | 4,194,304 | 0.83 / 0.76 | 0.72 / 0.56 |
| complex | 8,388,608 | **1.39 / 1.42** | 0.69 / 0.61 |
| complex | 16,777,216 | **1.35 / 1.38** | 0.58 / 0.50 |
| dct | 1,000 | 0.56 / 0.56 | 0.11 / 0.11 |
| dct | 1,024 | 0.46 / 0.45 | 0.16 / 0.15 |
| dct | 2,048 | 0.52 / 0.50 | 0.25 / 0.23 |
| dct | 3,000 | 0.57 / 0.55 | 0.27 / 0.27 |
| dct | 4,096 | 0.50 / 0.50 | 0.27 / 0.27 |
| dct | 8,192 | 0.54 / 0.53 | 0.28 / 0.27 |
| dct | 10,080 | 0.39 / 0.38 | 0.48 / 0.47 |
| dct | 16,384 | 0.21 / 0.20 | 0.21 / 0.21 |
| dct | 32,768 | 0.23 / 0.22 | 0.30 / 0.29 |
| dct | 65,536 | 0.30 / 0.29 | 0.35 / 0.34 |
| dct | 100,000 | 0.31 / 0.30 | 0.33 / 0.33 |
| dct | 131,072 | 0.27 / 0.26 | 0.35 / 0.34 |
| dct | 262,144 | 0.36 / 0.34 | 0.51 / 0.46 |
| dct | 524,288 | 0.51 / 0.52 | 0.57 / 0.53 |
| dct | 1,000,000 | 0.61 / 0.61 | 0.60 / 0.58 |
| dct | 1,048,576 | 0.58 / 0.58 | 0.43 / 0.36 |
| dct | 2,097,152 | 0.58 / 0.56 | 0.52 / 0.48 |
| dct | 4,194,304 | 0.57 / 0.56 | 0.57 / 0.56 |
| dct | 8,388,608 | 0.57 / 0.55 | 0.60 / 0.59 |
| dct | 16,777,216 | 0.74 / 0.74 | 0.66 / 0.67 |
| real | 1,000 | **1.22 / 1.24** | 0.29 / 0.29 |
| real | 1,024 | 1.06 / 1.07 | 0.16 / 0.22 |
| real | 2,048 | **1.11 / 1.13** | 0.23 / 0.34 |
| real | 3,000 | **1.29 / 1.28** | 0.40 / 0.60 |
| real | 4,096 | **1.11 / 1.13** | 0.28 / 0.47 |
| real | 8,192 | **1.14 / 1.15** | 0.43 / 0.86 |
| real | 10,080 | **1.27 / 1.29** | **0.65 / 1.20** |
| real | 16,384 | **1.14 / 1.10** | **0.48 / 1.11** |
| real | 32,768 | 0.96 / 0.92 | **0.53 / 1.29** |
| real | 65,536 | 0.91 / 0.91 | **0.93 / 2.34** |
| real | 100,000 | **1.19 / 1.21** | **0.96 / 2.35** |
| real | 131,072 | 0.90 / 0.90 | **0.70 / 1.71** |
| real | 262,144 | 1.05 / 1.05 | **0.73 / 1.58** |
| real | 524,288 | **1.34 / 1.38** | **0.86 / 1.76** |
| real | 1,000,000 | **1.34 / 1.31** | 0.81 / 0.95 |
| real | 1,048,576 | **1.23 / 1.21** | 0.75 / 0.95 |
| real | 2,097,152 | **1.20 / 1.23** | 0.78 / 0.69 |
| real | 4,194,304 | **1.10 / 1.11** | 0.84 / 0.79 |
| real | 8,388,608 | 1.01 / 1.02 | 0.81 / 0.85 |
| real | 16,777,216 | **1.51 / 1.55** | 0.74 / 0.64 |

**What D60 to D62 changed** (against the snapshot of 2026-12-12):

*   One thread, complex 1,000,000 (D61): 1.36 / 1.48 to 1.05 / 1.16; OTFFT 12.1 ms resident.
*   One thread, real 2^22 (D60): 1.24 / 1.29 to 1.10 / 1.11.
*   12 threads, complex 100,000 (D62): 0.89 / 2.05 to 0.83 / 1.78; real 1,000,000 (D62, inner FFT 500,000): 0.91 /
    1.14 to 0.81 / 0.95, part of it FFTW being 12% slower in this run.
*   12 threads, middle lengths with a resident input: complex 32,768, 65,536, 131,072 and 524,288 and real 524,288
    came out 10 to 27% worse. OTFFT's times stayed within 3% (complex 131,072: 364 and 362 µs); FFTW's were 7 to 21%
    faster in this run (complex 131,072: 243 and 191 µs). No code changed there; it is run-to-run spread in FFTW.
*   Everything else moved within the noise of one process.

**One thread, open:** real 2^24 (1.51 / 1.55), complex 2^23 and 2^24 (DIF16, D52: 1.35 to 1.42), real 2^19 to 2^21
(1.20 to 1.38) and 1,000,000 (1.34), complex 1,000 and 3,000 (1.24 to 1.30), the real FFT from 1,000 to 16,384 (1.10
to 1.29) and 100,000 (1.21). Complex 1,000,000 (1.16 resident) and 262,144 (1.14) and real 2^22 (1.11) are close.

**12 threads, open:** the middle lengths with a resident input only: complex 32,768 to 524,288 (1.25 to 2.70) and
10,080 (1.16); real 10,080 to 524,288 (1.11 to 2.35). With a fresh input all are below 1.10. Every length from 2^20
is closed (complex 0.50 to 0.94, real 0.64 to 0.95, DCT 0.36 to 0.67).

Raw results: `docs/benchmark-data/2026-12-13-ryzen3900x-linux/fftw-snapshot/` (`LIBRARY-tT.csv`; the one-thread logs).

FourStep with one thread at 2^23 and 2^24 (D63)
-----------------------------------------------

With one thread the table gave DIF16 to the complex FFT of 2^23 and 2^24 (D52), about 1.4 times FFTW's time.
Ryzen 9 3900X, Linux, GCC 15.2.0, 2026-12-13: master `25ce363` against the branch with FourStep, `benchmarks/ab.py`,
20 processes per variant and state, `--states scatter,contiguous --pin 2 --max-load 2.5`, `--kinds complex,real,dct
--sizes pow2all --min-n 4194304 --lib OTFFT-avx2 --threads 1 --input fresh,resident`. 80 processes, all exit 0,
2 hours 25 minutes.

Ratio of the medians FourStep / master, fresh / resident; below 1 is faster; every "faster" row had all 20
FourStep processes faster than all 20 of master:

| kind | N | scatter | contiguous |
| --- | ---: | --- | --- |
| complex | 2^23 | 0.666 / 0.641 | 0.751 / 0.735 |
| complex | 2^24 | 0.653 / 0.627 | 0.570 / 0.551 |
| real | 2^24 | 0.744 / 0.728 | 0.602 / 0.585 |
| DCT | 2^24 | 0.843 / 0.837 | 0.594 / 0.586 |
| complex | 2^22 (unchanged) | 1.003 same / 1.021 unclear | 0.996 / 0.995 same |
| real, DCT | 2^22, 2^23 (unchanged) | 0.999 to 1.004 same | 0.996 to 1.002 same |

Median ms, resident, master -> FourStep: `--scatter` complex 2^23 154.2 -> 98.8, 2^24 318.2 -> 199.5, real 2^24
188.3 -> 137.0, DCT 2^24 234.8 -> 196.5; `--contiguous` complex 2^24 472.2 -> 260.3, real 2^24 236.1 -> 138.0. The
spread between processes of master at 2^24 with contiguous pages was 1.4 to 1.5, of FourStep 1.15. Error (`rel_error`)
at 2^23 and 2^24: 7.0e-16 and 7.5e-16 (DIF16 1.1e-15 and 1.3e-15).

Against FFTW's one-thread times of the snapshot "Gap snapshot against FFTW after D60 to D62" (other processes, an
estimate only), resident, `--scatter`: complex 2^23 about 0.91 (was 1.42), 2^24 about 0.87 (was 1.38), real 2^24
about 1.13 (was 1.55), DCT 2^24 about 0.62.

`prototype.cpp` is the first version on the public API. Raw results:
`docs/benchmark-data/2026-12-13-ryzen3900x-linux/fourstep-one-thread/` (`ab/`, `ab-summary.md`, `ab-progress.txt`).

AVX last pass of radix 3, 5 and 7 (D64)
---------------------------------------

The last pass of the mixed radix code (n = 3, 5 or 7) was scalar (D28): 25% of complex 1,000 with one thread, 15% of
3,000. Ryzen 9 3900X, Linux, GCC 15.2.0, 2026-12-13: master `4fea1e3` against the branch, `benchmarks/ab.py`, 20
processes per variant and state, `--states scatter,contiguous`, `--kinds complex,real,dct --sizes smooth --lib
OTFFT-avx2 --input fresh,resident`; one thread with `--pin 2 --max-load 2.5`, 12 threads with `--max-load 12`, not
pinned. 160 processes, all exit 0, 30 minutes; a re-check of 12-thread complex 100,000 and 1,000,000 with 30
processes per variant (120 processes, exit 0).

Ratio of the medians AVX / scalar last pass, resident, scatter / contiguous; below 1 is faster:

| kind | N | 1 thread | 12 threads |
| --- | ---: | --- | --- |
| complex | 480 | 0.891 / 0.897 | 0.895 / 0.902 |
| complex | 1,000 | 0.871 / 0.874 | 0.871 / 0.874 |
| complex | 3,000 | 0.926 / 0.925 | 0.933 / 0.924 |
| complex | 10,080 | 0.876 / 0.875 | 0.886 / 0.878 |
| complex | 100,000 | 0.914 / 0.917 | same (re-check 0.992 / 0.987) |
| complex | 1,000,000 | 0.946 / 0.943 | same |
| real | 480 | 0.954 / 0.958 (unclear, same) | unclear |
| real | 1,000 | 0.891 / 0.895 | 0.899 / 0.893 |
| real | 3,000 | 0.942 / 0.943 | 0.947 / 0.940 |
| real | 10,080 | 0.905 / 0.904 | 0.909 / 0.909 |
| real | 100,000 | 0.932 / 0.935 | 0.937 / 0.931 |
| real | 1,000,000 | same | same or unclear |
| DCT | 1,000 / 10,080 / 100,000 | 0.92 to 0.95 | 0.92 to 0.94 |
| DCT | 480 / 3,000 / 1,000,000 | same | same or unclear |

Fresh input gives the same ratios within about 0.02, except 12-thread complex 100,000 with contiguous pages: 1.033
("slower") in the first run, 1.017 ("unclear") in the re-check with 30 processes; with random pages 1.018 and 1.004.

Against FFTW's one-thread times of the snapshot "Gap snapshot against FFTW after D60 to D62" (other processes, an
estimate only), resident: complex 480 about 1.18 (was 1.33), 1,000 about 1.13 (1.30), 3,000 about 1.20 (1.29), 10,080
about 0.98 (1.11); real 1,000 about 1.10 (1.24), 3,000 about 1.21 (1.28), 10,080 about 1.17 (1.29).

`probe.cpp` times one length with one thread through the public API. Raw results:
`docs/benchmark-data/2026-12-13-ryzen3900x-linux/mixed-last-pass-avx/` (`t1/`, `t12/`, `t12-100k/`, the summaries).

First pass of the mixed radix code (D65)
----------------------------------------

After D64 the radix-8 first pass (`s` = 1) was 33% of complex 1,000 with one thread. Ryzen 9 3900X, Linux, GCC
15.2.0, 2026-12-13: master `4c3e393` against the branch (paired 256-bit stores in the radix-8 and radix-4 first
pass; radix 8 takes all seven twiddle factors from the table below 2^14), `benchmarks/ab.py`, 20 processes per
variant and state, `--states scatter,contiguous`, `--kinds complex,real,dct --sizes smooth --lib OTFFT-avx2 --input
fresh,resident`; one thread with `--pin 2 --max-load 2.5`, 12 threads with `--max-load 12`, not pinned. 160
processes, all exit 0, 30 minutes; a re-check of 12-thread complex and real 1,000,000 with 30 processes per variant
(120 processes, exit 0).

Ratio of the medians new / master, resident, scatter / contiguous; below 1 is faster:

| kind | N | 1 thread | 12 threads |
| --- | ---: | --- | --- |
| complex | 480 | 0.882 / 0.890 | 0.884 / 0.902 |
| complex | 1,000 | 0.920 / 0.927 | 0.929 / 0.934 |
| complex | 3,000 | 0.935 / 0.941 | 0.940 / 0.947 |
| complex | 10,080 | 0.947 / 0.950 | 0.947 / 0.961 |
| complex | 100,000 | 0.974 / 0.978 | same |
| complex | 1,000,000 | 0.955 / 0.950 (same, unclear) | same (re-check 0.986 / 0.980) |
| real | 480 to 100,000 | 0.95 to 0.99 (same or unclear) | 0.95 to 1.00 (same or unclear) |
| real | 1,000,000 | same | 1.109 unclear / 0.993 (re-check 0.999 / 0.996) |
| DCT | 480 to 1,000,000 | 0.96 to 1.00 (same) | 0.97 to 1.01 (same or unclear) |

Probes before the A/B (`probe.cpp`, one thread, resident), against master: paired stores alone 0.95 at 480 to
1,000, 0.96 to 0.98 at 3,000 to 100,000; with all seven twiddle factors from the table at every length, 0.92 at 480
and 0.96 at 1,000 and 3,000, but 0.99 to 1.02 from 16,000 to 64,000 and 1.02 to 1.06 at 100,000. A run-time check
inside the pass made complex 1,000 1.03 and 1,000,000 1.04.

Against FFTW's one-thread times of the snapshot "Gap snapshot against FFTW after D60 to D62" (other processes, an
estimate only), resident, with D64: complex 480 about 1.04 (was 1.33 before D64), 1,000 about 1.04 (1.30), 3,000 about
1.12 (1.29), 10,080 about 0.92 (1.11).

Raw results: `docs/benchmark-data/2026-12-13-ryzen3900x-linux/mixed-first-pass/` (`t1/`, `t12/`, `t12-1m/`, the
summaries, `probe.cpp`).

The real FFT's split, two values of k at once (D66)
---------------------------------------------------

A profile of the real FFT of 1,000 and 4,096 with one thread put about 28% of the time in the split after the inner
FFT. Ryzen 9 3900X, Linux, GCC 15.2.0, 2026-12-13: master `dbac944` against the branch (the forward split takes k
and k+1 in one 256-bit register from N = 64), `benchmarks/ab.py`, 12 processes per variant and state, `--states
scatter,contiguous`, `--kinds real,dct --sizes pow2all,smooth --lib OTFFT-avx2 --input fresh,resident`; one thread
with `--pin 2 --max-load 2.5`, 12 threads with `--max-load 12`, not pinned. 192 processes, all exit 0, 92 minutes.

Ratio of the medians new / master, resident; below 1 is faster:

| kind | N | 1 thread scatter / contiguous | 12 threads scatter / contiguous |
| --- | ---: | --- | --- |
| real | 2 to 16 | 0.96 to 1.01 | 0.98 to 1.02 |
| real | 64 | 0.934 / 0.937 | 0.955 / 0.918 |
| real | 256 | 0.905 / 0.905 | 0.914 / 0.885 |
| real | 480 | 0.930 / 0.928 | 0.927 / 0.934 |
| real | 1,000 | 0.933 / 0.928 | 0.932 / 0.944 |
| real | 1,024 | 0.911 / 0.914 | 0.924 / 0.895 |
| real | 4,096 | 0.943 / 0.945 | 0.951 / 0.923 |
| real | 10,080 | 0.957 / 0.958 | 0.962 / 0.964 |
| real | 16,384 | 0.958 / 0.963 | 0.953 / 0.941 |
| real | 65,536 | 0.968 / 0.964 | 0.980 / 0.972 |
| real | 1,000,000 and 2^24 | 0.99 to 1.00 | 0.98 to 1.02 |
| DCT | 2 to 16 | 0.94 to 1.01 | 0.94 to 1.03 |
| DCT | 256 | 0.927 / 0.927 | 0.944 / 0.951 |
| DCT | 480 | 0.942 / 0.941 | 0.951 / 0.942 |
| DCT | 1,000 | 0.954 / 0.956 | 0.964 / 0.954 |
| DCT | 1,024 | 0.944 / 0.945 | 0.958 / 0.968 |
| DCT | 4,096 to 16,384 | 0.96 to 0.98 | 0.97 to 0.98 |
| DCT | 65,536 to 2^24 | 0.98 to 1.01 | 0.98 to 1.01 |

Rows "slower", all with fresh input at N = 2 to 8: DCT 2 1.040 to 1.057 in all four runs (18.1 to 18.8 ns with one
thread), real 4 and 8 and DCT 4 1.03 to 1.04 in single runs. These N run the same scalar split as before; with
resident input DCT 2 came out 0.94 to 0.96. D66 keeps the change and records the departure from the keep rule.

A first A/B with the pair loop inlined into the forward functions was stopped after 37 of 48 one-thread processes:
real N = 2 to 16 were 1.18 to 1.25x slower. It is not filed; the change since keeps the pair loop out of line and
skips it below 64.

Raw results: `docs/benchmark-data/2026-12-13-ryzen3900x-linux/rfft-split-ymm/` (`t1/`, `t12/`, the summaries,
`probe.cpp`).

The real FFT's inner FFT reads the input itself (D67)
-----------------------------------------------------

After D66 the copy of the input into the output was 6 to 9% of the real FFT of 1,000 and 4,096 with one thread.
Ryzen 9 3900X, Linux, GCC 15.2.0, 2026-12-13: master `660369e` against the branch (the serial DIF4, DIF8, DIF16 and
mixed radix classes read the input in their first pass below 2^14; the real FFT uses that from N = 32),
`benchmarks/ab.py`, 20 processes per variant and state, `--states scatter,contiguous`, `--kinds real,dct --sizes
pow2all,smooth --max-n 65536 --lib OTFFT-avx2 --input fresh,resident`; one thread with `--pin 2 --max-load 2.5`, 12
threads with `--max-load 12`, not pinned. 160 processes, all exit 0 (the third round below).

Ratio of the medians new / master, resident; below 1 is faster:

| kind | N | 1 thread scatter / contiguous | 12 threads scatter / contiguous |
| --- | ---: | --- | --- |
| real | 2 | 0.884 / 0.873 | 0.845 / 0.873 |
| real | 4 to 16 | 0.99 to 1.03 | 0.99 to 1.03 |
| real | 32 | 0.907 / 0.911 | 0.901 / 0.906 |
| real | 64 | 1.015 / 1.012 (DIT8, copy) | 1.014 / 1.009 |
| real | 128 | 0.916 / 0.919 | 0.913 / 0.914 |
| real | 256 | 0.925 / 0.928 | 0.912 / 0.924 |
| real | 480 | 0.941 / 0.938 | 0.931 / 0.933 |
| real | 1,000 | 0.957 / 0.959 | 0.960 / 0.959 |
| real | 1,024 | 0.949 / 0.947 | 0.934 / 0.939 |
| real | 3,000 | 0.937 / 0.941 | 0.926 / 0.937 |
| real | 4,096 | 0.871 / 0.870 | 0.898 / 0.902 |
| real | 8,192 | 1.001 / 0.999 (DIT8, copy) | 0.998 / 0.999 |
| real | 10,080 | 0.934 / 0.930 | 0.920 / 0.926 |
| real | 16,384 | 0.888 / 0.885 | 0.881 / 0.869 |
| real | 32,768 and 65,536 | 0.99 to 1.03 (unclear) | 0.99 to 1.00 |
| DCT | 2 | 1.133 / 1.139 (slower) | 1.109 / 1.090 (slower) |
| DCT | 4 to 16 | 0.97 to 1.01 | 0.96 to 1.01 |
| DCT | 32 to 10,080 | 0.94 to 0.98 | 0.93 to 0.96 |
| DCT | 16,384 | 0.852 / 0.853 | 0.862 / 0.867 |
| DCT | 32,768 and 65,536 | 0.99 to 1.01 | 0.98 to 1.00 |

With fresh input some lengths gain more (real 128 0.83, real 2 0.83 to 0.85, DCT 8 and 16 0.80 to 0.82, DCT 32 and
128 0.86), DCT 2 comes out 0.97 to 0.98. DCT 2 resident took 16.9 ns with master and 18.9 ns with the branch (one
thread, scatter); it runs the old copy path, and D67 records the departure from the keep rule.

Two earlier rounds, same setup: with `fwd0From` at every length real 8 came out 1.12 to 1.14 and DCT 16 1.21
(`first-t1/`, `first-t12/`); with the old copy below 32 inlined into `RFFT::inner`, real 2 to 16 1.33 to 1.49
(`second-small-t1/`, one thread, up to 64), because GCC turned the copy into `rep movsq`.

Raw results: `docs/benchmark-data/2026-12-13-ryzen3900x-linux/rfft-no-copy/` (`t1/`, `t12/`, the earlier rounds,
the summaries, `probe.cpp`).

The twiddle factor first in the radix-3, 5 and 7 passes (D68)
-------------------------------------------------------------

A profile of complex 3,000 with one thread put 66% of the time in the three radix-5 core passes. Ryzen 9 3900X,
Linux, GCC 15.2.0, 2026-12-13: master `9bce26d` against the branch (`mulpz2(w[k], r[k])` in `coreY`),
`benchmarks/ab.py`, 20 processes per variant and state, `--states scatter,contiguous`, `--kinds complex,real,dct
--sizes smooth --lib OTFFT-avx2 --input fresh,resident`; one thread with `--pin 2 --max-load 2.5`, 12 threads with
`--max-load 12`, not pinned. 160 processes, all exit 0.

Ratio of the medians new / master, resident, scatter / contiguous; below 1 is faster:

| kind | N | 1 thread | 12 threads |
| --- | ---: | --- | --- |
| complex | 480 | 0.958 / 0.958 | 0.938 / 0.959 |
| complex | 1,000 | 0.936 / 0.932 | 0.924 / 0.940 |
| complex | 3,000 | 0.915 / 0.916 | 0.915 / 0.923 |
| complex | 10,080 | 0.928 / 0.928 | 0.925 / 0.928 |
| complex | 100,000 | 0.915 / 0.919 | 0.997 / 1.005 (TwoPhaseMixed) |
| complex | 1,000,000 | 0.976 / 0.989 | 0.990 / 0.991 |
| real | 480 | 0.968 / 0.968 | 0.961 / 0.971 |
| real | 1,000 to 100,000 | 0.94 to 0.95 | 0.93 to 0.95 |
| real | 1,000,000 | 0.971 / 0.986 | 1.006 / 1.012 (unclear) |
| DCT | 480 to 10,080 | 0.96 to 0.99 | 0.95 to 0.98 |
| DCT | 100,000 | 0.947 / 0.945 | 0.942 / 0.946 |
| DCT | 1,000,000 | 0.972 / 1.002 | 1.003 / 1.001 |

With fresh input the same within 0.02. Probes before the A/B (`probe.cpp`, one thread): complex 480 0.96, 1,000
0.93, 3,000 0.92 (6.88 to 6.34 us), 10,080 0.93, 100,000 about 0.95. Against FFTW's one-thread time of the snapshot
"Gap snapshot against FFTW after D60 to D62" (other processes, an estimate only), complex 3,000 goes from about 1.12
to about 1.03.

Raw results: `docs/benchmark-data/2026-12-13-ryzen3900x-linux/mixed-twiddle-order/` (`t1/`, `t12/`, the summaries,
`probe.cpp`).

The inverse real FFT's pre-split, two values at once (D71)
----------------------------------------------------------

`otfft_bench` times only the forward functions, so this is a probe A/B. Ryzen 9 3900X, Linux, GCC 15.2.0,
2026-12-14: master `2533b64` against the branch, `probe2.cpp` (one process times `invn` of the real FFT or the DCT
for 0.2 s and prints its best time per transform), 10 alternating processes per variant and length; one thread
pinned to a core, 12 threads not pinned. Input with 64-byte alignment.

Ratio of the medians new / master (2nd to 9th of the 10 pairwise ratios in brackets); below 1 is faster:

| kind | N | 1 thread | 12 threads |
| --- | ---: | --- | --- |
| real | 8 | 1.008 (1.000 to 1.008) | 1.015 (0.970 to 1.039) |
| real | 64 | 0.865 (0.862 to 0.868) | 0.863 (0.828 to 0.885) |
| real | 256 | 0.820 (0.818 to 0.821) | 0.807 (0.793 to 0.843) |
| real | 1,000 | 0.875 (0.873 to 0.877) | 0.879 (0.838 to 0.899) |
| real | 1,024 | 0.848 (0.844 to 0.850) | 0.842 (0.814 to 0.876) |
| real | 4,096 | 0.872 (0.870 to 0.880) | 0.884 (0.850 to 0.909) |
| real | 10,080 | 0.906 (0.900 to 0.915) | 0.908 (0.883 to 0.924) |
| real | 16,384 | 0.910 (0.893 to 0.922) | 0.928 (0.870 to 0.976) |
| real | 65,536 | 0.936 (0.918 to 0.944) | 0.971 (0.919 to 0.990) |
| real | 262,144 | 0.933 (0.926 to 0.960) | 0.973 (0.933 to 1.010) |
| real | 2^20 | 1.001 (0.985 to 1.027) | 1.000 (0.968 to 1.078) |
| DCT | 8 | 0.976 (0.969 to 0.983) | 0.985 (0.951 to 1.014) |
| DCT | 64 | 0.908 (0.906 to 0.912) | 0.919 (0.882 to 0.938) |
| DCT | 256 | 0.890 (0.890 to 0.891) | 0.879 (0.860 to 0.910) |
| DCT | 1,000 | 0.916 (0.914 to 0.919) | 0.928 (0.908 to 0.951) |
| DCT | 1,024 | 0.913 (0.910 to 0.916) | 0.897 (0.879 to 0.932) |
| DCT | 4,096 | 0.923 (0.918 to 0.925) | 0.929 (0.894 to 0.942) |
| DCT | 10,080 | 0.932 (0.910 to 0.936) | 0.940 (0.892 to 0.979) |
| DCT | 16,384 | 0.940 (0.911 to 0.949) | 0.934 (0.899 to 0.989) |
| DCT | 65,536 | 0.961 (0.922 to 0.965) | 0.970 (0.919 to 0.992) |
| DCT | 262,144 | 0.980 (0.958 to 1.023) | 0.974 (0.936 to 1.029) |
| DCT | 2^20 | 0.991 (0.981 to 0.999) | 1.010 (0.991 to 1.076) |

Real 1,000 with one thread: 1.48 to 1.29 us. A first version with the copy of the result inline below 64 was 1.2 to
1.45 times slower at N = 2 to 32 (GCC's `rep movsq`); the copy is now a separate function, and N = 2 to 32 match
master (`probe.cpp`, best of 3: N = 4 12 against 11 ns, the others equal).

Raw results: `docs/benchmark-data/2026-12-14-ryzen3900x-linux/rfft-inv-split/` (`ab-inv.csv`, `probe2.cpp`,
`ab2.py`).

Gap snapshot against FFTW after D63 to D71
------------------------------------------

The same run as "Gap snapshot against FFTW after D60 to D62", on master `3c21a7f` (D63 to D71 merged), 2026-12-14.
Ryzen 9 3900X, Linux, GCC 15.2.0, FFTW 3.3.10 (`FFTW_MEASURE`). One process per library and thread count,
`--scatter 8 --kinds complex,real,dct --sizes pow2all,smooth,prime --input fresh,resident`; one thread pinned to one
core, 12 threads not pinned. FFTW's processes took 36 minutes (1 thread) and 50 minutes (12 threads); OTFFT's
2 minutes and under 1 minute.

**A snapshot, not a basis for decisions:** one process per library, so single cases can be off by 10 to 20% (D53,
D55).

OTFFT-avx2 / FFTW-measure, fresh / resident; bold: 1.10 or more. Lengths from 1,000:

| kind | N | 1 thread | 12 threads |
| --- | ---: | --- | --- |
| complex | 1,000 | 0.95 / 0.98 | 0.15 / 0.19 |
| complex | 1,009 | 0.57 / 0.56 | 0.22 / 0.21 |
| complex | 1,024 | **1.03 / 1.12** | 0.22 / 0.21 |
| complex | 2,048 | 0.99 / 1.00 | 0.22 / 0.31 |
| complex | 3,000 | 1.03 / 1.03 | 0.34 / 0.53 |
| complex | 4,096 | 0.91 / 0.90 | 0.34 / 0.55 |
| complex | 8,192 | 0.93 / 0.92 | 0.42 / 0.77 |
| complex | 10,007 | 0.40 / 0.39 | 0.36 / 0.36 |
| complex | 10,080 | 0.91 / 0.92 | 0.51 / 0.95 |
| complex | 16,384 | 0.68 / 0.66 | 0.51 / 1.09 |
| complex | 32,768 | 0.93 / 1.00 | **1.02 / 2.66** |
| complex | 65,536 | 0.77 / 0.74 | 0.69 / 1.05 |
| complex | 100,000 | 0.85 / 0.84 | **0.97 / 1.75** |
| complex | 100,003 | 0.46 / 0.45 | 0.54 / 0.52 |
| complex | 131,072 | 0.88 / 0.91 | **0.91 / 1.83** |
| complex | 262,144 | **1.07 / 1.12** | **0.93 / 1.15** |
| complex | 524,288 | 0.74 / 0.85 | **0.80 / 1.52** |
| complex | 1,000,000 | 0.95 / 1.03 | 0.93 / 0.69 |
| complex | 1,048,576 | 0.80 / 0.81 | 0.83 / 0.77 |
| complex | 2,097,152 | 0.79 / 0.77 | 0.86 / 0.83 |
| complex | 4,194,304 | 0.82 / 0.80 | 0.75 / 0.67 |
| complex | 8,388,608 | 0.94 / 0.93 | 0.69 / 0.65 |
| complex | 16,777,216 | 0.87 / 0.86 | 0.53 / 0.43 |
| dct | 1,000 | 0.46 / 0.46 | 0.11 / 0.11 |
| dct | 1,024 | 0.45 / 0.45 | 0.19 / 0.18 |
| dct | 2,048 | 0.47 / 0.46 | 0.28 / 0.25 |
| dct | 3,000 | 0.48 / 0.46 | 0.21 / 0.20 |
| dct | 4,096 | 0.46 / 0.44 | 0.32 / 0.31 |
| dct | 8,192 | 0.52 / 0.51 | 0.36 / 0.34 |
| dct | 10,080 | 0.30 / 0.29 | 0.34 / 0.30 |
| dct | 16,384 | 0.18 / 0.17 | 0.22 / 0.21 |
| dct | 32,768 | 0.22 / 0.21 | 0.29 / 0.28 |
| dct | 65,536 | 0.30 / 0.29 | 0.31 / 0.30 |
| dct | 100,000 | 0.27 / 0.26 | 0.32 / 0.31 |
| dct | 131,072 | 0.26 / 0.25 | 0.33 / 0.32 |
| dct | 262,144 | 0.36 / 0.33 | 0.50 / 0.44 |
| dct | 524,288 | 0.53 / 0.50 | 0.51 / 0.49 |
| dct | 1,000,000 | 0.61 / 0.61 | 0.62 / 0.60 |
| dct | 1,048,576 | 0.59 / 0.58 | 0.41 / 0.34 |
| dct | 2,097,152 | 0.57 / 0.56 | 0.50 / 0.47 |
| dct | 4,194,304 | 0.56 / 0.55 | 0.58 / 0.55 |
| dct | 8,388,608 | 0.57 / 0.56 | 0.58 / 0.59 |
| dct | 16,777,216 | 0.63 / 0.62 | 0.66 / 0.64 |
| real | 1,000 | 0.93 / 0.93 | 0.15 / 0.17 |
| real | 1,024 | 0.95 / 0.95 | 0.14 / 0.20 |
| real | 2,048 | 0.99 / 1.00 | 0.24 / 0.32 |
| real | 3,000 | 1.00 / 0.98 | 0.25 / 0.46 |
| real | 4,096 | 0.92 / 0.93 | 0.30 / 0.45 |
| real | 8,192 | **1.13 / 1.14** | 0.42 / 0.74 |
| real | 10,080 | 0.96 / 0.95 | 0.39 / 0.77 |
| real | 16,384 | 0.95 / 0.94 | 0.46 / 0.89 |
| real | 32,768 | 0.95 / 0.94 | **0.62 / 1.21** |
| real | 65,536 | 0.90 / 0.87 | **0.88 / 1.95** |
| real | 100,000 | 0.96 / 0.96 | **0.69 / 1.80** |
| real | 131,072 | 0.88 / 0.87 | **0.63 / 1.37** |
| real | 262,144 | 1.02 / 1.02 | **0.92 / 1.68** |
| real | 524,288 | **1.29 / 1.27** | **0.99 / 1.25** |
| real | 1,000,000 | **1.33 / 1.30** | 0.88 / 0.90 |
| real | 1,048,576 | **1.23 / 1.12** | 0.65 / 0.69 |
| real | 2,097,152 | **1.18 / 1.22** | 0.67 / 0.58 |
| real | 4,194,304 | 1.09 / 1.10 | 0.79 / 0.72 |
| real | 8,388,608 | 1.01 / 1.02 | 0.76 / 0.72 |
| real | 16,777,216 | **1.09 / 1.13** | 0.68 / 0.63 |

**What D63 to D71 changed** (against the snapshot of 2026-12-13; FFTW's own times moved within 6% in these rows):

*   One thread, complex 2^23 and 2^24 (D63): 1.39 / 1.42 to 0.94 / 0.93 and 1.35 / 1.38 to 0.87 / 0.86; real 2^24
    1.51 / 1.55 to 1.09 / 1.13; DCT 2^24 0.74 to 0.63.
*   One thread, mixed lengths (D64, D65, D68): complex 480 1.20 / 1.33 to 0.93 / 1.02, 1,000 1.24 / 1.30 to 0.95 /
    0.98, 3,000 1.27 / 1.29 to 1.03 / 1.03, 10,080 1.10 / 1.11 to 0.91 / 0.92, 100,000 1.02 / 1.04 to 0.85 / 0.84,
    1,000,000 1.05 / 1.16 to 0.95 / 1.03. OTFFT's times 0.76 to 0.91 of the last snapshot's.
*   One thread, real FFT (D64 to D68): 1,000 1.22 / 1.24 to 0.93 / 0.93, 2,048 1.11 / 1.13 to 0.99 / 1.00, 3,000
    1.29 / 1.28 to 1.00 / 0.98, 4,096 1.11 / 1.13 to 0.92 / 0.93, 10,080 1.27 / 1.29 to 0.96 / 0.95, 16,384 1.14 /
    1.10 to 0.95 / 0.94, 100,000 1.19 / 1.21 to 0.96 / 0.96; 128 and 256 from 0.92 to 1.00 to 0.76 to 0.82. The DCT
    from 32 to 16,384 is 5 to 20% faster than in the last snapshot.
*   12 threads: complex 10,080 resident 1.16 to 0.95, real 10,080 1.20 to 0.77 and 16,384 1.11 to 0.89 (serial
    code, as with one thread). Real 524,288 resident 1.76 to 1.25 with OTFFT's time 24% lower; that is more than
    D66 explains and rests on one process.
*   D71 (the inverse real FFT) is not in this table: `otfft_bench` times forward functions only.
*   Lengths with a ratio of 1.10 or more, all lengths and both inputs: 29 to 12 with one thread, 17 to 14 with 12
    threads.

**One thread, open:** real 2^19 to 2^21 (1.12 to 1.29) and 1,000,000 (1.33), the split after the inner FFT;
real 480 (1.18) and 8,192 (1.13 / 1.14, the DIT class that keeps its copy, D67); real 2^24 (1.13 resident),
complex 1,024 (1.12 resident) and 262,144 (1.07 / 1.12). Below 1,000: real 4 and 8 (1.27 to 1.39) and DCT 8 (1.74 /
2.13), unchanged.

**12 threads, open:** the middle lengths with a resident input only: complex 32,768 (2.66), 131,072 (1.83),
100,000 (1.75), 524,288 (1.52) and 262,144 (1.15); real 65,536 (1.95), 100,000 (1.80), 262,144 (1.68), 131,072
(1.37), 524,288 (1.25) and 32,768 (1.21). With a fresh input all are below 1.10. Every length from 2^20 stays
closed (complex 0.43 to 0.93, real 0.58 to 0.90, DCT 0.34 to 0.66).

Raw results: `docs/benchmark-data/2026-12-14-ryzen3900x-linux/fftw-snapshot/` (`LIBRARY-tT.csv`; the one-thread logs).

Snapshot on the Core Ultra 7 268V, WSL2 and Windows
----------------------------------------------------

The method of "Gap snapshot against FFTW after D63 to D71" on the notebook of "Second CPU: Core Ultra 7 268V", 2026-12-15, master
`a5c21c2` (D75 to D78 merged). Intel Core Ultra 7 268V (4 performance and 4 efficiency cores, no SMT, 12 MiB L3), on
mains power, Windows 11, power plan "Ultimate Performance", the notebook otherwise idle. Two builds, details in
`machine.txt` of the raw data:

*   **WSL2:** Ubuntu 26.04, GCC 15.2.0, FFTW 3.3.10 (`FFTW_MEASURE`). One process per library and thread count,
    `--scatter 8 --kinds complex,real,dct --sizes pow2all,smooth,prime --input fresh,resident`; one thread pinned with
    `taskset -c 2` inside the virtual machine, 8 threads not pinned. FFTW's processes took 29 minutes (1 thread) and 21
    minutes (8 threads); OTFFT-avx2's 1.8 minutes and 32 s.
*   **Windows:** native, MSVC (toolset 14.52), no FFTW. One process for all libraries; one thread on CPU 2 at high
    priority, 8 threads not pinned; `--scatter` is Linux only.

**A snapshot, not a basis for decisions:** one process per library, so single cases can be off by 10 to 20% (D53,
D55). WSL2 is a virtual machine and adds more: the 8-thread numbers in particular swing from run to run (the
2026-12-02 runs of "Core Ultra 7 268V: OTFFT and FFTW on WSL2" showed the same).

**Result on this CPU, which is different from the Ryzen's:** with one thread OTFFT's AVX2 backend is slower than FFTW
here at most lengths, not faster.

*   **Complex, one thread, data in the cache:** the OTFFT / FFTW ratio is 0.97 to 1.46 from 1,024 up (primes left out),
    median 1.18 over all lengths from 64; 1.3 to 1.5 at 4,096, 65,536 and 262,144. At primes (Bluestein) it is 0.51
    to 0.84. The Ryzen: 0.74 to 1.12.
*   **Real, one thread:** 0.93 to 1.78, median 1.33 (the Ryzen: slowest 1.33).
*   **DCT-II, one thread:** 0.34 to 0.84, median 0.57: faster than FFTW everywhere, as on the Ryzen.
*   **Eight threads:** the DCT-II is faster than FFTW from 2^20 (0.38 to 0.74). Complex is mixed there (0.44 to 1.39:
    faster at 2^20, 2^23, 2^24 and 1,000,000, slower at 2^21 and 2^22 with the data in the cache), real is 0.58 to
    1.32. Below 2^20 the complex ratios swing between 0.13 and 9.7 (262,144: 5.93 resident, 3.67 fresh; 65,536: 1.12
    resident, 9.67 fresh), so no length-by-length reading of the 8-thread columns is safe here.
*   **Backends, one thread, complex, resident:** SSE2 takes 1.4 to 1.6 times the AVX2 time at 4,096 and 2^20; AVX takes
    0.99 to 1.14 times the AVX2 time from 1,024 to 2^24.
*   **Against PocketFFT,** one thread, complex pow2 from 64: OTFFT-avx2 is 2.5 to 10 times faster.
*   **Windows, MSVC** (OTFFT with the default backend, one thread, resident): 1.01 times the WSL AVX2 time at 1,024,
    1.10 at 65,536, 0.95 at 2^20 and 0.91 at 2^24, so GCC and MSVC are close.

Time of one transform, one thread, complex FFT, data in the cache (WSL2, microseconds):

| N | OTFFT-avx2 | FFTW | PocketFFT |
| ---: | ---: | ---: | ---: |
| 1,024 | 1.0 | 0.9 | 5.4 |
| 65,536 | 237 | 178 | 954 |
| 1,048,576 | 8,401 | 7,183 | 24,010 |
| 16,777,216 | 168,589 | 146,081 | 428,128 |

OTFFT-avx2 / FFTW-measure (WSL2), fresh / resident; bold: 1.10 or more. Lengths from 1,000:

| kind | N | 1 thread | 8 threads |
| --- | ---: | --- | --- |
| complex | 1,000 | 0.91 / 0.94 | 0.13 / 0.16 |
| complex | 1,009 | 0.63 / 0.62 | 0.23 / 0.32 |
| complex | 1,024 | 0.95 / **1.11** | 0.17 / 0.21 |
| complex | 2,048 | **1.11** / **1.12** | 0.27 / 0.45 |
| complex | 3,000 | **1.22** / **1.19** | 0.37 / 0.59 |
| complex | 4,096 | **1.32** / **1.40** | 0.60 / 0.99 |
| complex | 8,192 | **1.36** / **1.36** | 0.67 / **1.44** |
| complex | 10,007 | 0.51 / 0.54 | 0.34 / 0.34 |
| complex | 10,080 | **1.28** / **1.30** | 0.85 / 0.01 |
| complex | 16,384 | 1.09 / 1.07 | 0.85 / **1.56** |
| complex | 32,768 | 1.02 / 0.97 | 1.02 / **1.82** |
| complex | 65,536 | **1.32** / **1.33** | **9.67** / **1.12** |
| complex | 100,000 | **1.15** / **1.25** | 0.85 / **1.12** |
| complex | 100,003 | 0.84 / 0.77 | 0.51 / 0.50 |
| complex | 131,072 | 1.07 / **1.18** | 0.81 / **1.12** |
| complex | 262,144 | **1.41** / **1.46** | **3.67** / **5.93** |
| complex | 524,288 | **1.24** / **1.23** | **2.93** / **3.26** |
| complex | 1,000,000 | 0.96 / 1.00 | 0.83 / 0.83 |
| complex | 1,048,576 | **1.14** / **1.17** | 0.44 / 0.50 |
| complex | 2,097,152 | **1.24** / **1.26** | 0.83 / **1.29** |
| complex | 4,194,304 | **1.22** / **1.21** | **1.12** / **1.39** |
| complex | 8,388,608 | **1.21** / **1.22** | 0.97 / 0.96 |
| complex | 16,777,216 | **1.15** / **1.15** | 0.82 / 0.85 |
| real | 1,000 | 1.06 / 1.10 | 0.15 / 0.21 |
| real | 1,009 | - / - | - / - |
| real | 1,024 | **1.12** / **1.16** | 0.18 / 0.29 |
| real | 2,048 | **1.17** / **1.29** | 0.23 / 0.29 |
| real | 3,000 | **1.16** / **1.19** | 0.30 / 0.42 |
| real | 4,096 | **1.36** / **1.36** | 0.30 / 0.47 |
| real | 8,192 | **1.60** / **1.71** | 0.80 / 1.00 |
| real | 10,007 | - / - | - / - |
| real | 10,080 | **1.47** / **1.52** | 0.88 / **1.19** |
| real | 16,384 | **1.49** / **1.49** | 1.05 / 1.10 |
| real | 32,768 | **1.29** / **1.33** | **1.10** / 0.39 |
| real | 65,536 | **1.30** / **1.30** | **1.81** / **2.24** |
| real | 100,000 | **1.44** / **1.48** | **1.60** / **2.71** |
| real | 100,003 | - / - | - / - |
| real | 131,072 | **1.71** / **1.78** | **2.12** / **3.59** |
| real | 262,144 | **1.32** / **1.51** | **2.69** / **4.11** |
| real | 524,288 | **1.59** / **1.69** | **1.86** / **1.77** |
| real | 1,000,000 | **1.62** / **1.67** | 0.58 / 0.58 |
| real | 1,048,576 | **1.51** / **1.57** | **1.32** / **1.30** |
| real | 2,097,152 | **1.33** / **1.35** | **1.25** / **1.27** |
| real | 4,194,304 | **1.30** / **1.34** | 0.88 / 0.88 |
| real | 8,388,608 | **1.28** / **1.30** | 1.08 / 0.79 |
| real | 16,777,216 | **1.24** / **1.28** | 0.70 / 0.88 |
| dct | 1,000 | 0.55 / 0.53 | 0.17 / 0.15 |
| dct | 1,009 | - / - | - / - |
| dct | 1,024 | 0.53 / 0.52 | 0.17 / 0.16 |
| dct | 2,048 | 0.57 / 0.58 | 0.22 / 0.21 |
| dct | 3,000 | 0.56 / 0.54 | 0.00 / 0.00 |
| dct | 4,096 | 0.59 / 0.57 | 0.35 / 0.34 |
| dct | 8,192 | 0.78 / 0.78 | 0.47 / 0.42 |
| dct | 10,007 | - / - | - / - |
| dct | 10,080 | 0.52 / 0.50 | 0.49 / 0.46 |
| dct | 16,384 | 0.34 / 0.34 | 0.28 / 0.25 |
| dct | 32,768 | 0.38 / 0.37 | 0.44 / 0.43 |
| dct | 65,536 | 0.52 / 0.49 | 0.51 / 0.51 |
| dct | 100,000 | 0.51 / 0.51 | 0.60 / 0.61 |
| dct | 100,003 | - / - | - / - |
| dct | 131,072 | 0.73 / 0.72 | 0.78 / 0.75 |
| dct | 262,144 | 0.70 / 0.68 | 1.09 / **1.14** |
| dct | 524,288 | 0.77 / 0.73 | **1.66** / 0.76 |
| dct | 1,000,000 | 0.75 / 0.77 | 0.56 / 0.59 |
| dct | 1,048,576 | 0.84 / 0.84 | 0.54 / 0.54 |
| dct | 2,097,152 | 0.74 / 0.73 | 0.58 / 0.57 |
| dct | 4,194,304 | 0.76 / 0.76 | 0.56 / 0.52 |
| dct | 8,388,608 | 0.78 / 0.77 | 0.53 / 0.74 |
| dct | 16,777,216 | 0.72 / 0.72 | 0.44 / 0.38 |

Windows, MSVC, complex FFT, one thread, equivalent MFLOPS (higher is better), resident / fresh:

| N | OTFFT | PocketFFT | KissFFT |
| ---: | ---: | ---: | ---: |
| 256 | 43,450 / 40,579 | 5,089 / 5,001 | 9,274 / 9,121 |
| 4,096 | 26,656 / 23,712 | 6,873 / 5,794 | 10,352 / 9,911 |
| 65,536 | 20,180 / 17,376 | 5,772 / 5,467 | 9,311 / 8,768 |
| 1,048,576 | 13,174 / 12,173 | 5,370 / 5,214 | 2,755 / 2,688 |
| 16,777,216 | 13,144 / 12,403 | 6,100 / 5,905 | 1,592 / 1,577 |

Raw results: `docs/benchmark-data/2026-12-15-coreultra7-268v/` (`wsl/`, `windows/`: `LIBRARY-tT.csv`, the logs;
`machine.txt` lists what each file contains).

DIF8 at 2^15 with several threads (D72)
---------------------------------------

With more than one thread the threaded table gave 2^15 DIT8, which on the Ryzen took about twice the time of DIF8,
the serial table's choice. Ryzen 9 3900X, Linux, GCC 15.2.0, 2026-12-14: master `2350449` against the branch,
`benchmarks/ab.py`, 20 processes per variant and state, `--states scatter,contiguous --max-load 2.5`, `--kinds
complex,real,dct --sizes pow2all --min-n 16384 --max-n 131072 --lib OTFFT-avx2 --input fresh,resident`, with
`--threads 12` and `--threads 4`. 160 processes, all exit 0, 18 minutes.

Ratio of the medians D72 / master, fresh / resident; below 1 is faster; every "faster" row had all 20 processes
of D72 faster than all 20 of master:

| kind | N | threads | scatter | contiguous |
| --- | ---: | ---: | --- | --- |
| complex | 32,768 | 12 | 0.537 / 0.518 | 0.547 / 0.534 |
| complex | 32,768 | 4 | 0.546 / 0.532 | 0.538 / 0.525 |
| real | 65,536 | 12 | 0.620 / 0.605 | 0.639 / 0.628 |
| real | 65,536 | 4 | 0.636 / 0.620 | 0.628 / 0.611 |
| others (complex, real, DCT 16,384 to 131,072) | | 12, 4 | 0.987 to 1.028, same or unclear | |

Complex 32,768 with 12 threads, resident: 166 to 84 us (FFTW in the last snapshot: 64 us, so about 1.3 instead of
2.66). Real 65,536: 196 to 119 us (FFTW about 100 us).

Probe at 2^15 (`probe.cpp`, tuning files, median of blocks of 20 calls, us), 12 threads: DIF4 94, DIT4 95, DIF8 82,
DIT8 162, DIF16 196, DIT16 196, SixStep 136. With 2 to 24 threads DIT8 160 to 168, DIF8 80 to 89. Over 64 input
offsets (`offset-map.txt`, one thread, steps of 64 bytes): DIT8 86 to 101 us and 164 us at one offset, DIF8 73 to
94 us.

Raw results: `docs/benchmark-data/2026-12-14-ryzen3900x-linux/threaded-2p15/` (`summary-t12.md`, `summary-t4.md`,
the process CSVs, `probe.cpp`, `offset-map.txt`).

Algorithm tables of the NEON backend (D83)
------------------------------------------

Until now the NEON backend used the tables and the buffer distance measured on x86 CPUs. Apple M4 (4 performance and
6 efficiency cores, 16 KB pages), macOS 27.3, Apple clang 21, on mains power, 2026-12-16. FFTW was not measured.

**Work buffer distance** (`probe.cpp`, the algorithm classes called directly, one thread 2^8 to 2^22 and 4 and 10
threads 2^15 to 2^22): time relative to the best distance of the same class and length, geometric mean / worst.

| distance, bytes | 1 thread | 4 threads | 10 threads |
| ---: | ---: | ---: | ---: |
| 0 | 1.07 / 1.29 | 1.07 / 1.31 | 1.07 / 1.37 |
| 1728 (before) | 1.04 / 1.28 | 1.04 / 1.29 | 1.05 / 1.34 |
| 4096 | 1.01 / 1.05 | 1.01 / 1.07 | 1.02 / 1.24 |
| 5824 | 1.01 / 1.06 | 1.01 / 1.06 | 1.02 / 1.22 |
| 8192 | 1.02 / 1.06 | 1.02 / 1.14 | 1.02 / 1.14 |
| **9920** | 1.01 / 1.06 | 1.01 / 1.06 | 1.01 / 1.07 |
| 12288 | 1.01 / 1.06 | 1.01 / 1.08 | 1.01 / 1.08 |

The distance counts modulo 16 KB here: 1728 and 9920 are the same modulo 4096 but not equally fast.

**Powers of two**, the fastest class (2 or 3 processes per thread count; the classes within 2% of it in brackets):

| log2 N | 1 thread | 2 | 3 | 4 | 6 | 8 | 10 |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 15 | DIF4 | SixStep | SixStep | SixStep | DIF4 | DIF4 | DIF4 |
| 16 | DIF4 (DIT4) | DIT4 | DIT4 | DIT4 | TwoPhase | TwoPhase | TwoPhase |
| 17 | DIF4 | DIT4 | DIT4 | DIT4 (DIF8, SixStep) | DIF8 (SixStep) | SixStep | SixStep |
| 18 | DIF4 (DIT4) | DIF4 (DIT4) | DIF4 (DIT4) | DIF4 (DIT4) | DIF4 (DIT4) | DIF4 (DIT4) | DIF4 (DIT4) |
| 19 | DIT4 (DIF4) | DIT4 (DIF4) | DIT4 (DIF4) | DIT4 (DIF4) | DIT4 (DIF4) | DIF4 (DIT4) | DIT4 |
| 20 | DIF4 (DIT4) | DIT8 (DIF4) | DIT8 | DIT8 | DIT8 (DIF8) | TwoPhase (SixStep) | TwoPhase (SixStep) |
| 21 | DIF4 | DIT8 | DIT8 | DIT8 (DIF8) | TwoPhase | TwoPhase | TwoPhase |
| 22 | DIT4 (DIF4) | DIT8 (DIF8) | DIT8 | TwoPhase | SixStep (TwoPhase) | TwoPhase (SixStep) | TwoPhase |
| 23 | DIT4 (DIF4) | DIT8 (DIF8) | DIT8 (DIF8) | TwoPhase (DIT16) | TwoPhase | TwoPhase | TwoPhase |
| 24 | DIT4 (DIF4) | DIT8 (DIF8) | SixStep (DIT8, DIF8) | SixStep | SixStep | TwoPhase (SixStep) | TwoPhase (SixStep) |

With one thread TwoPhase took 1.8 to 2.4 times and FourStep 1.6 to 2.3 times as long as the fastest class from 2^16.
The tables of D83 are at most 1.13x from the fastest class with 2, 3 and 4 threads and 1.09x with 6, 8 and 10.

**Other lengths**, time of TwoPhaseMixed / time of the mixed radix class (`probe2.cpp`, distance 9920, two processes):

| N | 2 threads | 3 | 4 | 6 | 8 | 10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20,000 | 1.21 | 1.06 | 0.86 | 1.29 | 1.61 | 1.89 |
| 30,000 | 1.01 | 0.83 | 0.64 | 0.95 | 0.99 | 1.26 |
| 49,152 | 1.00 | 0.76 | 0.58 | 0.80 | 0.84 | 0.88 |
| 60,000 | 0.92 | 0.70 | 0.53 | 0.70 | 0.67 | 0.77 |
| 120,000 | 0.88 | 0.63 | 0.47 | 0.56 | 0.51 | 0.58 |
| 300,000 | 0.74 | 0.52 | 0.38 | 0.42 | 0.35 | 0.35 |
| 393,216 | 1.10 | 0.75 | 0.57 | 0.55 | 0.46 | 0.45 |
| 500,000 | 0.77 | 0.53 | 0.41 | 0.42 | 0.36 | 0.37 |
| 600,000 | 1.20 | 1.09 | 1.01 | 0.90 | 0.89 | 0.81 |
| 786,432 | 1.35 | 1.17 | 1.16 | 1.02 | 0.83 | 0.82 |
| 1,000,000 | 0.99 | 0.78 | 0.70 | 0.80 | 0.61 | 0.61 |
| 4,000,000 | 1.02 | 0.75 | 0.64 | 0.63 | 0.51 | 0.48 |

With one thread it took 1.2 to 2.1 times as long at every length. The mixed radix class starts its own threads at 2^19.

**Before and after**, master `7cb4f8e` against the branch, `benchmarks/ab.py`, 5 processes per variant, `--kinds
complex,real,dct --sizes pow2all,smooth --min-n 256 --max-n 8388608 --lib OTFFT --input fresh,resident`. Time of the
branch in us, resident input, and in brackets the ratio branch / master (below 1 is faster). Complex FFT:

| N | 1 thread | 2 threads | 4 threads | 8 threads | 10 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1.21 (1.00) | 1.21 (1.00) | 1.21 (1.00) | 1.21 (1.00) | 1.21 (1.00) |
| 4,096 | 6.61 (0.88) | 6.6 (0.87) | 6.61 (0.87) | 6.61 (0.88) | 6.69 (0.89) |
| 16,384 | 38 (0.90) | 37.9 (0.90) | 37.8 (0.89) | 37.9 (0.90) | 38 (0.90) |
| 32,768 | 90.7 (0.94) | 75.3 (0.57) | 57 (0.43) | 90.3 (0.68) | 90.3 (0.68) |
| 65,536 | 189 (0.65) | 152 (0.52) | 124 (0.44) | 140 (0.51) | 161 (0.56) |
| 100,000 | 317 (1.00) | 286 (0.90) | 176 (0.56) | 199 (0.63) | 220 (0.69) |
| 131,072 | 441 (0.75) | 269 (0.48) | 203 (0.39) | 233 (0.44) | 248 (0.47) |
| 262,144 | 832 (0.52) | 487 (0.46) | 336 (0.51) | 380 (0.57) | 454 (0.64) |
| 524,288 | 1,995 (0.57) | 1,092 (0.43) | 799 (0.47) | 903 (0.48) | 950 (0.44) |
| 1,000,000 | 4,610 (0.99) | 3,251 (1.00) | 2,003 (0.67) | 1,662 (0.64) | 1,591 (0.63) |
| 1,048,576 | 4,608 (0.65) | 3,414 (0.66) | 2,450 (0.81) | 2,248 (1.00) | 2,150 (0.96) |
| 2,097,152 | 12,040 (0.82) | 7,605 (0.70) | 6,246 (0.87) | 5,152 (0.71) | 4,733 (0.62) |
| 4,194,304 | 24,090 (0.59) | 17,900 (0.74) | 15,890 (1.03) | 11,280 (1.01) | 10,070 (0.91) |
| 8,388,608 | 54,160 (0.64) | 36,880 (0.67) | 33,010 (0.93) | 23,490 (0.83) | 21,860 (0.79) |

Real FFT:

| N | 1 thread | 2 threads | 4 threads | 8 threads | 10 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 0.754 (0.96) | 0.754 (0.96) | 0.755 (0.96) | 0.757 (0.96) | 0.761 (0.97) |
| 4,096 | 3.56 (0.80) | 3.56 (0.81) | 3.56 (0.81) | 3.57 (0.81) | 3.62 (0.83) |
| 16,384 | 23.1 (0.92) | 23 (0.92) | 22.9 (0.92) | 22.9 (0.91) | 23 (0.92) |
| 32,768 | 52.6 (0.93) | 52.4 (0.94) | 52.5 (0.94) | 52.3 (0.93) | 52.5 (0.94) |
| 65,536 | 125 (0.99) | 115 (0.66) | 94.6 (0.54) | 126 (0.72) | 126 (0.71) |
| 100,000 | 194 (1.00) | 194 (1.00) | 113 (0.58) | 146 (0.75) | 172 (0.88) |
| 131,072 | 322 (0.99) | 222 (0.87) | 184 (0.60) | 174 (0.66) | 185 (0.73) |
| 262,144 | 638 (0.89) | 416 (0.61) | 336 (0.49) | 381 (0.60) | 385 (0.57) |
| 524,288 | 1,131 (0.60) | 757 (0.60) | 603 (0.69) | 660 (0.76) | 736 (0.81) |
| 1,000,000 | 2,333 (0.99) | 1,867 (0.80) | 1,192 (0.51) | 993 (0.43) | 1,002 (0.43) |
| 1,048,576 | 2,716 (0.65) | 1,589 (0.57) | 1,161 (0.58) | 1,267 (0.58) | 1,405 (0.55) |
| 2,097,152 | 6,280 (0.73) | 4,827 (0.81) | 3,654 (0.95) | 2,903 (0.91) | 2,803 (0.89) |
| 4,194,304 | 14,390 (0.80) | 10,250 (0.79) | 8,448 (0.90) | 6,607 (0.73) | 6,076 (0.63) |
| 8,388,608 | 30,950 (0.68) | 24,000 (0.82) | 20,640 (1.03) | 14,350 (0.91) | 12,990 (0.84) |

*   Geometric mean of the ratios over the 22 lengths, resident input, with 1 / 2 / 4 / 8 / 10 threads: complex 0.82 /
    0.77 / 0.75 / 0.79 / 0.78, real 0.88 / 0.84 / 0.79 / 0.82 / 0.82, DCT 0.92 / 0.88 / 0.87 / 0.87 / 0.88.
*   The DCT of 131,072 with one thread came out 1.23x slower. With 25 processes it is 1.02 (0.84 to 1.15) and 1.09 with
    a fresh input; the real FFT there is 0.91 and, with a fresh input, 1.25 (1.05 to 1.29, so a loss in this run). In
    both versions a process is either fast or about 1.3x slower at this length (real FFT 0.25 or 0.34 ms), so the
    medians move with the share of slow processes; whether the new distance makes slow ones more likely is open. The
    algorithm is the same before and after.
*   The DCT of 256 and several transforms of 480 came out 1.04x to 1.09x slower with 4 to 10 threads; with 15 processes
    (10 threads) they are the same (0.99 to 1.01).
*   Slower: `createBluesteinFFT(100000)` with 2 threads, 1.08x (0.57 with 4 threads, 0.64 with 8).
*   **Threads:** from 2^15 to 2^19 the complex FFT is fastest with 4 threads, the number of performance cores. With 10
    threads it takes 1.2 to 1.6 times as long. 8 and 10 threads are faster than 4 from about 2^20.
*   Against PocketFFT with one thread the complex FFT takes 0.34 to 0.71 of the time from N = 1,000.

Raw results: `docs/benchmark-data/2026-12-16-apple-m4/` (`README.txt` lists the files).

Apple M4 against Accelerate and FFTW (D89)
------------------------------------------

`otfft_bench` on an Apple M4 (4 performance and 6 efficiency cores), macOS 27.3, Apple clang 21, on mains power,
2026-12-16. OTFFT is master `ef1111e` (NEON backend). The macOS release library was not used. FFTW is 3.3.10, built with
`--enable-neon --enable-openmp --enable-armv8-cntvct-el0 --build=aarch64-apple-darwin`, `-O3 -mcpu=native`, and planned with
`FFTW_MEASURE` and no time limit. Each value is the median of 3 processes, in microseconds, resident input (lower is
better).

Accelerate (vDSP) keeps real and imaginary parts in two arrays, so it is listed twice:

*   `Accelerate`: the data layout of the other libraries on both sides. The time includes Apple's conversion
    functions (`vDSP_ctozD`, `vDSP_ztocD`). This is what a program with `std::complex` data gets.
*   `Accelerate-split`: vDSP's own layout on both sides, the transform alone.

It has no double precision DCT, and of the lengths here other than powers of two it supports only 480.

**Complex FFT, one thread**

| N | OTFFT | FFTW | Accelerate | Accelerate-split | PocketFFT | KissFFT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.049 | 0.050 | 0.080 | 0.058 | 0.512 | 0.223 |
| 256 | 0.237 | 0.237 | 0.345 | 0.270 | 1.19 | 0.834 |
| 480 | 0.707 | 0.555 | 1.18 | 1.04 | 1.81 | 1.82 |
| 1,000 | 1.84 | 1.41 | – | – | 3.83 | 3.68 |
| 1,024 | 1.21 | 1.16 | 1.65 | 1.32 | 3.62 | 3.62 |
| 3,000 | 6.54 | 4.87 | – | – | 12.4 | 12.5 |
| 4,096 | 6.59 | 6.53 | 8.22 | 6.42 | 16.3 | 17.4 |
| 10,080 | 25.9 | 20.5 | – | – | 41.5 | 89.7 |
| 16,384 | 37.9 | 38.7 | 50.5 | 39.9 | 106 | 82.6 |
| 65,536 | 186 | 177 | 285 | 243 | 445 | 395 |
| 100,000 | 316 | 280 | – | – | 522 | 604 |
| 131,072 | 433 | 400 | 627 | 555 | 1,311 | 1,164 |
| 262,144 | 827 | 839 | 1,301 | 1,151 | 2,798 | 2,139 |
| 524,288 | 2,017 | 2,288 | 2,796 | 2,485 | 5,001 | 5,180 |
| 1,000,000 | 4,557 | 5,080 | – | – | 6,498 | 10,533 |
| 1,048,576 | 4,432 | 6,412 | 5,801 | 5,126 | 11,926 | 12,707 |
| 2,097,152 | 10,865 | 12,435 | 13,863 | 12,119 | 25,747 | 44,548 |
| 4,194,304 | 23,950 | 30,788 | 29,106 | 24,748 | 52,134 | 92,660 |

**Real FFT, one thread**

| N | OTFFT | FFTW | Accelerate | Accelerate-split | PocketFFT | KissFFT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.036 | 0.030 | 0.063 | 0.050 | 0.487 | 0.208 |
| 256 | 0.190 | 0.166 | 0.223 | 0.185 | 0.842 | 0.703 |
| 480 | 0.407 | 0.328 | 0.652 | 0.583 | 1.36 | 0.961 |
| 1,000 | 0.985 | 0.842 | – | – | 2.60 | 1.95 |
| 1,024 | 0.754 | 0.707 | 0.973 | 0.825 | 2.47 | 2.76 |
| 3,000 | 3.45 | 2.75 | – | – | 7.29 | 6.47 |
| 4,096 | 3.56 | 3.45 | 4.69 | 3.85 | 9.86 | 12.7 |
| 10,080 | 14.6 | 11.2 | – | – | 35.9 | 47.0 |
| 16,384 | 23.1 | 18.4 | 23.7 | 18.8 | 51.4 | 59.2 |
| 65,536 | 127 | 92.5 | 141 | 123 | 224 | 276 |
| 100,000 | 194 | 149 | – | – | 344 | 302 |
| 131,072 | 266 | 198 | 311 | 274 | 542 | 436 |
| 262,144 | 685 | 427 | 682 | 615 | 1,011 | 1,224 |
| 524,288 | 1,132 | 906 | 1,430 | 1,262 | 2,380 | 2,301 |
| 1,000,000 | 2,325 | 1,822 | – | – | 3,797 | 3,995 |
| 1,048,576 | 2,710 | 1,965 | 3,042 | 2,723 | 4,668 | 5,763 |
| 2,097,152 | 6,280 | 4,897 | 6,304 | 5,598 | 11,883 | 13,913 |
| 4,194,304 | 14,230 | 13,152 | 14,936 | 13,096 | 24,143 | 46,865 |

**DCT-II, one thread**

| N | OTFFT | FFTW | PocketFFT |
| ---: | ---: | ---: | ---: |
| 64 | 0.062 | 0.078 | 0.683 |
| 256 | 0.291 | 0.326 | 1.29 |
| 480 | 0.595 | 0.665 | 2.07 |
| 1,000 | 1.37 | 1.55 | 3.87 |
| 1,024 | 1.18 | 1.42 | 3.76 |
| 3,000 | 5.11 | 5.24 | 11.0 |
| 4,096 | 5.75 | 6.99 | 13.6 |
| 10,080 | 20.4 | 24.5 | 51.0 |
| 16,384 | 31.6 | 42.3 | 65.4 |
| 65,536 | 160 | 211 | 287 |
| 100,000 | 247 | 374 | 426 |
| 131,072 | 408 | 439 | 682 |
| 262,144 | 778 | 889 | 1,333 |
| 524,288 | 1,427 | 2,229 | 2,694 |
| 1,000,000 | 3,055 | 4,957 | 4,611 |
| 1,048,576 | 3,809 | 4,691 | 5,450 |
| 2,097,152 | 8,647 | 10,589 | 13,121 |
| 4,194,304 | 19,038 | 23,548 | 28,865 |

**Complex FFT, several threads**: OTFFT's time, and OTFFT time / time of the other library (below 1: OTFFT is faster).
FFTW uses the same number of threads, Accelerate always one.

| N | OTFFT, 4 thr. | / FFTW | / Accelerate | OTFFT, 10 thr. | / FFTW | / Accelerate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 55.0 | 1.28 | 0.43 | 92.3 | 1.13 | 0.72 |
| 65,536 | 123 | 1.65 | 0.43 | 162 | 1.66 | 0.57 |
| 100,000 | 173 | 1.71 | – | 232 | 1.86 | – |
| 131,072 | 199 | 1.41 | 0.32 | 248 | 1.44 | 0.40 |
| 262,144 | 335 | 1.16 | 0.26 | 453 | 1.49 | 0.35 |
| 524,288 | 816 | 1.14 | 0.29 | 930 | 1.24 | 0.33 |
| 1,000,000 | 1,939 | 1.12 | – | 1,580 | 1.20 | – |
| 1,048,576 | 2,446 | 1.11 | 0.42 | 2,131 | 0.93 | 0.37 |
| 2,097,152 | 6,132 | 1.46 | 0.44 | 4,524 | 1.06 | 0.33 |
| 4,194,304 | 15,842 | 1.62 | 0.54 | 9,845 | 0.95 | 0.34 |

**Real FFT and DCT-II, several threads**: OTFFT time / time of the other library.

| N | real, 4 thr.: / FFTW | / Accelerate | real, 10 thr.: / FFTW | / Accelerate | DCT, 4 thr.: / FFTW | DCT, 10 thr.: / FFTW |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 1.33 | 0.93 | 1.00 | 0.93 | 0.96 | 0.52 |
| 65,536 | 1.58 | 0.63 | 1.52 | 0.88 | 1.02 | 0.89 |
| 100,000 | 1.41 | – | 1.74 | – | 0.60 | 0.65 |
| 131,072 | 1.80 | 0.59 | 1.46 | 0.59 | 1.09 | 0.97 |
| 262,144 | 1.68 | 0.48 | 1.59 | 0.56 | 1.03 | 1.00 |
| 524,288 | 1.50 | 0.42 | 1.63 | 0.52 | 0.82 | 0.84 |
| 1,000,000 | 1.31 | – | 1.09 | – | 0.63 | 0.61 |
| 1,048,576 | 1.17 | 0.38 | 1.30 | 0.46 | 0.69 | 0.78 |
| 2,097,152 | 1.37 | 0.57 | 0.98 | 0.43 | 0.93 | 0.77 |
| 4,194,304 | 1.67 | 0.57 | 1.15 | 0.40 | 1.03 | 0.81 |

*   **Accelerate, one thread.** With interleaved complex data OTFFT takes 0.61 to 0.84 of its time (powers of two from 64
    to 2^22, geometric mean 0.73). Against the transform alone it is 0.72 to 1.16 (mean 0.89); Accelerate is faster there at 4,096
    and 8,192. Real FFT: 0.58 to 1.00 (mean 0.84), and 0.73 to 1.23 (mean 0.99) against the transform alone, so
    the two are equally fast on average.
*   **Accelerate, threads.** vDSP ran on one thread (process CPU time equal to the wall time; checked for the complex FFT
    at every second power of two from 2^6 to 2^24). OTFFT with 4 threads takes 0.26 to 0.54 of its time for the complex FFT from 2^15.
*   **FFTW, one thread.** Complex powers of two: 0.69 to 1.11 (mean 0.98); OTFFT is faster from 2^19. **The real FFT is slower
    than FFTW's**: mean 1.20, and 1.08 to 1.60 from 2^15. The DCT-II is faster at every length (0.64 to 0.93 for
    powers of two). The smooth lengths from 480 to 100,000 are slower (complex 1.13 to 1.34), complex primes faster (0.81 to 0.93).
*   **FFTW, 4 and 10 threads.** From 2^15 FFTW is faster at most lengths: complex mean 1.34 with 4 threads and 1.21 with
    10, real 1.50 and 1.30. The DCT-II is 0.94 and 0.81, OTFFT faster. For short lengths (complex from 256 to 8,192) FFTW's
    planner chose threaded plans that take 15 us or more with 4 threads and 55 us or more with 10, where one thread needs 0.24 to 16 us;
    OTFFT stays on one thread there. A caller of FFTW would plan those lengths with one thread.
*   **PocketFFT and KissFFT.** For the complex FFT from N = 1,000, PocketFFT takes 1.4 to 3.4 times and KissFFT 1.9 to 4.1 times
    as long as OTFFT (powers of two and smooth lengths).
*   **Planning.** FFTW took up to 39 s for one plan (DCT of 1,000,000), OTFFT at most 16 ms.

**How Accelerate was called.** In place, with `vDSP_DFT_ExecuteD`, which Apple's header recommends. Compared with
`vDSP_fft_ziptD` and `vDSP_fft_zriptD` on powers of two from 2^6 it took 0.98 to 1.05 (complex) and 0.94 to 1.02 (real) of the time.
The distance between the two arrays matters: with none, so that they lie a power of two apart, it was up to 1.46x
slower than with 8 KB + 576 bytes (the fastest of the three distances tried), which the benchmark uses.

**Limits.** One machine, 3 processes; other programs were running (load average 2 to 5). In 95 of the 2,250 cases
(both input modes) the slowest process took over 1.1 times as long as the fastest, at most 1.35 (real FFT of
131,072). FFTW was built by hand, not the Homebrew package. The inverse transforms were checked but not timed. The
forward real FFT of vDSP gives twice the DFT; the benchmark takes the factor out outside the timed part.

Raw results: `docs/benchmark-data/2026-12-16-apple-m4/libraries/`.

NEON: a work buffer of its own for the FFT inside the real FFT (D90)
--------------------------------------------------------------------

Apple M4, macOS 27.3, Apple clang 21, on mains power, 2026-12-17. The complex FFT of length N/2 inside the real FFT had
its data in one half of the spectrum array and its work area in the other, 8N bytes apart. For N a multiple of 2048
that is distance 0 modulo 16 KB, the slow one of D83.

Master `6b2e943` against the branch, `benchmarks/ab.py`, 5 processes per variant, `--kinds real,dct --sizes
pow2all,smooth --input fresh,resident`. Time of the branch in us, resident input, and in brackets the ratio branch / master (below
1 is faster). The rule does not apply to 4,096, 8,192, 10,080, 100,000 and 1,000,000, nor from 2^20 with 3 or more threads:
the code is the same there.

**Real FFT, forward**

| N | 1 thread | 2 | 3 | 4 | 8 | 10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 3.564 (1.00) | 3.565 (1.00) | 3.558 (1.00) | 3.764 (1.00) | 3.724 (1.00) | 3.707 (1.00) |
| 8,192 | 8.652 (1.00) | 8.615 (0.99) | 8.631 (0.99) | 8.591 (0.99) | 8.635 (0.99) | 8.651 (0.99) |
| 10,080 | 14.64 (1.00) | 14.63 (1.01) | 14.61 (1.00) | 14.63 (1.00) | 15.72 (1.00) | 15.71 (1.00) |
| 16,384 | 22.04 (0.95) | 21.93 (0.95) | 21.97 (0.96) | 21.96 (0.96) | 22.02 (0.96) | 22.04 (0.96) |
| 32,768 | 50.09 (0.96) | 50.32 (0.96) | 50.1 (0.95) | 50.12 (0.96) | 50.21 (0.96) | 50.09 (0.96) |
| 65,536 | 115.5 (0.91) | 106.6 (0.93) | 94.75 (0.91) | 84.5 (0.94) | 115.2 (0.93) | 116.4 (0.94) |
| 100,000 | 194.1 (1.00) | 194.1 (1.00) | 132.1 (1.00) | 113.3 (1.00) | 145.3 (1.00) | 169.8 (1.00) |
| 131,072 | 241.5 (0.74) | 206.5 (0.93) | 185.9 (0.95) | 183 (0.99) | 170.6 (0.99) | 183.2 (0.98) |
| 262,144 | 539.3 (0.79) | 375.4 (0.91) | 333.1 (0.93) | 325.4 (0.97) | 351.2 (0.92) | 357.3 (0.93) |
| 524,288 | 1,031 (0.91) | 691.7 (0.91) | 585.6 (0.93) | 582.9 (0.96) | 630 (0.96) | 697.2 (0.94) |
| 1,000,000 | 2,344 (1.00) | 1,888 (1.01) | 1,372 (1.00) | 1,183 (0.98) | 991.4 (1.00) | 1,001 (1.01) |
| 1,048,576 | 2,433 (0.91) | 1,493 (0.94) | 1,254 (1.00) | 1,166 (1.00) | 1,277 (1.00) | 1,401 (1.00) |
| 2,097,152 | 5,726 (0.91) | 4,423 (0.92) | 3,902 (1.01) | 3,635 (0.99) | 2,850 (1.00) | 2,780 (1.00) |
| 4,194,304 | 14,057 (0.97) | 9,650 (0.94) | 8,733 (0.99) | 8,742 (1.00) | 6,714 (0.99) | 6,208 (1.00) |
| 8,388,608 | 28,771 (0.93) | 22,513 (0.94) | 21,271 (1.00) | 20,642 (1.00) | 14,447 (1.00) | 12,945 (1.00) |

**DCT-II**

| N | 1 thread | 2 | 3 | 4 | 8 | 10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 5.745 (1.00) | 5.76 (1.00) | 5.749 (1.00) | 6.137 (0.99) | 6.186 (1.00) | 6.207 (1.01) |
| 8,192 | 13.05 (1.00) | 13.09 (1.00) | 13.07 (1.00) | 13.01 (1.00) | 13.13 (1.00) | 13.11 (1.00) |
| 10,080 | 20.45 (1.00) | 20.37 (1.00) | 20.36 (1.00) | 20.34 (1.00) | 21.98 (1.00) | 21 (0.98) |
| 16,384 | 30.98 (0.97) | 31.05 (0.97) | 31.07 (0.97) | 31.01 (0.97) | 30.96 (0.97) | 31 (0.97) |
| 32,768 | 67.84 (0.97) | 67.98 (0.97) | 67.95 (0.97) | 67.94 (0.97) | 68.01 (0.97) | 68.05 (0.97) |
| 65,536 | 150 (0.94) | 141.1 (0.94) | 129.5 (0.93) | 123.2 (0.97) | 151.5 (0.95) | 151.8 (0.95) |
| 100,000 | 247 (1.00) | 246.7 (1.00) | 191.2 (1.00) | 172.9 (1.00) | 212.1 (1.00) | 236.9 (1.00) |
| 131,072 | 312.2 (0.97) | 276 (0.95) | 255.9 (0.96) | 256.8 (0.98) | 256.5 (0.99) | 284.2 (0.99) |
| 262,144 | 672.5 (0.87) | 516.5 (0.91) | 475.8 (0.93) | 491.5 (0.98) | 511.1 (0.94) | 518 (0.95) |
| 524,288 | 1,319 (0.92) | 993.1 (0.95) | 877.8 (0.95) | 919.7 (0.99) | 966.3 (1.01) | 1,021 (0.96) |
| 1,000,000 | 3,077 (1.01) | 2,524 (1.00) | 2,002 (0.99) | 1,864 (1.00) | 1,655 (1.00) | 1,660 (1.00) |
| 1,048,576 | 3,636 (0.94) | 2,345 (0.99) | 1,894 (0.99) | 1,819 (1.00) | 1,976 (1.00) | 2,083 (1.00) |
| 2,097,152 | 8,092 (0.93) | 6,105 (0.95) | 5,258 (1.00) | 5,128 (1.00) | 4,121 (1.00) | 4,002 (1.00) |
| 4,194,304 | 18,977 (0.99) | 13,269 (0.96) | 12,004 (1.00) | 11,796 (1.00) | 9,349 (1.00) | 8,814 (1.00) |
| 8,388,608 | 38,716 (0.95) | 29,343 (0.95) | 27,202 (1.00) | 26,475 (1.00) | 19,677 (1.00) | 18,185 (1.00) |

*   Geometric mean over the lengths of the rule with 1 / 2 / 3 / 4 / 8 / 10 threads: real 0.90 / 0.93 / 0.94 / 0.96 / 0.95 / 0.95, DCT
    0.94 / 0.95 / 0.95 / 0.98 / 0.97 / 0.96. With a fresh input 1 to 3 points less at most.
*   131,072 with one thread varies between processes (see D83): real 0.74 with a resident and 0.95 with a fresh input, DCT 0.97
    and 1.01.
*   `ab.py` called one OTFFT case slower: the DCT of 2^21 with 4 threads and a fresh input (1.08), where the rule does not apply.

**Inverse real FFT**, ratio branch / master (`inverse/probe.cpp`, `inv0`, 5 processes). This run was made **before the
rule was set**, with the buffer on at every length, and is what the rule comes from:

| N | 1 thread | 2 | 4 | 8 | 10 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 1.06 | 1.06 | 1.07 | 1.04 | 1.05 |
| 8,192 | 0.98 | 0.97 | 0.98 | 0.98 | 0.99 |
| 16,384 | 0.96 | 0.96 | 0.97 | 0.96 | 0.96 |
| 32,768 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 |
| 49,152 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 |
| 65,536 | 0.92 | 0.94 | 0.95 | 0.92 | 0.92 |
| 100,000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 131,072 | 0.87 | 0.94 | 0.99 | 0.97 | 0.98 |
| 196,608 | 0.87 | 1.00 | 0.99 | 1.01 | 1.00 |
| 262,144 | 0.79 | 0.91 | 0.97 | 0.94 | 0.94 |
| 524,288 | 0.91 | 0.91 | 0.97 | 0.99 | 0.96 |
| 1,000,000 | 1.03 | 1.04 | 1.05 | 1.05 | 1.04 |
| 1,048,576 | 0.89 | 0.94 | 1.07 | 1.05 | 1.01 |
| 2,097,152 | 0.92 | 0.91 | 1.00 | 1.00 | 1.02 |
| 4,194,304 | 1.02 | 0.95 | 1.00 | 0.98 | 0.99 |
| 8,388,608 | 0.94 | 0.94 | 0.99 | 0.98 | 1.00 |

**Against FFTW and Accelerate**, one thread, resident input, OTFFT time / time of the other library, 3 processes in one session
(FFTW 3.3.10 as in "Apple M4 against Accelerate and FFTW"):

| N | real / FFTW | real / Accelerate | DCT-II / FFTW |
| ---: | ---: | ---: | ---: |
| 8,192 | 1.10 | 0.88 | 0.73 |
| 16,384 | 1.19 | 0.91 | 0.74 |
| 32,768 | 1.16 | 0.87 | 0.72 |
| 65,536 | 1.27 | 0.83 | 0.72 |
| 131,072 | 1.24 | 0.80 | 0.73 |
| 262,144 | 1.26 | 0.78 | 0.75 |
| 524,288 | 1.10 | 0.72 | 0.60 |
| 1,048,576 | 1.24 | 0.79 | 0.75 |
| 2,097,152 | 1.18 | 0.93 | 0.77 |
| 4,194,304 | 1.07 | 0.95 | 0.79 |

The real FFT of 262,144 was 1.60 of FFTW's time on 2026-12-16. FFTW is still faster for the real FFT from 8,192.

**Tried and not used** (`prototypes.txt`, 2 processes; `v1` is the layout above): the FFT's data in a buffer of the plan and
its work area in the output, or both in buffers of the plan: mostly slower than `v1`. `RealDIT` (D50) with its kernel ported to
NEON (`dit`): with one thread slower at every length except 262,144; with 4 threads 0.64 to 0.75 of the time for the real FFT of the powers
of two from 65,536 to 262,144, 0.86 at 524,288, and slower below 65,536 and at 2^20 and 2^22. Not in the library yet.

Raw results: `docs/benchmark-data/2026-12-17-apple-m4/`.

NEON: the one-pass real FFT with several threads (D91)
------------------------------------------------------

`RealDIT` (D50) with its kernel for NEON, against the complex FFT of N/2 and the split. Apple M4, macOS 27.3, Apple clang 21, on
mains power, 2026-12-17.

**Master `3aa2424` against the branch**, `benchmarks/ab.py`, 5 processes per variant, `--kinds real,dct --sizes pow2all,smooth
--input fresh,resident`. Time of the branch in us, resident input, and in brackets the ratio branch / master (below 1 is faster).
Where the rule does not apply the code is the same and the ratio shows the noise.

Real FFT, forward:

| N | 1 thread | 2 | 3 | 4 | 6 | 8 | 10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 50.32 (1.00) | 50.14 (1.00) | 50.39 (1.00) | 53.92 (0.97) | 53.95 (1.00) | 52.49 (1.00) | 51.55 (1.00) |
| 65,536 | 115.6 (1.00) | 94.97 (0.90) | 82.19 (0.87) | 72.9 (0.87) | 115.7 (1.00) | 116.7 (1.00) | 116.5 (1.00) |
| 100,000 | 194.2 (1.00) | 137.7 (0.71) | 113.8 (0.86) | 98.98 (0.88) | 145.7 (0.96) | 134.9 (0.93) | 152 (0.90) |
| 131,072 | 257.2 (0.98) | 176 (0.85) | 141.5 (0.76) | 125 (0.70) | 188.9 (1.01) | 164.4 (1.01) | 182.5 (1.00) |
| 262,144 | 540.6 (0.97) | 326.1 (0.86) | 251.2 (0.76) | 217.9 (0.67) | 291 (0.74) | 246.6 (0.71) | 266.3 (0.75) |
| 524,288 | 1,024 (0.99) | 687.8 (0.99) | 584.1 (0.99) | 582.6 (1.00) | 695.9 (1.01) | 629.4 (1.00) | 697.5 (1.02) |
| 1,000,000 | 2,344 (1.01) | 1,375 (0.73) | 1,182 (0.86) | 1,057 (0.88) | 1,118 (1.01) | 994.4 (1.00) | 1,001 (1.00) |
| 1,048,576 | 2,436 (1.01) | 1,508 (1.00) | 1,308 (1.04) | 1,183 (1.00) | 1,390 (0.99) | 1,269 (1.00) | 1,404 (0.99) |

DCT-II:

| N | 1 thread | 2 | 3 | 4 | 6 | 8 | 10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 67.98 (1.00) | 67.91 (1.00) | 68.01 (1.00) | 75.54 (1.03) | 72.78 (1.00) | 73.02 (1.00) | 72.87 (1.00) |
| 65,536 | 151.9 (1.00) | 132.9 (0.94) | 118 (0.91) | 111.2 (0.90) | 151.5 (1.00) | 150.7 (1.00) | 151.8 (1.00) |
| 100,000 | 247.1 (1.00) | 193.6 (0.78) | 167.8 (0.88) | 160.8 (0.93) | 207.6 (0.94) | 199.9 (0.94) | 211.4 (0.89) |
| 131,072 | 316.1 (1.00) | 245.8 (0.88) | 212.2 (0.83) | 206.3 (0.81) | 276.9 (1.00) | 253.9 (1.01) | 282.7 (1.00) |
| 262,144 | 676.4 (1.01) | 477.6 (0.92) | 402.1 (0.85) | 397.8 (0.82) | 459.2 (0.83) | 411.5 (0.81) | 433.1 (0.84) |
| 524,288 | 1,327 (1.00) | 995.9 (1.01) | 888.2 (1.01) | 919.7 (1.02) | 1,036 (1.02) | 969.8 (1.02) | 1,030 (1.00) |
| 1,000,000 | 3,029 (1.00) | 2,068 (0.82) | 1,870 (0.93) | 1,756 (0.94) | 1,840 (1.00) | 1,672 (1.00) | 1,684 (0.99) |
| 1,048,576 | 3,590 (1.00) | 2,352 (1.00) | 1,894 (1.00) | 1,811 (0.98) | 2,105 (1.01) | 1,964 (0.98) | 2,119 (1.01) |

**More lengths**, forward real FFT, ratio branch / master (`probe.cpp`, 5 processes; a dash: the rule does not apply):

| N | 2 threads | 3 | 4 | 6 | 8 | 10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48,000 | 0.80 | 0.74 | 0.69 | – | – | – |
| 49,152 | 0.90 | 0.84 | 0.72 | – | – | – |
| 65,536 | 0.90 | 0.87 | 0.80 | – | – | – |
| 80,000 | 0.78 | 0.85 | 0.84 | – | – | – |
| 96,000 | 0.77 | 0.88 | 0.89 | 0.84 | 0.81 | 0.92 |
| 120,000 | 0.82 | 0.88 | 0.88 | 0.90 | 0.84 | 0.80 |
| 131,072 | 0.85 | 0.77 | 0.69 | – | – | – |
| 160,000 | 0.80 | 0.85 | 0.87 | 0.93 | 0.90 | 0.89 |
| 196,608 | 0.77 | 0.83 | 0.84 | 0.90 | 0.87 | 0.84 |
| 240,000 | 0.80 | 0.86 | 0.88 | 0.91 | 0.88 | 0.83 |
| 262,144 | 0.87 | 0.76 | 0.67 | 0.74 | 0.70 | 0.74 |
| 320,000 | 0.75 | 0.83 | 0.83 | 0.85 | 0.86 | 0.83 |
| 393,216 | 0.75 | 0.81 | 0.81 | 0.91 | 0.87 | 0.93 |
| 400,000 | 0.76 | 0.83 | 0.84 | 0.87 | 0.86 | 0.89 |
| 480,000 | 0.79 | 0.86 | 0.90 | – | – | – |
| 640,000 | 0.61 | 0.74 | 0.79 | – | – | – |
| 2,000,000 | 0.68 | – | – | – | – | – |

*   Geometric mean of this table with 2 / 3 / 4 / 6 / 8 / 10 threads: 0.78 / 0.82 / 0.81 / 0.87 / 0.84 / 0.85. The DCT: 0.86 / 0.88 / 0.89 / 0.91 / 0.91 / 0.90.
*   With a fresh input the gain is about the same: real 262,144 with 4 threads 0.72, 1,000,000 with 2 threads 0.75.
*   `ab.py` called three OTFFT cases slower (1.03 to 1.04: the DCT of 32,768 with 4 threads and of 524,288 with 6); the rule does
    not apply to them.
*   **131,072 with 6 or more threads** was in the rule at first: 0.90 to 0.95 with a resident input, but 1.05 to 1.07 with a
    fresh one and 8 or 10 threads. Multiples of 2048 now start at 150,000 there. The tables above are with the final rule, the raw
    files `rule.txt` and `fftw/` with the first one.

**How the rule was found** (`variants.txt`, 3 processes, 29 lengths, 1 to 10 threads): `buf` writes the 32 output streams through
a buffer, `dir` directly. For multiples of 2048 direct writes took up to 2.1x as long as buffered ones (2.3x with one
thread), at the other lengths the buffer costs up to 1.4x. With one thread both are slower than the split almost
everywhere (2,000,000 is the exception, 0.90).

**Against FFTW 3.3.10** (`FFTW_MEASURE`, same thread count), resident input, OTFFT time / FFTW time, 3 processes:

| N | real, 2 threads | 4 | 10 | DCT-II, 2 threads | 4 | 10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 1.36 | 1.49 | 1.08 | 0.81 | 1.07 | 0.57 |
| 65,536 | 1.35 | 1.47 | 1.48 | 0.82 | 0.84 | 0.85 |
| 100,000 | 1.30 | 1.23 | 1.41 | 0.60 | 0.55 | 0.57 |
| 131,072 | 1.28 | 1.14 | 1.49 | 0.81 | 0.84 | 0.92 |
| 262,144 | 1.22 | 1.02 | 1.24 | 0.79 | 0.80 | 0.81 |
| 524,288 | 1.26 | 1.36 | 1.56 | 0.66 | 0.80 | 0.80 |
| 1,000,000 | 1.19 | 1.13 | 1.05 | 0.60 | 0.59 | 0.61 |
| 1,048,576 | 1.22 | 1.09 | 1.31 | 0.70 | 0.70 | 0.76 |

The real FFT is still slower than FFTW's; the best case is 262,144 with 4 threads (1.02; 1.68 on 2026-12-16).

Raw results: `docs/benchmark-data/2026-12-17-apple-m4/realdit/`.

NEON: a two-phase FFT of its own for several threads (D92)
----------------------------------------------------------

The complex FFT of powers of two with several threads, and what is built on it. Apple M4 (4 performance and 6 efficiency cores,
128-byte cache lines), macOS 27.3, Apple clang 21, 2026-12-17.

**Master `b38da1f` against the branch**, `benchmarks/ab.py`, 5 processes per variant, `--kinds complex,real,dct --sizes
pow2all,smooth,prime --min-n 8192 --max-n 8388608 --lib OTFFT --input fresh,resident`. Time of the branch in us, resident input,
and in brackets the ratio branch / master (below 1 is faster). Complex FFT (100,003 is prime: Bluestein with an inner FFT of a
power of two):

| N | 2 threads | 4 threads | 6 threads | 8 threads | 10 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 53.5 (0.71) | 41.4 (0.74) | 41.3 (0.45) | 41.4 (0.46) | 41.6 (0.45) |
| 65,536 | 95.8 (0.63) | 71.1 (0.57) | 70.6 (0.44) | 70.8 (0.51) | 70.7 (0.43) |
| 100,003 | 1,557 (1.00) | 664 (0.81) | 698 (0.64) | 701 (0.73) | 754 (0.67) |
| 131,072 | 190 (0.70) | 127 (0.63) | 144 (0.52) | 148 (0.63) | 157 (0.63) |
| 262,144 | 408 (0.84) | 258 (0.77) | 258 (0.58) | 259 (0.67) | 274 (0.61) |
| 524,288 | 845 (0.78) | 538 (0.66) | 537 (0.56) | 547 (0.62) | 570 (0.59) |
| 1,048,576 | 2,792 (0.82) | 1,653 (0.67) | 1,425 (0.54) | 1,317 (0.59) | 1,275 (0.60) |
| 2,097,152 | 5,986 (0.80) | 3,611 (0.59) | 3,151 (0.54) | 2,939 (0.57) | 2,937 (0.63) |
| 4,194,304 | 12,318 (0.70) | 7,452 (0.47) | 6,519 (0.51) | 6,144 (0.54) | 6,280 (0.62) |
| 8,388,608 | 24,625 (0.67) | 15,077 (0.46) | 13,227 (0.48) | 13,743 (0.58) | 14,358 (0.65) |

Real FFT:

| N | 2 threads | 4 threads | 6 threads | 8 threads | 10 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 69.8 (0.74) | 55.3 (0.75) | 64.4 (0.55) | 68.0 (0.58) | 69.8 (0.60) |
| 131,072 | 126 (0.72) | 89.8 (0.72) | 99.5 (0.52) | 98.4 (0.60) | 101 (0.56) |
| 262,144 | 239 (0.73) | 159 (0.73) | 177 (0.61) | 181 (0.73) | 193 (0.72) |
| 524,288 | 493 (0.71) | 320 (0.55) | 327 (0.46) | 321 (0.50) | 350 (0.50) |
| 1,048,576 | 1,338 (0.90) | 957 (0.82) | 875 (0.62) | 887 (0.70) | 926 (0.66) |
| 2,097,152 | 3,519 (0.80) | 2,419 (0.67) | 2,128 (0.66) | 2,059 (0.71) | 1,998 (0.72) |
| 4,194,304 | 7,427 (0.78) | 5,095 (0.61) | 4,560 (0.64) | 4,390 (0.65) | 4,378 (0.71) |
| 8,388,608 | 15,231 (0.68) | 10,460 (0.51) | 9,434 (0.60) | 9,172 (0.64) | 9,299 (0.71) |

DCT-II:

| N | 2 threads | 4 threads | 6 threads | 8 threads | 10 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 103 (0.78) | 97.3 (0.87) | 104 (0.68) | 111 (0.73) | 113 (0.74) |
| 131,072 | 194 (0.78) | 172 (0.82) | 191 (0.68) | 189 (0.75) | 192 (0.72) |
| 262,144 | 377 (0.80) | 320 (0.82) | 358 (0.78) | 361 (0.85) | 378 (0.85) |
| 524,288 | 777 (0.79) | 648 (0.69) | 685 (0.65) | 676 (0.69) | 697 (0.67) |
| 1,048,576 | 2,080 (0.90) | 1,566 (0.88) | 1,467 (0.71) | 1,526 (0.78) | 1,594 (0.76) |
| 2,097,152 | 5,251 (0.87) | 3,765 (0.76) | 3,398 (0.77) | 3,408 (0.83) | 3,326 (0.83) |
| 4,194,304 | 10,959 (0.83) | 7,994 (0.68) | 7,249 (0.73) | 7,110 (0.76) | 7,030 (0.79) |
| 8,388,608 | 22,103 (0.76) | 16,277 (0.62) | 15,434 (0.74) | 15,140 (0.77) | 15,586 (0.85) |

*   Geometric mean of the ratios with 2 / 4 / 6 / 8 / 10 threads, resident input: complex (2^15 to 2^23) 0.73 / 0.61 / 0.51 / 0.57 /
    0.57, real (2^16 to 2^23) 0.76 / 0.66 / 0.58 / 0.64 / 0.64, DCT 0.81 / 0.76 / 0.72 / 0.77 / 0.77. With a fresh input 0.00 to
    0.05 higher.
*   Lengths whose code did not change are at most 3% slower than master, except one: the DCT of 10,080 with 4 threads and a fresh input,
    1.07. It runs on one thread and its code did not change. With one thread (3 versions, 5 processes) every length is at most 3% slower.
*   Complex FFT and inverse together take 0.42 to 0.83 of the time with 2, 4 and 10 threads (3 processes), the inverse real FFT 0.58
    to 0.90 and the inverse DCT 0.71 to 0.92 for powers of two from 2^16 to 2^22. At other lengths the inverses came out 0.99 to
    1.04 with unchanged code.
*   **Threads:** up to 2^19 4 threads are the fastest or within 1% of it. From 2^20 8 or 10 threads are faster than 4 by up
    to 1.3x.

**Against FFTW** 3.3.10 (built as in "Apple M4 against Accelerate and FFTW", `FFTW_MEASURE`, the same number of threads), median of
3 processes, us, resident input; ratio = OTFFT / FFTW. Complex FFT:

| N | 2 thr. | FFTW | ratio | 4 thr. | FFTW | ratio | 10 thr. | FFTW | ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 52.5 | 59.4 | 0.88 | 40.7 | 44.4 | 0.92 | 41.5 | 74.9 | 0.55 |
| 65,536 | 95.7 | 110 | 0.87 | 69.1 | 73.2 | 0.94 | 69.6 | 108 | 0.65 |
| 131,072 | 190 | 221 | 0.86 | 128 | 146 | 0.88 | 155 | 158 | 0.98 |
| 262,144 | 409 | 465 | 0.88 | 256 | 291 | 0.88 | 271 | 308 | 0.88 |
| 524,288 | 849 | 1,216 | 0.70 | 534 | 734 | 0.73 | 572 | 738 | 0.78 |
| 1,048,576 | 2,835 | 3,630 | 0.78 | 1,667 | 2,175 | 0.77 | 1,256 | 2,291 | 0.55 |
| 2,097,152 | 5,981 | 7,006 | 0.85 | 3,619 | 4,382 | 0.83 | 2,928 | 4,433 | 0.66 |
| 4,194,304 | 12,289 | 16,813 | 0.73 | 7,528 | 10,393 | 0.72 | 6,232 | 10,352 | 0.60 |

Real FFT:

| N | 2 thr. | FFTW | ratio | 4 thr. | FFTW | ratio | 10 thr. | FFTW | ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 50.2 | 39.0 | 1.28 | 50.2 | 33.7 | 1.49 | 50.3 | 47.9 | 1.05 |
| 65,536 | 68.7 | 69.4 | 0.99 | 55.1 | 57.6 | 0.96 | 68.4 | 78.0 | 0.88 |
| 131,072 | 126 | 134 | 0.94 | 89.0 | 103 | 0.86 | 101 | 127 | 0.79 |
| 262,144 | 239 | 268 | 0.89 | 157 | 200 | 0.79 | 191 | 216 | 0.88 |
| 524,288 | 498 | 559 | 0.89 | 321 | 404 | 0.80 | 349 | 444 | 0.79 |
| 1,048,576 | 1,358 | 1,326 | 1.02 | 1,001 | 981 | 1.02 | 918 | 1,079 | 0.85 |
| 2,097,152 | 3,610 | 3,607 | 1.00 | 2,455 | 2,644 | 0.93 | 1,975 | 2,762 | 0.72 |
| 4,194,304 | 7,464 | 7,783 | 0.96 | 5,169 | 5,494 | 0.94 | 4,364 | 5,150 | 0.85 |

*   Complex: OTFFT is faster at every length, geometric mean 0.82, 0.83 and 0.69. Before (D89) it was 1.34 with 4 threads and 1.21
    with 10.
*   Real: 0.99, 0.95 and 0.85. The real FFT of 32,768 runs on one thread (its inner FFT is 2^14) and is slower. The quick
    plans of FFTW (`FFTW_ESTIMATE`) were faster than the measured ones once, for the real FFT of 65,536 with 10 threads (0.94).
*   DCT-II: 0.66, 0.70 and 0.61 (0.51 to 0.91).

**The choices.** The split N = R * M, strips of C values and a limit on the threads, measured with a prototype (`sweep.txt`, two
runs; us):

| N | threads | M = 2^7 | 2^8 | 2^9 | 2^10 | 2^11 | 2^12 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2^16 | 4 | 68 | **68** | 85 | | | |
| 2^18 | 4 | | **254** | 282 | 315 | | |
| 2^19 | 4 | | **562** | 674 | | 664 | |
| 2^20 | 4 | | | 1,710 | **1,708** | 1,829 | |
| 2^22 | 4 | | | | 7,537 | **7,478** | 8,205 |
| 2^22 | 10 | | | | 6,671 | **6,125** | 6,864 |

*   At 2^19 C = 16 with M = 2^10 was as fast with 4 to 8 threads (547 to 567 against 562 to 575) and slower with 2 and 10;
    elsewhere C = 16 was slower, except by 3% at 2^20 with 2 threads.
*   Strips of 8 took 0.74 to 0.98 of the time of strips of 4 (1.03 at 2^23 with 10 threads). Static strips took 0.90 to 1.19 of the
    time of dynamic ones, a table of all N factors 0.94 to 1.15 of that of the split one (`first-prototype.txt`, one run).
*   Limit of 4 threads, with 10 configured: 2^15 40 instead of 74 us, 2^16 67 instead of 98; at 2^17 and 2^18 no gain.

**`RealDIT` (D91) against the inner complex FFT of D92 and the split**: without `RealDIT` the real FFT of 2^16, 2^17 and 2^18 takes 0.70
to 0.80 of its time with 2 and 4 threads, 2^18 0.60 to 0.73 with 6 and 10, so powers of two left its rule. At 100,000 and 1,000,000, where the
complex FFT did not change, it would take 1.00 to 1.40 times as long with 2 to 6 threads, and 0.98 to 1.13 with 10; they keep `RealDIT`.

**The work buffer of D90** for powers of two with 2, 4 and 10 threads: never against always is 0.89 to 0.97 at 2^19, 0.87 to 0.93
at 2^20, 0.94 to 0.95 at 2^21 and 0.98 to 1.01 elsewhere (real FFT), so they have none any more.

**Limits.** One machine; other programs were running (load average 2 to 5). 3, 5, 7 and 9 threads were timed only with the
prototype (3) or not at all. The transforms run back to back, so the OpenMP threads are awake.

Raw results: `docs/benchmark-data/2026-12-17-apple-m4/threaded-fft/`.


AVX-512 backend on an Intel CPU (Core i7-1165G7)
------------------------------------------------

The measurement that D32 and R2.1 asked for: the AVX-512 backend on an Intel CPU, where 512-bit work can lower the
clock, and built with MSVC. The cases and the method follow the section "AVX-512 backend against AVX2 and FFTW" (Ryzen 9
9950X), with more rounds. Data: `docs/benchmark-data/2026-12-19-i7-1165g7/avx512-bench/` (`run.ps1`, `summarize.py`,
`summary.txt`; a first run with the "Balanced" power mode in `balanced/`).

| | |
|---|---|
| CPU | Intel Core i7-1165G7 (Tiger Lake-U), 4 cores / 8 threads, 28 W, notebook on mains power |
| Software | Windows 11 Pro, MSVC (Visual Studio 2022 Build Tools), `Release` (`/O2`), `-DOTFFT_WITH_AVX512=ON` (`/arch:AVX512`), commit 354af74; no FFTW |
| Power mode | "Best performance" (set by `run.ps1` and set back to "Balanced" at the end); the first run "Balanced" |
| One thread | `otfft_bench --kinds complex,real,dct --sizes pow2,smooth,prime --lib NAME --threads 1`, pinned to logical CPU 2, 7 rounds with a 30 s pause before each, the order of `OTFFT-avx2` and `OTFFT-avx512` swapped every round |
| 4 threads | `--kinds complex --sizes pow2 --min-n 65536 --threads 4`, not pinned, in the same 7 rounds |

**Method.** The ratio is AVX-512 time over AVX2 time **within one round**, then the median over the 7 rounds; the table
gives the lowest and highest round as well. Only the `OTFFT-*` rows count (`otfft_bench` also times PocketFFT, its
reference), and `fresh` and `resident` input are kept apart. The `summarize.py` of the Ryzen run keys on library, kind
and N only; the CSV files have had an `input` column since then, so it would mix the two inputs into one median.

One thread, `resident` input (`fresh` gives the same picture, median 0.94):

| Case | AVX2 us | AVX-512 us | AVX-512 over AVX2 | lowest / highest round | rounds AVX-512 faster |
|---|---|---|---|---|---|
| complex 16,384 | 47.5 | 39.1 | 0.88 | 0.70 / 1.31 | 6 of 7 |
| complex 262,144 | 1,752 | 1,570 | 0.96 | 0.74 / 1.36 | 4 of 7 |
| complex 1,048,576 | 12,812 | 9,695 | 0.70 | 0.64 / 0.88 | 7 of 7 |
| complex 4,194,304 | 58,399 | 44,825 | 0.74 | 0.71 / 0.87 | 7 of 7 |
| complex 100,003 (prime) | 3,420 | 3,298 | 0.90 | 0.80 / 1.07 | 4 of 7 |
| real 4,194,304 | 32,481 | 25,539 | 0.75 | 0.64 / 0.84 | 7 of 7 |
| DCT 65,536 | 281 | 244 | 0.83 | 0.59 / 0.91 | 7 of 7 |
| DCT 262,144 | 1,851 | 1,550 | 0.82 | 0.61 / 0.89 | 7 of 7 |
| DCT 4,194,304 | 46,122 | 35,615 | 0.75 | 0.60 / 0.84 | 7 of 7 |

Over all 51 cases the median ratio is 0.93 (range 0.70 to 1.19); AVX-512 is more than 2% faster in 36 cases and more
than 2% slower in 4. Below N = 4,096 the rounds of one case differ by up to 50% and show no difference between the
backends; the non-powers of two from 100,000 up are 0.91 to 1.00.

4 threads, `resident` input: 1.01 at 65,536, 1.20 at 262,144, 0.73 at 1,048,576 and 0.87 at 4,194,304, but a single
round ranges from 0.56 to 1.76; only the two largest sizes favour AVX-512 in 6 of 7 rounds.

The "Balanced" power mode (3 rounds, `balanced/summary.txt`) gives the same one-thread picture (median 0.98; 0.80 and
0.81 at 2^20 and 2^22, 3 of 3 rounds) and the same one-thread times. **With 4 threads it is 2.6x to 3.3x slower, for
both backends**: AVX2 at 65,536 takes 1,112 us against 421 with "Best performance", at 4,194,304 72,305 against 21,662.

What this shows:

*   **On the Intel CPU the AVX-512 backend is faster than AVX2 on one thread too, and by more at the largest sizes:**
    0.70 to 0.75 at 2^20 and 2^22 for all three kinds, in every round. The Ryzen showed 0.81 to 0.84 there. At 2^18 the
    Ryzen gains more (0.81 against 0.96 for the complex FFT).
*   **No case is reliably slower.** No sign of the clock penalty that D32 feared; this backend uses no 512-bit vectors
    (the AVX2 code with EVEX encodings), so none was expected. 512-bit kernels would need a new check.
    **Corrected by D95:** the backend does use 512-bit vectors, with every compiler: the radix-8 and radix-16 kernels use
    the 512-bit helpers of `otfft_misc.h`. These gains include them; see "AVX-512 backend: 512-bit against 256-bit vectors
    (D95)" for what they are worth, and for a repeat of this comparison with weaker gains.
*   **MSVC builds and runs the backend**: the whole suite passes on this CPU (147 of 147 test cases, including
    `otfft_avx512_test`, whose checks require the AVX-512 plans to run here).
*   **On a Windows notebook the power mode decides the multi-threaded times**; measure with "Best performance".
*   With 4 threads N = 65,536 is slower than with one (about 420 against 360 us), for both backends.

Limits: one notebook CPU and one compiler (MSVC); the noise below N = 4,096 hides any small effect; the 4-thread
rounds were not pinned; the forward transform only. `AUTO` is unchanged (D32): the decision now has data from two CPUs
(AMD Zen 5 with GCC, Intel Tiger Lake with MSVC), both in favour, but it is not taken here.

NEON: lengths that are not a power of two (D94)
-----------------------------------------------

The complex FFT of lengths such as 100,000, and the real FFT and DCT built on it. Apple M4 (4 performance and 6 efficiency cores),
macOS 27.3, Apple clang 21, 2026-12-17.

**Master `354af74` against the branch**, `benchmarks/ab.py`, 5 processes per variant, `--kinds complex,real,dct --sizes smooth
--lib OTFFT --input fresh,resident`, with 20 lengths in the list `smooth` of `bench.cpp` instead of 6. Time of the branch in us, resident
input, and in brackets the ratio branch / master (below 1 is faster). Complex FFT:

| N | 1 thread | 2 threads | 4 threads | 6 threads | 10 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 480 | 0.68 (0.96) | 0.68 (0.96) | 0.71 (0.93) | 0.72 (0.96) | 0.71 (0.97) |
| 640 | 0.82 (0.87) | 0.81 (0.87) | 0.82 (0.88) | 0.82 (0.88) | 0.82 (0.88) |
| 1,000 | 1.49 (0.81) | 1.49 (0.81) | 1.50 (0.81) | 1.49 (0.81) | 1.50 (0.81) |
| 3,000 | 5.20 (0.80) | 5.20 (0.80) | 5.21 (0.80) | 5.21 (0.80) | 5.21 (0.80) |
| 10,080 | 22.5 (0.86) | 22.5 (0.86) | 22.5 (0.86) | 22.5 (0.86) | 22.5 (0.86) |
| 12,288 | 25.2 (1.01) | 24.5 (0.98) | 24.5 (0.98) | 24.9 (1.00) | 24.9 (1.00) |
| 20,000 | 43.9 (0.83) | 43.9 (0.82) | 43.7 (0.82) | 43.9 (0.83) | 44.0 (0.83) |
| 24,576 | 54.4 (0.81) | 54.4 (0.81) | 60.6 (0.84) | 63.3 (0.94) | 64.4 (0.97) |
| 48,000 | 116 (0.83) | 71.4 (0.51) | 55.7 (0.61) | 55.8 (0.40) | 55.9 (0.40) |
| 60,000 | 151 (0.83) | 94.8 (0.55) | 67.3 (0.60) | 67.6 (0.46) | 67.3 (0.44) |
| 100,000 | 271 (0.85) | 155 (0.54) | 101 (0.57) | 121 (0.55) | 132 (0.60) |
| 150,000 | 460 (0.81) | 259 (0.59) | 164 (0.61) | 183 (0.53) | 196 (0.64) |
| 196,608 | 548 (0.86) | 299 (0.47) | 192 (0.51) | 211 (0.47) | 226 (0.58) |
| 250,000 | 802 (0.89) | 424 (0.60) | 268 (0.66) | 277 (0.56) | 277 (0.63) |
| 360,360 | 2,387 (0.50) | 1,257 (0.45) | 784 (0.49) | 673 (0.39) | 572 (0.42) |
| 500,000 | 1,635 (0.90) | 858 (0.55) | 544 (0.62) | 521 (0.55) | 515 (0.64) |
| 786,432 | 3,004 (0.84) | 1,568 (0.75) | 977 (0.65) | 1,058 (0.64) | 939 (0.71) |
| 1,000,000 | 3,691 (0.79) | 2,169 (0.66) | 1,529 (0.73) | 1,424 (0.68) | 1,140 (0.71) |
| 1,500,000 | 6,058 (0.78) | 3,626 (0.60) | 2,595 (0.68) | 2,392 (0.67) | 2,125 (0.77) |
| 3,000,000 | 12,515 (0.77) | 7,948 (0.57) | 6,371 (0.77) | 5,322 (0.71) | 4,965 (0.77) |

Real FFT:

| N | 1 thread | 2 threads | 4 threads | 6 threads | 10 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 480 | 0.41 (1.00) | 0.41 (1.00) | 0.44 (1.00) | 0.44 (1.00) | 0.44 (1.00) |
| 640 | 0.49 (0.94) | 0.49 (0.94) | 0.49 (0.94) | 0.49 (0.94) | 0.49 (0.94) |
| 1,000 | 0.92 (0.94) | 0.93 (0.94) | 0.92 (0.94) | 0.91 (0.93) | 0.93 (0.94) |
| 3,000 | 2.95 (0.85) | 2.95 (0.85) | 2.95 (0.85) | 2.96 (0.86) | 2.96 (0.86) |
| 10,080 | 12.0 (0.82) | 12.0 (0.82) | 12.0 (0.82) | 12.0 (0.82) | 12.0 (0.82) |
| 12,288 | 14.7 (1.03) | 14.6 (1.02) | 14.6 (1.02) | 14.6 (1.02) | 14.6 (1.02) |
| 20,000 | 25.6 (0.82) | 25.6 (0.82) | 25.6 (0.82) | 25.6 (0.82) | 25.6 (0.82) |
| 24,576 | 30.8 (1.00) | 30.5 (0.99) | 30.7 (1.00) | 30.7 (1.00) | 30.7 (0.99) |
| 48,000 | 62.9 (0.71) | 62.9 (0.87) | 62.8 (1.02) | 62.8 (0.71) | 63.0 (0.71) |
| 60,000 | 87.6 (0.78) | 87.4 (0.98) | 87.5 (1.22) | 87.7 (0.78) | 87.8 (0.78) |
| 100,000 | 157 (0.81) | 104 (0.76) | 77.0 (0.78) | 86.2 (0.59) | 90.0 (0.54) |
| 150,000 | 234 (0.80) | 149 (0.61) | 102 (0.62) | 127 (0.62) | 144 (0.69) |
| 196,608 | 308 (0.81) | 182 (0.75) | 125 (0.77) | 150 (0.68) | 162 (0.75) |
| 250,000 | 412 (0.82) | 244 (0.61) | 161 (0.64) | 178 (0.56) | 192 (0.60) |
| 360,360 | 1,286 (0.53) | 689 (0.48) | 437 (0.51) | 417 (0.44) | 393 (0.49) |
| 500,000 | 927 (0.85) | 502 (0.79) | 331 (0.74) | 334 (0.60) | 339 (0.66) |
| 786,432 | 1,477 (0.94) | 891 (0.53) | 613 (0.59) | 559 (0.56) | 562 (0.64) |
| 1,000,000 | 2,028 (0.86) | 1,240 (0.90) | 896 (0.82) | 792 (0.72) | 769 (0.77) |
| 1,500,000 | 3,412 (0.74) | 2,230 (0.92) | 1,746 (0.63) | 1,542 (0.78) | 1,430 (0.88) |
| 3,000,000 | 7,257 (0.74) | 4,790 (0.61) | 3,520 (0.71) | 3,357 (0.72) | 3,271 (0.87) |

DCT-II:

| N | 1 thread | 2 threads | 4 threads | 6 threads | 10 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 480 | 0.60 (1.00) | 0.60 (1.00) | 0.64 (1.00) | 0.64 (1.00) | 0.64 (1.00) |
| 640 | 0.73 (0.96) | 0.74 (0.97) | 0.74 (0.96) | 0.74 (0.96) | 0.74 (0.97) |
| 1,000 | 1.31 (0.95) | 1.31 (0.95) | 1.31 (0.95) | 1.31 (0.96) | 1.32 (0.96) |
| 3,000 | 4.67 (0.92) | 4.71 (0.93) | 4.68 (0.92) | 4.70 (0.93) | 4.63 (0.89) |
| 10,080 | 17.7 (0.86) | 17.7 (0.87) | 17.7 (0.87) | 17.7 (0.87) | 17.7 (0.87) |
| 12,288 | 21.3 (1.01) | 21.4 (1.01) | 21.3 (1.00) | 21.3 (1.01) | 21.4 (1.01) |
| 20,000 | 36.5 (0.86) | 36.5 (0.86) | 36.5 (0.86) | 36.5 (0.86) | 36.5 (0.86) |
| 24,576 | 44.2 (1.00) | 44.2 (1.00) | 43.8 (0.99) | 44.2 (1.00) | 43.9 (0.99) |
| 48,000 | 88.6 (0.77) | 88.5 (0.85) | 88.6 (0.92) | 88.7 (0.78) | 88.6 (0.77) |
| 60,000 | 120 (0.83) | 119 (0.94) | 120 (1.13) | 120 (0.83) | 120 (0.83) |
| 100,000 | 210 (0.85) | 161 (0.83) | 138 (0.86) | 148 (0.70) | 158 (0.72) |
| 150,000 | 314 (0.85) | 234 (0.71) | 204 (0.82) | 244 (0.80) | 247 (0.78) |
| 196,608 | 412 (0.85) | 289 (0.82) | 245 (0.85) | 281 (0.80) | 298 (0.88) |
| 250,000 | 556 (0.87) | 378 (0.70) | 323 (0.82) | 361 (0.75) | 374 (0.76) |
| 360,360 | 1,479 (0.56) | 884 (0.53) | 674 (0.64) | 681 (0.57) | 659 (0.63) |
| 500,000 | 1,198 (0.88) | 773 (0.82) | 656 (0.86) | 674 (0.78) | 678 (0.81) |
| 786,432 | 1,957 (0.92) | 1,366 (0.64) | 1,148 (0.76) | 1,099 (0.72) | 1,106 (0.77) |
| 1,000,000 | 2,638 (0.87) | 1,801 (0.87) | 1,534 (0.85) | 1,471 (0.80) | 1,451 (0.87) |
| 1,500,000 | 5,240 (0.82) | 3,345 (0.80) | 2,679 (0.72) | 2,434 (0.84) | 2,314 (0.91) |
| 3,000,000 | 10,969 (0.80) | 7,307 (0.69) | 5,762 (0.82) | 5,368 (0.81) | 5,581 (0.97) |

*   Geometric mean of the ratios from 48,000 with 1 / 2 / 4 / 6 / 10 threads, resident input: complex 0.80 / 0.56 / 0.62 / 0.54 / 0.60,
    real 0.78 / 0.72 / 0.73 / 0.64 / 0.69, DCT 0.82 / 0.76 / 0.83 / 0.76 / 0.80. With a fresh input 0.00 to 0.05 higher.
*   **Slower than master:** the real FFT of 60,000 with 4 threads (1.22, its DCT 1.13). Master used several threads there; the branch
    starts them for a real FFT from 2^16 only, as CFFT-11 says. Every other value is at most 1.03.
*   **Threads:** up to 250,000 4 threads are the fastest, or as fast as more; from 360,360 10 threads are faster.

**Against FFTW** 3.3.10 (`FFTW_MEASURE`, the same number of threads), median of 2 processes, us, resident input; ratio = OTFFT /
FFTW. Complex FFT:

| N | 1 thr. | FFTW | ratio | 2 thr. | FFTW | ratio | 4 thr. | FFTW | ratio | 10 thr. | FFTW | ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,080 | 22.9 | 20.4 | 1.12 | 22.5 | 24.5 | 0.92 | 22.5 | 25.5 | 0.88 | 22.4 | 60.0 | 0.37 |
| 12,288 | 25.8 | 24.9 | 1.03 | 25.6 | 26.7 | 0.96 | 25.5 | 26.9 | 0.95 | 25.5 | 61.4 | 0.42 |
| 20,000 | 43.7 | 44.9 | 0.98 | 43.7 | 38.9 | 1.12 | 43.9 | 30.4 | 1.45 | 43.9 | 65.3 | 0.67 |
| 24,576 | 56.7 | 57.6 | 0.99 | 55.7 | 46.0 | 1.21 | 61.0 | 34.5 | 1.77 | 54.7 | 68.8 | 0.79 |
| 48,000 | 117 | 115 | 1.01 | 72.4 | 79.0 | 0.92 | 55.8 | 51.1 | 1.09 | 56.3 | 76.6 | 0.73 |
| 60,000 | 152 | 149 | 1.02 | 97.4 | 93.6 | 1.04 | 81.3 | 60.6 | 1.34 | 67.8 | 83.1 | 0.82 |
| 100,000 | 273 | 278 | 0.98 | 157 | 161 | 0.97 | 103 | 102 | 1.01 | 130 | 125 | 1.04 |
| 150,000 | 460 | 428 | 1.07 | 257 | 242 | 1.06 | 166 | 147 | 1.13 | 192 | 173 | 1.11 |
| 196,608 | 560 | 599 | 0.93 | 303 | 326 | 0.93 | 194 | 201 | 0.97 | 224 | 230 | 0.98 |
| 250,000 | 806 | 813 | 0.99 | 425 | 436 | 0.98 | 271 | 270 | 1.00 | 261 | 293 | 0.89 |
| 360,360 | 2,399 | 1,255 | 1.91 | 1,264 | 666 | 1.90 | 782 | 403 | 1.94 | 588 | 421 | 1.40 |
| 500,000 | 1,624 | 2,318 | 0.70 | 842 | 1,223 | 0.69 | 542 | 820 | 0.66 | 448 | 652 | 0.69 |
| 786,432 | 3,014 | 2,936 | 1.03 | 1,699 | 1,757 | 0.97 | 984 | 1,340 | 0.73 | 929 | 1,268 | 0.73 |
| 1,000,000 | 3,581 | 5,053 | 0.71 | 2,258 | 2,800 | 0.81 | 1,462 | 1,776 | 0.82 | 1,121 | 1,315 | 0.85 |
| 1,500,000 | 6,149 | 6,165 | 1.00 | 3,690 | 3,846 | 0.96 | 2,659 | 3,034 | 0.88 | 2,102 | 1,946 | 1.08 |
| 3,000,000 | 12,614 | 12,980 | 0.97 | 7,418 | 7,702 | 0.96 | 6,463 | 5,818 | 1.11 | 4,947 | 5,706 | 0.87 |

Real FFT:

| N | 1 thr. | FFTW | ratio | 2 thr. | FFTW | ratio | 4 thr. | FFTW | ratio | 10 thr. | FFTW | ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,080 | 12.0 | 11.1 | 1.08 | 12.0 | 16.9 | 0.71 | 12.0 | 15.6 | 0.77 | 12.0 | 35.5 | 0.34 |
| 12,288 | 14.5 | 12.8 | 1.14 | 14.6 | 18.1 | 0.81 | 14.5 | 17.0 | 0.86 | 14.6 | 37.7 | 0.39 |
| 20,000 | 25.8 | 24.8 | 1.04 | 25.8 | 29.4 | 0.88 | 25.8 | 26.9 | 0.96 | 25.8 | 42.5 | 0.61 |
| 24,576 | 31.1 | 29.4 | 1.06 | 31.4 | 27.4 | 1.15 | 31.3 | 27.4 | 1.14 | 31.6 | 43.1 | 0.73 |
| 48,000 | 63.3 | 61.5 | 1.03 | 63.3 | 50.1 | 1.26 | 63.3 | 43.8 | 1.45 | 63.3 | 62.0 | 1.02 |
| 60,000 | 87.8 | 79.0 | 1.11 | 88.0 | 65.7 | 1.34 | 93.1 | 55.1 | 1.69 | 88.0 | 74.7 | 1.18 |
| 100,000 | 157 | 150 | 1.05 | 104 | 108 | 0.97 | 77.0 | 86.5 | 0.89 | 90.5 | 108 | 0.84 |
| 150,000 | 235 | 227 | 1.03 | 150 | 158 | 0.95 | 102 | 112 | 0.91 | 144 | 134 | 1.08 |
| 196,608 | 305 | 303 | 1.01 | 184 | 196 | 0.94 | 125 | 147 | 0.85 | 159 | 174 | 0.91 |
| 250,000 | 413 | 429 | 0.96 | 246 | 276 | 0.89 | 163 | 193 | 0.84 | 194 | 231 | 0.84 |
| 360,360 | 1,288 | 653 | 1.97 | 691 | 396 | 1.75 | 439 | 272 | 1.61 | 397 | 311 | 1.28 |
| 500,000 | 932 | 877 | 1.06 | 504 | 545 | 0.92 | 328 | 373 | 0.88 | 334 | 397 | 0.84 |
| 786,432 | 1,435 | 1,391 | 1.03 | 815 | 868 | 0.94 | 591 | 711 | 0.83 | 542 | 742 | 0.73 |
| 1,000,000 | 1,965 | 1,833 | 1.07 | 1,166 | 1,197 | 0.97 | 897 | 891 | 1.01 | 727 | 867 | 0.84 |
| 1,500,000 | 3,474 | 2,874 | 1.21 | 2,186 | 1,859 | 1.18 | 1,624 | 1,513 | 1.07 | 1,398 | 1,446 | 0.97 |
| 3,000,000 | 7,339 | 7,566 | 0.97 | 4,792 | 4,865 | 0.99 | 3,492 | 3,845 | 0.91 | 3,139 | 3,161 | 0.99 |

*   Complex, geometric mean from 48,000 without 360,360: 0.94, 0.93, 0.96 and 0.88 with 1, 2, 4 and 10 threads. 60,000 with 4 threads
    varied: 81 us here, 68 us in the comparison with master, which would be 1.12 instead of 1.34.
*   **FFTW is faster** for lengths with the factors 11 and 13 (360,360: 1.3x to 2x), for which OTFFT has only the general pass; at 150,000;
    and at 20,000 and 24,576 with 2 and 4 threads, where OTFFT runs on one. At the other lengths from 10,000 it is at most 1.12x faster.
*   Real, the same mean: 1.05, 1.02, 1.00 and 0.92. FFTW is faster at 48,000 and 60,000 with several threads (OTFFT runs on one).
*   DCT-II: 0.55, 0.55, 0.56 and 0.52 (0.41 to 0.79).
*   Below 10,000 with one thread FFTW takes 0.79 to 0.97 of the time of OTFFT's complex and real FFT. With several threads its plans start them at these
    lengths too and take many times as long, so a comparison there says nothing about the transforms.

**The choices.**

*   **The split N = R * M:** every useful pair at 37 lengths from 360 to 3,000,000 (`sweep-long.txt`, `sweep-short.txt`). The
    rule (M nearest to 0.7 sqrt(N), multiples of 8 preferred) is on average 4% from the best pair, at worst 20%.
*   **From which length:** one thread, ratio to the mixed radix class: 96 1.32, 144 1.17, 240 1.07, 288 1.01, 320 0.91, 480 0.96, 640
    0.87, 1,000 0.81 (`short.txt`). So the rule starts at 300. Entering an OpenMP region with one thread took about 0.1 us, which made the
    class slower up to 480; it is skipped now.
*   **`RealDIT` (D91):** without it the real FFT takes 0.57 to 0.93 of its time at every length of its rule with 2, 4, 6 and 10 threads
    (`first-version.txt`: new with it, nodit without), the DCT 0.71 to 0.91.
*   **The work buffer of D90:** the real FFT without it against with it (`workbuffer.txt`: n2b, n2): 0.81 to 0.97 at 786,432, 0.95 to 1.03
    elsewhere.
*   **Inverse real FFT**, 80,000 to 3,145,728, from the same file (n2b, base): 0.54 to 0.94 of master's time. The file was measured while threads
    still started above 2^14; at these lengths that makes no difference.
*   **Threads below 2^15:** with threads that are awake the complex FFT of 20,000 took 30 us with 4 threads instead of 44, that of 24,576
    36 instead of 55 (`first-version.txt`). Not used: see D94.
*   **Constants in the last pass:** with M a multiple of 8 its strides are compile-time constants. As variables they made the
    powers of two 1 to 4% slower with 4 threads (`unchanged-t4.csv`, fin); now they are within 2% of master (ev, 9 processes). With one
    thread (`unchanged-t1.csv`, 9 processes) powers of two did not change, except that 2^17 real varied (1.06, interval 0.99 to 1.09).

**Limits.** One machine; other programs were running (load average about 2). 3, 5, 7, 8 and 9 threads were not timed. The transforms run back
to back, so the OpenMP threads are awake. FFTW ran in 2 processes per thread count, because planning took 100 minutes per round,
and before the strides of the last pass became constants.

Raw results: `docs/benchmark-data/2026-12-17-apple-m4/mixed-fft/`.

AVX-512 backend: 512-bit against 256-bit vectors (D95)
-----------------------------------------------------

The AVX-512 backend's radix-8 and radix-16 kernels use 512-bit vectors (`__m512d` from the helpers of `otfft_misc.h`) with
every compiler; neither GCC's `-mprefer-vector-width=256` nor MSVC's `/vlen=256` changes that (D95, `gcc-zmm.txt`). To see
what the 512 bits are worth, a second build used the helpers' 256-bit emulation, the one the AVX2 backend uses, and
`/vlen=256`, still with `/arch:AVX512` (`emulate-zmm.diff`; 0 lines with ZMM registers in its `otfft_avx512.lib`, 220,668
EVEX-encoded ones; the whole suite passes, 148 of 148). Data: `docs/benchmark-data/2026-12-19-i7-1165g7/avx512-256-vs-512/`.

| | |
|---|---|
| CPU | Intel Core i7-1165G7 (Tiger Lake-U), notebook on mains power, power mode "Best performance" |
| Software | Windows 11 Pro, MSVC 2022 (19.44), `Release`, commit 88e4051 (the 256-bit build: the same plus `emulate-zmm.diff`) |
| Variants | `avx2` and `zmm512` (`OTFFT-avx2` and `OTFFT-avx512` of the normal build), `ymm256` (`OTFFT-avx512` of the 256-bit build) |
| Method | as in "AVX-512 backend on an Intel CPU (Core i7-1165G7)": one thread pinned, 51 cases, 7 rounds, the order of the three variants rotated every round; then 4 threads; ratios within a round, median over the rounds (`summarize.py`) |

One thread, median of the 51 case ratios (`fresh` / `resident` input):

| | ratio | more than 2% faster / slower |
|---|---|---|
| 256-bit over 512-bit | 1.03 / 1.02 | 1 / 34 and 0 / 33 |
| 512-bit over AVX2 | 0.99 / 0.99 | 22 / 12 and 21 / 14 |
| 256-bit over AVX2 | 1.03 / 1.01 | 11 / 28 and 14 / 23 |

The largest sizes, `resident` input (time over AVX2):

| Case | 512-bit | 256-bit |
|---|---|---|
| complex 1,048,576 | 0.80 | 0.87 |
| complex 4,194,304 | 0.82 | 0.87 |
| real 4,194,304 | 0.80 | 0.82 |
| DCT 4,194,304 | 0.79 | 0.81 |
| DCT 262,144 | 0.87 | 0.88 |

What this shows:

*   **The 512 bits are worth 2% to 3% on one thread here**, and the 256-bit build is faster in almost no case.
*   **Most of the gain over AVX2 at large sizes remains with 256 bits**: it comes from the rest of AVX-512 (32 vector
    registers, EVEX instructions), not only from the width.
*   **The gain over AVX2 is smaller than in the run of the same morning** (section "AVX-512 backend on an Intel CPU
    (Core i7-1165G7)"): a median 0.99 instead of 0.93, 0.79 to 0.84 instead of 0.70 to 0.75 at 2^20 and 2^22, and 12 to
    14 cases more than 2% slower instead of 4 to 5 (for example complex 65,536 and DCT 3,000, 1.03 to 1.06). The largest
    sizes gain in both runs; the rest varies from session to session on this notebook.
*   **4 threads** gave single rounds from 0.41 to 2.08; no conclusion.

Limits: one CPU and MSVC only for the timing; whether 256 bits avoid a slowdown on CPUs that lower their clock for
512-bit work was not measured. The backend keeps its 512-bit vectors (D95).
