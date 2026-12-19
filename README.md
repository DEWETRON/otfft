# OTFFT
[![Github All Releases](https://img.shields.io/github/downloads/DEWETRON/otfft/total)]()

OTFFT is a high-speed FFT library using the Stockham algorithm, SIMD
(SSE2, AVX, AVX2) and C++ template metaprogramming. It is a mixed-radix FFT
with real-input FFT, DCT-II and Bluestein (any length) variants, and uses
OpenMP for large transforms.

OTFFT is developed by OK Ojisan (Takuya OKAHISA). The original homepage is
http://wwwa.pikara.ne.jp/okojisan/otfft-en/. This repository is the DEWETRON
fork.

# Build status
| CI | Status |
| ---:| ------ |
| GitHub Actions (Ubuntu, Windows, macOS) | [![CMake](https://github.com/DEWETRON/otfft/actions/workflows/cmake.yml/badge.svg)](https://github.com/DEWETRON/otfft/actions/workflows/cmake.yml) |

Built and tested with GCC on Linux, Visual Studio on Windows and Apple clang on macOS (Apple Silicon).

# The DEWETRON fork
The fork uses the original source code with these changes:
* abstract interfaces behind a factory (`OTFFT::Factory`), so the caller does not depend on one instruction set
* multi-CPU builds: SSE2, AVX and AVX2 backends, chosen at run time; NEON on Apple Silicon
* unit tests (doctest) and CI
* standard OpenMP
* benchmarks against FFTW, PocketFFT, KissFFT and Apple's Accelerate

## Status
The kernels come from upstream OTFFT 11.4x; the files still say `11.4xv` in their
headers. The latest upstream release is 11.6e (2023-12-21). From it the fork has
the `exp` kernels for large lengths and the OpenMP changes (six-step thresholds,
`schedule(static)` and `guided`, `omp sections` in the eight-step code). Not taken
over: upstream's per-size algorithm table (the fork has its own tables, tuned
with `tools/ffttune`), the C99 and Fortran 2003 interfaces and the upstream
benchmark programs. No file is identical to 11.6e any more; see
[docs/upstream-comparison.md](docs/upstream-comparison.md). The original classes (`OTFFT::FFT`, `RFFT`, `DCT`, `Bluestein`, `FFT0`, `DCT0`)
are internal here; use the factory functions below.

Planned work is in [docs/ROADMAP.md](docs/ROADMAP.md): newer AMD64 extensions,
ARM64, and fixes for the problems found by the benchmarks
(issues [#16](https://github.com/DEWETRON/otfft/issues/16) to
[#19](https://github.com/DEWETRON/otfft/issues/19)).

# Build
You need CMake 3.22 or newer, a C++11 compiler and OpenMP. On macOS, install OpenMP with
`brew install libomp`. Apple Silicon uses the NEON backend; Intel Macs build but are not tested.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
(cd build && ctest)          # unit tests
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `OTFFT_BUILD_TESTS` | ON | build the unit tests (doctest is included in `third_party/`) |
| `OTFFT_BUILD_BENCHMARKS` | OFF | build `otfft_bench`; finds FFTW if installed (pkg-config or `CMAKE_PREFIX_PATH`); on macOS it includes Accelerate |
| `OTFFT_BUILD_EXAMPLES` | ON (OFF when otfft is a subproject) | build the programs in `examples/`, which `ctest` also runs |
| `OTFFT_BUILD_TOOLS` | OFF | build `ffttune`, which finds the fastest algorithm for each power-of-two length on this machine and can write a tuning file for `OTFFT::loadTuningFile` |

To use the library from another CMake project, add the directory with
`add_subdirectory(otfft)` and link the `otfft` target. Include the header as
`#include "otfft.h"`.

# Using OTFFT
Complete programs for each transform are in [examples/](examples/): `complex_fft.cpp`,
`real_fft.cpp`, `dct.cpp` and `bluestein.cpp`. They are built with the library and
check their own results.

All transforms are created by `OTFFT::Factory` and returned as smart pointers.
The length is given on creation, or later with `setup(n)`. A transform object
holds an internal work buffer: **use one object per thread**, never one object
from several threads at once.

A transform uses the OpenMP thread count that is set when it is created (`OMP_NUM_THREADS` or
`omp_set_num_threads`), by default one thread per core. On Apple Silicon this includes the efficiency cores. On an
Apple M4 the complex FFT from 2^15 to 2^19 was fastest with 4 threads, its number of performance cores
(`sysctl -n hw.perflevel0.physicalcpu`); 10 threads took up to 1.25 times as long there, and were faster from about 2^20.

Buffers must be SIMD aligned: allocate them with `OTFFT::simd_malloc` and
release them with `OTFFT::simd_free`.

The backend is chosen automatically at run time. To force one, pass an
`OTFFT::OptimizationType` as second argument, for example
`createComplexFFT(n, OTFFT::OptimizationType::OPTIMIZED_FFT_AVX)`.

An AVX-512 backend can be built with `-DOTFFT_WITH_AVX512=ON`. It is the AVX2 code compiled for
AVX-512; its radix-8 and radix-16 kernels use 512-bit vectors (D95). `OPTIMIZED_FFT_AUTO` chooses it on a CPU that
can run it (D93); ask for `OPTIMIZED_FFT_AVX2` to keep the AVX2 backend. `OPTIMIZED_FFT_AVX512` throws
`std::domain_error` on a CPU that cannot run it.

## Complex-to-complex FFT
``` c++
#include "otfft.h"
using OTFFT::complex_t;
using OTFFT::simd_free;
using OTFFT::simd_malloc;

void f(int N)
{
    auto fft = OTFFT::Factory::createComplexFFT(N);   // N is the sequence length
    complex_t* x = (complex_t*) simd_malloc(N * sizeof(complex_t));
    // fill x
    fft->fwd(x);   // x is input and output
    // use the spectrum
    fft->inv(x);   // back to the signal
    simd_free(x);
}
```

`complex_t` holds two doubles, `Re` and `Im`. The member functions are:

| Forward | Inverse | Scale |
| --- | --- | --- |
| `fwd(x)`, `fwdn(x)` | `invn(x)` | 1/N |
| `fwd0(x)` | `inv(x)`, `inv0(x)` | none |
| `fwdu(x)` | `invu(x)` | 1/sqrt(N) |

Note that `fwd` divides by N and `inv` does not, so `inv(fwd(x))` returns `x`.

To change the length: `fft->setup(2 * N);`

## Real-to-complex FFT
``` c++
auto rfft = OTFFT::Factory::createRealFFT(N);        // N must be even
double*    x = (double*)    simd_malloc(N * sizeof(double));
complex_t* y = (complex_t*) simd_malloc(N * sizeof(complex_t));
rfft->fwd(x, y);   // x is input, y is output; y gets the whole spectrum (N values)
rfft->inv(y, x);   // y is input and is destroyed, x is output
```

The same function names and scales as above apply.

## Discrete cosine transform (DCT-II)
The transform is not orthogonalised and works in place. N must be even.
``` c++
auto dct = OTFFT::Factory::createDCT(N);
dct->fwd(x);   // x is input and output (scaled by 1/N); fwd0 does not scale
dct->inv(x);
```
Available: `fwd`, `fwd0`, `fwdn` and `inv`, `inv0`, `invn`. `fwd0` returns
half of what FFTW's `REDFT10` and PocketFFT's DCT-II compute.

## Bluestein FFT (any length)
Bluestein's FFT works for any length, including large primes, in O(N log N).
``` c++
auto bst = OTFFT::Factory::createBluesteinFFT(N);
bst->fwd(x);   // same interface as the complex FFT
```
For prime lengths use this one: `createComplexFFT` is very slow for primes and
returns wrong results for some ([#16](https://github.com/DEWETRON/otfft/issues/16),
[#17](https://github.com/DEWETRON/otfft/issues/17)).

## From other languages (C interface)
`c_api/otfft_c.h` is a C interface to the complex and the real FFT: opaque plans, status codes, no exceptions
(`-DOTFFT_BUILD_C_API=ON`, spec [docs/spec/capi.md](docs/spec/capi.md)). Releases carry it as a shared library
(`otfft_c.dll`, `libotfft_c.so`, and `libotfft_c.dylib` for Apple Silicon) with a `manifest.json`; `tools/release/otfft_fetch.py --tag TAG --out DIR` downloads
and verifies the one for your machine. On macOS (15 or newer) it comes with the OpenMP runtime `libomp.dylib`, which must
stay in the same directory. If your program loads an LLVM OpenMP runtime of its own, replace that file with a link to it.
The x86-64 libraries contain the AVX-512 backend; `AUTO` chooses it on a CPU with AVX2, FMA, AVX512F, AVX512DQ and AVX512VL
(listed in the manifest as `avx512_cpu_flags`), and `OTFFT_C_AVX2` keeps the AVX2 backend. On other CPUs a request for
`OTFFT_C_AVX512` fails with `UNSUPPORTED_BACKEND`.

# Benchmarks
Measured on 2026-12-14 against FFTW 3.3.10 (planned with `FFTW_MEASURE`) and PocketFFT, on an AMD Ryzen 9 3900X
(Linux, GCC 15.2, OTFFT's AVX2 backend), with `otfft_bench`.

Time of one transform, one thread, complex FFT, data in the cache (µs, lower is better):

| N | OTFFT | FFTW | PocketFFT |
| ---: | ---: | ---: | ---: |
| 1,024 | 1.6 | 1.4 | 7.2 |
| 65,536 | 194 | 262 | 1,719 |
| 1,048,576 | 9,822 | 12,116 | 44,026 |
| 16,777,216 | 201,719 | 233,835 | 751,369 |

OTFFT time / FFTW time, data in the cache (below 1: OTFFT is faster):

| N | complex, 1 thread | real, 1 thread | DCT-II, 1 thread | complex, 12 threads | real, 12 threads | DCT-II, 12 threads |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.98 | 0.93 | 0.46 | 0.19 | 0.17 | 0.11 |
| 1,024 | 1.12 | 0.95 | 0.45 | 0.21 | 0.20 | 0.18 |
| 4,096 | 0.90 | 0.93 | 0.44 | 0.55 | 0.45 | 0.31 |
| 65,536 | 0.74 | 0.87 | 0.29 | 1.05 | 1.95¹ | 0.30 |
| 100,000 | 0.84 | 0.96 | 0.26 | 1.75 | 1.80 | 0.31 |
| 262,144 | 1.12 | 1.02 | 0.33 | 1.15 | 1.68 | 0.44 |
| 1,048,576 | 0.81 | 1.12 | 0.58 | 0.77 | 0.69 | 0.34 |
| 16,777,216 | 0.86 | 1.13 | 0.62 | 0.43 | 0.63 | 0.64 |

¹ About 1.2 since D72, which was merged after this run.

* **One thread:** the complex FFT is within 1.12x of FFTW at every length from 64 to 2^24, and faster at most
  lengths from 4,096. The real FFT is within 1.10x at most lengths; it is slowest at 2^19 to 2^21 and 1,000,000
  (up to 1.33x). The DCT-II is 1.6x to 3.8x faster than FFTW's. Prime lengths, which use Bluestein's algorithm,
  are 1.8x to 2.6x faster.
* **Against PocketFFT,** with one thread, OTFFT is 2.7x to 13x faster at every length from 64.
* **12 threads:** from 2^20, OTFFT is faster than FFTW (complex 0.43 to 0.93, real 0.58 to 0.90, DCT-II 0.34 to
  0.66). Below about 32,768, OTFFT runs on one thread, while FFTW's threaded plans pay for their threads, which is
  why the ratios there are small. At 65,536 to 524,288 with the data already in every core's cache, FFTW is up to
  1.8x faster; with data just written by one thread, OTFFT is within 1.10x there too.
* Each number comes from one process per library, so single values can be off by 10 to 20%. Other CPUs and the
  SSE2, AVX and AVX-512 backends were not measured in this run.

On a notebook CPU the picture is different. Measured on 2026-12-15 on an Intel Core Ultra 7 268V (4 performance and
4 efficiency cores, 8 threads, on mains power) in WSL2 (GCC 15.2, FFTW 3.3.10 with `FFTW_MEASURE`, OTFFT's AVX2
backend, one thread pinned), OTFFT / FFTW time, data in the cache:

| N | complex | real | DCT-II |
| ---: | ---: | ---: | ---: |
| 1,000 | 0.94 | 1.10 | 0.53 |
| 1,024 | 1.11 | 1.16 | 0.52 |
| 4,096 | 1.40 | 1.36 | 0.57 |
| 65,536 | 1.33 | 1.30 | 0.49 |
| 262,144 | 1.46 | 1.51 | 0.68 |
| 1,048,576 | 1.17 | 1.57 | 0.84 |
| 16,777,216 | 1.15 | 1.28 | 0.72 |

* **One thread:** here FFTW is faster than OTFFT for the complex and the real FFT at most lengths from 1,024 (complex
  0.97x to 1.46x of FFTW's time, real up to 1.78x). The DCT-II is 1.2x to 2.9x faster than FFTW's, and complex prime
  lengths (Bluestein) are 1.2x to 2x faster. OTFFT is 2.5x to 10x faster than PocketFFT.
* **8 threads:** the DCT-II is faster than FFTW from 2^20. The complex and real FFT are mixed (0.44 to 1.4 from
  2^20, 0.13 to 9.7 below it), and the numbers in a virtual machine vary a lot from run to run, so they are not a
  ranking.
* The SSE2 backend takes 1.4 to 1.6 times the AVX2 time at 4,096 and 2^20; AVX is within 14% of AVX2.
* The same CPU under native Windows with MSVC takes 0.91 to 1.10 times the WSL AVX2 time, one thread, complex.

The full table, with data just written by one thread as well, is in
[docs/benchmarks.md](docs/benchmarks.md#gap-snapshot-against-fftw-after-d63-to-d71); the notebook's is in
[docs/benchmarks.md](docs/benchmarks.md#snapshot-on-the-core-ultra-7-268v-wsl2-and-windows). How OTFFT got there, change by
change, is in [docs/perf-loop.md](docs/perf-loop.md).

The same notebook under native Windows (MSVC 19.5, 2026-12-15; FFTW not available there), complex FFT, one thread,
data in the cache, equivalent MFLOPS (higher is better):

| N | OTFFT | PocketFFT | KissFFT |
| ---: | ---: | ---: | ---: |
| 256 | 43,450 | 5,089 | 9,274 |
| 4,096 | 26,656 | 6,873 | 10,352 |
| 65,536 | 20,180 | 5,772 | 9,311 |
| 1,048,576 | 13,174 | 5,370 | 2,755 |

On 2026-11-24, before the performance work of 2026-12, the same machine gave OTFFT 42,646, 25,566, 13,639 and 6,280
MFLOPS at these lengths: up to twice as fast now (2.1x at 2^20).

On an Apple M4 (macOS 27.3, NEON backend, 2026-12-16; real FFT and DCT 2026-12-17), one thread, data in the cache, OTFFT time / time of Apple's
Accelerate and of FFTW 3.3.10 (`FFTW_MEASURE`, built with NEON):

| N | complex / Accelerate | complex / FFTW | real / Accelerate | real / FFTW | DCT-II / FFTW |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 0.73 | 1.04 | 0.78 | 1.01 | 0.80 |
| 4,096 | 0.80 | 1.01 | 0.76 | 0.99 | 0.74 |
| 16,384 | 0.75 | 0.98 | 0.91 | 1.19 | 0.74 |
| 65,536 | 0.65 | 1.05 | 0.83 | 1.27 | 0.72 |
| 262,144 | 0.64 | 0.99 | 0.78 | 1.26 | 0.75 |
| 1,048,576 | 0.76 | 0.69 | 0.79 | 1.24 | 0.75 |
| 4,194,304 | 0.82 | 0.78 | 0.95 | 1.07 | 0.79 |

* **Accelerate** is measured with interleaved complex data, as OTFFT takes it, so its time includes the conversion to its own
  layout. Without the conversion the complex FFT is 0.72 to 1.16 and the real FFT 0.81 to 1.16. Accelerate
  uses one thread; with 4 threads OTFFT's complex FFT takes 0.19 to 0.32 of its time from 2^15 (powers of two).
* **FFTW** is faster for the real FFT with one thread at most lengths. With 2, 4 and 10 threads OTFFT is faster for the complex FFT
  of every power of two from 2^15 to 2^22 (0.55 to 0.98 of FFTW's time) and as fast or faster for the real FFT from 2^16 (0.72 to
  1.02). For lengths that are not a power of two the complex FFT is about as fast as FFTW's from 48,000 (0.7 to 1.1 of its time, up to
  1.3 at 60,000), the real FFT from 2^16 too (0.7 to 1.2). FFTW is faster for lengths with a factor 11 or 13 (up to 2x), and with 2
  to 4 threads where OTFFT still runs on one: complex below 2^15 (up to 1.8x), real up to 2^16 (up to 1.7x).
* Details: [docs/benchmarks.md](docs/benchmarks.md#apple-m4-against-accelerate-and-fftw-d89).

To run the benchmarks yourself: `cmake -B build -DOTFFT_BUILD_BENCHMARKS=ON`, then `build/Release/otfft_bench` (see
[docs/benchmarks.md](docs/benchmarks.md)).

# Documentation
* [docs/spec/](docs/spec/README.md): what the library does, rule by rule
* [docs/decisions.md](docs/decisions.md): why it is built this way
* [docs/benchmarks.md](docs/benchmarks.md): speed against FFTW, PocketFFT, KissFFT and Accelerate
* [docs/ROADMAP.md](docs/ROADMAP.md): what is planned
* [AGENTS.md](AGENTS.md): rules for people and tools working on the code

# License
OTFFT is released under the MIT license (see [LICENSE](LICENSE); the notices of the original author and of this
fork are in [NOTICE](NOTICE)). The benchmark
tool uses PocketFFT and KissFFT (BSD, in `third_party/`) and, if you install it,
FFTW (GPL; never linked into the library).
