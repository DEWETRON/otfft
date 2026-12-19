Build and platforms
===================

Rules
-----

*   **BLD-1** `[done]` `cmake` configures the library and the tests on Linux.
    (CI: `.github/workflows/cmake.yml`, Ubuntu)
*   **BLD-2** `[built]` The library compiles with Visual Studio on Windows
    and GCC on Linux. CI (GitHub Actions) builds and tests both.
*   **BLD-3** `[built]` Backends `OTFFT_WITH_SSE2`, `OTFFT_WITH_AVX` and
    `OTFFT_WITH_AVX2` are switched in `CMakeLists.txt`. At least one must be
    on. 32 bit x86 targets get SSE2 only. An ARM64 target gets `OTFFT_WITH_NEON` and nothing else (BLD-16).
    `OTFFT_WITH_AVX512` is an option, see BLD-10.
*   **BLD-4** `[built]` OpenMP is the standard one. Thread count follows
    `OMP_NUM_THREADS`.
*   **BLD-5** `[done]` `ctest` runs the doctest suites in `unit_tests/`. doctest
    is vendored in `third_party/doctest`, so no test dependency needs
    installing. `-DOTFFT_BUILD_TESTS=OFF` skips the tests.
*   **BLD-6** `[built]` Public headers: `otfft.h`, `otfft_complex.h`,
    `otfft_fwd.h`, `otfft_types.h`, plus the generated `otfft_config.h`.
*   **BLD-7** `[done]` `-DOTFFT_BUILD_TOOLS=ON` (default OFF) builds `ffttune`.
    For each power-of-two length from 2^1 to 2^24 it times the seven
    algorithms of one backend (`--backend avx512|avx2|avx|sse2|neon`, default the first
    built one that the CPU can run, the one `OPTIMIZED_FFT_AUTO` uses; a backend the CPU cannot run is
    refused with a message, D93), checks each result against DIF4, and prints the fastest one per
    length and the matching `case` lines for the switch in
    `src/otfft_algo.cpp`. It changes no library file. With `--out FILE` it writes
    a tuning file (format: FAC-10): the `serial` table for one thread
    (`--threads 1`, the default) or the `threaded` table for more, with the CPU model,
    compiler and run settings as comment lines. It reads the file back with
    `OTFFT::loadTuningFile` and fails if the library rejects it. The
    built-in tables are changed only in a separate change.
    (`ffttune.smoke`, `ffttune.tuning_file` and `ffttune.tuning_file_threaded` in
    `ctest`; CI does not build the tools.)

*   **BLD-8** `[done]` `-DOTFFT_BUILD_EXAMPLES=ON` builds the programs in
    `examples/` (`complex_fft`, `real_fft`, `dct`, `bluestein`). The default is
    ON when otfft is the top-level project and OFF when it is added with
    `add_subdirectory`. Each program prints its results, compares them with a
    direct formula or a round trip, and returns 0 only if all checks pass.
    `ctest` runs them as `example.<name>` and also requires the line
    `<name>: ok`, so CI builds and runs them on Linux and Windows.

*   **BLD-9** `[done]` The three backends are compiled for the instruction set they are named
    for: SSE2 without AVX, AVX with AVX and without AVX2 and FMA, AVX2 with AVX2 and FMA. GCC
    and Clang get `-msse2`, `-mavx` and `-mavx2 -mfma`; MSVC `/arch:AVX` and `/arch:AVX2` (which
    includes FMA). (`otfft_backend_test: TestSse2BackendUsesNoAvx,
    TestAvxBackendUsesAvxWithoutFma, TestAvx2BackendUsesAvx2AndFma`; the Intel compiler branch
    in `CMakeLists.txt` is not covered.)

*   **BLD-10** `[done]` `-DOTFFT_WITH_AVX512=ON` (default OFF, 64 bit only) builds a fourth backend,
    `otfft_avx512`, from the same sources: GCC and Clang get `-mavx2 -mfma -mavx512f -mavx512dq
    -mavx512vl -mprefer-vector-width=256` (without the last, GCC 15 emitted 512-bit stores in shared
    `std::vector<complex_t>` instantiations that the linker then used for the other backends, D69), MSVC `/arch:AVX512`;
    the Intel compiler stops with an error. With either compiler the radix-8 and radix-16 kernels use 512-bit vectors (the
    helpers of `otfft_misc.h` are `__m512d` code when AVX512F and AVX512DQ are enabled; the GCC flag limits only what the
    compiler vectorizes itself, D95). The other backends are not compiled with AVX-512. (D32, D95.) (`otfft_backend_test: TestAvx512BackendUsesAvx512WithAvx2AndFma`
    and the `compiledWithAvx512` checks of the other backends; the GCC branch was built and tested, the MSVC
    branch was built and tested on an i7-1165G7 on 2026-12-19, the Clang branch was **not built**.)
*   **BLD-11** `[done]` With clang-cl (`-T ClangCL` in the Visual Studio generator) the library builds with the MSVC
    options: `/arch:` for the backends, `-mfma` added for AVX2 and AVX-512 (clang-cl does not enable FMA with
    `/arch:AVX2`), `-msse3` added for SSE2 (the SSE2 code uses SSE3 intrinsics). OpenMP needs `libomp` from
    the Visual Studio LLVM given to CMake by hand, see `.github/workflows/cmake.yml`. (D34.)
    (`otfft_backend_test`, and the whole suite in the CI job "windows-latest, clang-cl")
*   **BLD-12** `[done]` `-DOTFFT_BUILD_C_API=ON` (default OFF) builds `otfft_c`, the C interface of `capi.md`
    (`c_api/`), a shared library; `-DOTFFT_C_SHARED=OFF` builds a static one (a program then defines
    `OTFFT_C_STATIC`). The static OTFFT libraries are built position independent for the shared one. It also
    builds the C test programs `otfft_c_api_test`, `otfft_c_threads_test` and `otfft_c_threadprobe` (run with `OMP_NUM_THREADS=8`), which
    `ctest` runs. Built and run on Linux (GCC 15.2) and with MSVC on Windows (Visual Studio 2022, 2026-12-16), and on
    macOS ARM64 (Apple clang 21); of the CI jobs only the macOS one sets the option. (D79, D85.)
    (`otfft_c_api_test` in `ctest`)
*   **BLD-13** `[built]` The workflow `.github/workflows/release.yml` publishes the shared C library `otfft_c`
    as release assets: on the push of a tag `v*` (a tag containing `-` is a pre-release), and by hand with
    "Run workflow" (`publish` and an existing `tag`; without `publish` it builds and tests only). Targets:
    Windows x86-64 (MSVC), Linux x86-64 (GCC) and macOS ARM64 (Apple clang, BLD-17). Each target builds with `-DOTFFT_BUILD_C_API=ON` and runs the
    whole `ctest` suite; the publish job runs only if every target passed. Assets (names stable between
    releases): `otfft_c-windows-x86_64.dll`, `libotfft_c-linux-x86_64.so`, the debug symbols as a separate
    `otfft_c-windows-x86_64.pdb`, `LICENSE.txt` (the notices of `NOTICE`), `manifest.json` and `SHA256SUMS`.
    `manifest.json` (schema 1) lists, for each file: `name`, `install_name` (the name to save it as), `role`
    (`library`, `symbols`, `runtime`, `license`), `os`, `arch`, `target`, `library_version`, `abi_version`,
    `backends` (compiled in; `sse2`, `avx`, `avx2` and `avx512` on x86-64), `avx512_cpu_flags` (only with
    `avx512`), `compiler`, `git_commit`, `sha256`, `size`, and for a library the shared
    libraries it needs (`requires`: on Windows `VCOMP140.DLL` and the MSVC runtime, on Linux `libgomp.so.1` and
    the C++ runtime). `tools/release/otfft_fetch.py --tag TAG --out DIR` reads only the manifest, takes the
    library for the current machine, and refuses a file whose SHA-256 or size differs. Not built: Linux
    AArch64 (R2.2) and macOS x86-64.
    The runtime (D88): the libraries link OpenMP dynamically and need its runtime to load, also for a plan with one
    thread. Windows: `VCOMP140.DLL` from the Visual C++ Redistributable 2015-2022 (x64); Linux: `libgomp.so.1` and
    `libstdc++.so.6`; macOS: shipped with the library (BLD-17). The manifest names what each library loads
    (`requires`), and the release page says what to install (`release_tool.py manifest --notes`, the text "Runtime
    needed"; `selftest.py` checks that it names the target). There is no load-time check: a missing runtime is
    the system's own "library not found" error from the loader.
    The x86-64 libraries are built with `-DOTFFT_WITH_AVX512=ON` (D86): the AVX-512 backend is in the file, and
    `OTFFT_C_AUTO` chooses it on a CPU that can run it (D93; before D93 it was used only when a caller asked for
    `OTFFT_C_AVX512`) (FAC-14, CAPI-5). A client that names it checks the CPU first: the backend needs `avx512_cpu_flags` = AVX2, FMA, AVX512F, AVX512DQ and
    AVX512VL, and an operating system that saves the ZMM and opmask registers (not AVX512BW or AVX512CD, which
    every CPU with these three also has; MSVC and clang-cl may use them). On a CPU without them the library
    loads, `AUTO` works, `otfft_c_backend_available(OTFFT_C_AVX512)` returns 0 and a request fails with
    `OTFFT_C_UNSUPPORTED_BACKEND`.
    Checked: `tools/release/selftest.py` (package, manifest, fetch, load the library and transform, wrong target, wrong ABI, damaged file) on
    Windows with the MSVC DLL and on Linux with the GCC library, 2026-12-16 (without the load step, which is newer),
    and on macOS. The build jobs for Windows and Linux passed on GitHub in pull request #118. The whole
    workflow ran for the tag `v11.6.0-rc1` (2026-12-16, all three targets, before D86): the pre-release was published, and
    `otfft_fetch.py` and `loadtest.py` passed with it on an Apple M4. (D80.)
    With the AVX-512 backend built in, checked on 2026-12-16 on a CPU without AVX-512 (Core Ultra 7 268V; Windows MSVC and
    Linux GCC): the library loads, `ctest` of the C interface passes, `otfft_c_backend_available(OTFFT_C_AVX512)` is 0 and
    a request returns `UNSUPPORTED_BACKEND`. On a CPU with AVX-512 (Ryzen 9 9950X, Windows 11), the same MSVC library built
    with the backend: `otfft_c_backend_available` is 1 for all four backends, `otfft_c_api_test` (3982 checks, with the
    AVX-512 plans) and `otfft_c_threads_test` pass, 2026-12-16. Not checked: Linux on a CPU with AVX-512 (the CI job
    "ubuntu-latest, AVX-512 backend" tests the backend in the C++ library, not the shared C library), and the library
    file that the release workflow makes (the one tested was built by hand with the same options). (D86.)
*   **BLD-14** `[built]` The architecture is the one the compiler builds for, also when it is not the one of the
    build machine. `cmake` stops with a message for a target that is neither x86 nor ARM64 macOS (other ARM64
    systems wait for R2.2) and, on macOS, for more than one entry in `CMAKE_OSX_ARCHITECTURES`. `ctest` does not
    check the messages. (D81, D82.)
*   **BLD-15** `[built]` On macOS with Apple's compiler the OpenMP runtime is `libomp` from Homebrew
    (`brew install libomp`), found without further options, or the one in `-DOpenMP_ROOT=DIR`; without one
    `cmake` stops and says so. A program that links `otfft` gets the runtime with it. With it the library for
    Intel Macs, the tests, the tools, the examples and the C interface compile and link (cross-built on an Apple
    M4, 2026-12-16, against a stub of the x86-64 `libomp`). **They were not run**: no Intel Mac was used, and
    the macOS job in CI is ARM64. (D81.)
*   **BLD-16** `[done]` On ARM64 macOS the library is built with one backend, `otfft_neon`. With Clang it uses the
    complex multiply-add instructions (FCMA), which every Apple CPU with ARM64 macOS has; a compiler target
    without them gets multiply-add code with the same results up to rounding. `-DOTFFT_WITH_AVX512=ON`
    stops in `cmake` there. Built and
    tested with Apple clang 21 and GCC 15 on an Apple M4, and in the CI job "macos-latest, NEON backend". (D82.)
    (`otfft_backend_test: TestNeonBackendUsesFcma`, and the whole suite)
*   **BLD-17** `[built]` The macOS ARM64 release assets are `libotfft_c-macos-aarch64.dylib`, its OpenMP runtime
    `libomp-macos-aarch64.dylib` (role `runtime`, Homebrew's build of LLVM's, `origin` in the manifest) and
    `LICENSE-libomp.txt`. The library loads `libomp.dylib` from its own directory and nothing from Homebrew; both
    files are signed ad hoc. `min_os` in the manifest is the oldest macOS version both run on (15.0 from the workflow).
    `otfft_fetch.py` saves all of them on a Mac and none of them elsewhere. A process that already has another LLVM
    OpenMP runtime loaded is aborted by the runtime ("OMP: Error #15"): replace `libomp.dylib` next to the library with a
    link to the program's own. (D85.) (`tools/release/selftest.py` with `loadtest.py`: no path outside the system, the
    runtime in use is the one next to the library, a threaded transform on NEON. Run on an Apple M4.)

Decided
-------

*   D3: one library per backend, chosen at run time.
*   D12: `ffttune` prints the algorithm table, it does not generate library files.
*   D23: `ffttune --out` writes a tuning file, not `case` lines.
*   D18: the examples check themselves and run under `ctest`.
*   D21: the AVX2 backend is kept and built with FMA.
*   D79: the C interface is an opt-in target (BLD-12).
*   D80: release assets are the shared C library with a manifest, per platform (BLD-13).
*   D86: the x86-64 release libraries contain the AVX-512 backend, opt-in only (BLD-13).
*   D88: the OpenMP runtime is a documented requirement, not linked in (BLD-13); the thresholds are measured from outside (CFFT-11).
*   D82: the NEON backend, ARM64 macOS only so far (BLD-16).
*   D81: macOS builds use Homebrew's `libomp` and one architecture per build (BLD-14, BLD-15).
*   D85: the macOS release brings its OpenMP runtime along (BLD-17).

Questions
---------


*   None open.
