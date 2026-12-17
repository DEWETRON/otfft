NEON tuning on an Apple M4 (4 performance and 6 efficiency cores), macOS 27.3, Apple clang 21, 2026-12-16 (D83).
docs/benchmarks.md, "Algorithm tables of the NEON backend (D83)".

probe/  probe.cpp and probe2.cpp time the algorithm classes directly, with a chosen distance of the work buffer.
        Columns: length (log2 N for powers of two, N for m-, l-, l2-), class, distance in bytes modulo 16384, threads,
        median and minimum in us of one fwd0 plus one invn. -tT: threads, -rR: process.
        offset-t1, o-   distances, powers of two
        a-              all classes, powers of two, distance 5824
        m-, l-, l2-     mixed radix against TwoPhaseMixed
ab/     summaries of benchmarks/ab.py, master 7cb4f8e (base) against the branch (new): tT with T threads, 5 processes;
        dct17: 2^16 and 2^17, one thread, 25 processes; small10: 256 to 512, 10 threads, 15 processes.
libraries/  otfft_bench with OTFFT, FFTW 3.3.10, Accelerate, PocketFFT and KissFFT (D89; docs/benchmarks.md, "Apple M4 against
        Accelerate and FFTW"): tT-pP.csv with T threads, process P; runs.txt: start times and load averages.
        --kinds complex,real,dct --sizes pow2all,smooth,prime --min-n 64 --max-n 4194304
