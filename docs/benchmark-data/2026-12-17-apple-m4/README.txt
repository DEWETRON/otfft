Real FFT with the NEON backend on an Apple M4, macOS 27.3, Apple clang 21, 2026-12-17 (D90).
docs/benchmarks.md, "NEON: a work buffer of its own for the FFT inside the real FFT (D90)".

ab/             summaries of benchmarks/ab.py, master 6b2e943 (base) against the branch (new), T threads, 5 processes
fftw/           otfft_bench of the branch with FFTW 3.3.10 and Accelerate, one thread, 3 processes
inverse/        probe.cpp and times.txt: "variant-threads-process kind threads N median_us"; new = buffer on at every length
                from 4096, before the rule was set
prototypes.txt  ratios to master of other layouts (v1: the one used) and of RealDIT ported to NEON (dit; _p: padding,
                _yw: work area in the output)
realdit/        the one-pass real FFT with several threads (D91), docs/benchmarks.md, "NEON: the one-pass real FFT with several
                threads (D91)": ab-tT.csv: summaries of ab.py, master 3aa2424 (base) against the branch (new), final rule;
                variants.txt: buf and dir at every length against master, printed by probe.cpp; rule.txt: master against
                the branch with the first rule (it still had 131,072 with 6 or more threads); fftw/: otfft_bench, first rule
threaded-fft/   the TwoPhase of the NEON backend (D92), docs/benchmarks.md, "NEON: a two-phase FFT of its own for several
                threads (D92)": ab-tT.csv: summaries of ab.py, master b38da1f (base) against the branch (new), T threads, 5
                processes; first-rule-tT.csv: the same before RealDIT and the work buffer were changed (nodit: without
                RealDIT); workbuffer-tT.csv: the work buffer of D90 as in D90 (base), at every length (new) and never
                (nodit), 4 processes; roundtrip-tT.csv: complex FFT and inverse (nodit: with the buffer rule of D90);
                inverse.txt: real FFT and DCT, "version-threads-process kind threads N median_us" (base, final: buffer rule
                of D90, fin2: the branch); fftw/: otfft_bench of the branch, T threads, process P; sweep.txt: splits m
                (log2 M), strips c and thread caps of the prototype (sweep.cpp, proto.h), "log2N threads variant median
                min" in us, two runs; first-prototype.txt: tw0/tw1 full/split factor table, st/dyn static/dynamic strips
