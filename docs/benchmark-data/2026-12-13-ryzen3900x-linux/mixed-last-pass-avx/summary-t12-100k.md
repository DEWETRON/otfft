Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 100000 | fresh | OTFFT-avx2 | endymm | 30/30 | 0.42 (1.15) | 0.42 (1.14) | 1.004 | 0.986 - 1.029 | 0.43 | 23 | same |
| complex | 100000 | resident | OTFFT-avx2 | endymm | 30/30 | 0.26 (1.20) | 0.26 (1.15) | 0.992 | 0.985 - 1.010 | 0.59 | 8 | same |
| complex | 1000000 | fresh | OTFFT-avx2 | endymm | 30/30 | 3.08 (1.25) | 3.06 (1.19) | 0.994 | 0.986 - 0.998 | 0.68 | 2 | same |
| complex | 1000000 | resident | OTFFT-avx2 | endymm | 30/30 | 1.33 (1.36) | 1.30 (1.29) | 0.978 | 0.970 - 0.987 | 0.81 | 4 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 100000 | fresh | OTFFT-avx2 | endymm | 30/30 | 0.42 (1.14) | 0.42 (1.17) | 1.017 | 0.994 - 1.042 | 0.36 | 27 | unclear |
| complex | 100000 | resident | OTFFT-avx2 | endymm | 30/30 | 0.26 (1.21) | 0.25 (1.17) | 0.987 | 0.975 - 1.002 | 0.67 | 10 | same |
| complex | 1000000 | fresh | OTFFT-avx2 | endymm | 30/30 | 2.98 (1.21) | 2.96 (1.21) | 0.994 | 0.987 - 0.997 | 0.76 | 2 | same |
| complex | 1000000 | resident | OTFFT-avx2 | endymm | 30/30 | 1.32 (1.36) | 1.29 (1.35) | 0.976 | 0.962 - 0.988 | 0.80 | 9 | same |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 100000 | fresh | OTFFT-avx2 | endymm | 1.010 | scatter same, contiguous unclear |
| complex | 100000 | resident | OTFFT-avx2 | endymm | 0.990 | scatter same, contiguous same |
| complex | 1000000 | fresh | OTFFT-avx2 | endymm | 0.994 | scatter same, contiguous same |
| complex | 1000000 | resident | OTFFT-avx2 | endymm | 0.977 | scatter same, contiguous same |

