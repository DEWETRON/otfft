Baseline: a. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: none

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 2097152 | resident | OTFFT-avx2 | b | 20/20 | 23.77 (1.05) | 23.78 (1.04) | 1.000 | 0.997 - 1.009 | 0.46 | 2 | same |
| complex | 2097152 | resident | PocketFFT | b | 20/20 | 69.96 (1.03) | 69.80 (1.02) | 0.998 | 0.994 - 0.999 | 0.68 | 2 | same |
| complex | 4194304 | resident | OTFFT-avx2 | b | 20/20 | 52.65 (1.16) | 53.50 (1.64) | 1.016 | 0.964 - 1.055 | 0.45 | 68 | unclear |
| complex | 4194304 | resident | PocketFFT | b | 20/20 | 173.86 (1.01) | 173.60 (1.02) | 0.999 | 0.996 - 1.001 | 0.61 | 2 | same |
| complex | 8388608 | resident | OTFFT-avx2 | b | 20/20 | 153.03 (1.01) | 153.28 (1.01) | 1.002 | 0.998 - 1.004 | 0.43 | 2 | same |
| complex | 8388608 | resident | PocketFFT | b | 20/20 | 368.58 (1.04) | 367.85 (1.02) | 0.998 | 0.992 - 1.002 | 0.57 | 2 | same |
| complex | 16777216 | resident | OTFFT-avx2 | b | 20/20 | 445.36 (1.41) | 440.09 (1.45) | 0.988 | 0.849 - 1.121 | 0.50 | 633 | unclear |
| complex | 16777216 | resident | PocketFFT | b | 20/20 | 771.33 (1.02) | 771.29 (1.03) | 1.000 | 0.996 - 1.002 | 0.56 | 2 | same |

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 2097152 | resident | OTFFT-avx2 | b | 20/20 | 23.73 (1.01) | 23.74 (1.02) | 1.000 | 0.996 - 1.004 | 0.47 | 2 | same |
| complex | 2097152 | resident | PocketFFT | b | 20/20 | 69.66 (1.01) | 69.58 (1.01) | 0.999 | 0.996 - 1.002 | 0.57 | 2 | same |
| complex | 4194304 | resident | OTFFT-avx2 | b | 20/20 | 51.09 (1.02) | 51.20 (1.03) | 1.002 | 1.000 - 1.004 | 0.36 | 2 | same |
| complex | 4194304 | resident | PocketFFT | b | 20/20 | 173.47 (1.01) | 173.61 (1.01) | 1.001 | 0.998 - 1.003 | 0.42 | 2 | same |
| complex | 8388608 | resident | OTFFT-avx2 | b | 20/20 | 154.06 (1.01) | 154.28 (1.01) | 1.001 | 0.996 - 1.004 | 0.49 | 2 | same |
| complex | 8388608 | resident | PocketFFT | b | 20/20 | 374.56 (1.03) | 375.04 (1.02) | 1.001 | 0.994 - 1.010 | 0.46 | 3 | same |
| complex | 16777216 | resident | OTFFT-avx2 | b | 20/20 | 318.72 (1.03) | 318.24 (1.01) | 0.998 | 0.998 - 1.001 | 0.59 | 2 | same |
| complex | 16777216 | resident | PocketFFT | b | 20/20 | 735.26 (1.01) | 736.37 (1.01) | 1.002 | 0.999 - 1.004 | 0.45 | 2 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 2097152 | resident | OTFFT-avx2 | b | 20/20 | 60.30 (1.41) | 60.39 (1.39) | 1.001 | 0.997 - 1.006 | 0.45 | 2 | same |
| complex | 2097152 | resident | PocketFFT | b | 20/20 | 80.58 (1.02) | 80.59 (1.01) | 1.000 | 0.998 - 1.005 | 0.41 | 2 | same |
| complex | 4194304 | resident | OTFFT-avx2 | b | 20/20 | 94.86 (1.15) | 94.89 (1.10) | 1.000 | 0.999 - 1.003 | 0.46 | 2 | same |
| complex | 4194304 | resident | PocketFFT | b | 20/20 | 182.25 (1.03) | 183.10 (1.06) | 1.005 | 1.001 - 1.010 | 0.30 | 2 | same |
| complex | 8388608 | resident | OTFFT-avx2 | b | 20/20 | 160.29 (1.04) | 160.21 (1.05) | 1.000 | 0.992 - 1.010 | 0.51 | 3 | same |
| complex | 8388608 | resident | PocketFFT | b | 20/20 | 391.12 (1.04) | 390.13 (1.04) | 0.997 | 0.990 - 1.006 | 0.56 | 3 | same |
| complex | 16777216 | resident | OTFFT-avx2 | b | 20/20 | 468.86 (1.55) | 471.06 (1.39) | 1.005 | 0.996 - 1.012 | 0.42 | 3 | same |
| complex | 16777216 | resident | PocketFFT | b | 20/20 | 789.23 (1.06) | 788.60 (1.04) | 0.999 | 0.997 - 1.004 | 0.53 | 2 | same |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 2097152 | resident | OTFFT-avx2 | b | 1.001 | none same, scatter same, contiguous same |
| complex | 2097152 | resident | PocketFFT | b | 0.999 | none same, scatter same, contiguous same |
| complex | 4194304 | resident | OTFFT-avx2 | b | 1.006 | none unclear, scatter same, contiguous same |
| complex | 4194304 | resident | PocketFFT | b | 1.001 | none same, scatter same, contiguous same |
| complex | 8388608 | resident | OTFFT-avx2 | b | 1.001 | none same, scatter same, contiguous same |
| complex | 8388608 | resident | PocketFFT | b | 0.999 | none same, scatter same, contiguous same |
| complex | 16777216 | resident | OTFFT-avx2 | b | 0.997 | none unclear, scatter same, contiguous same |
| complex | 16777216 | resident | PocketFFT | b | 1.000 | none same, scatter same, contiguous same |
