Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 1048576 | resident | OTFFT-avx2 | strips22 | 20/20 | 11.61 (1.01) | 11.60 (1.06) | 0.999 | 0.996 - 1.005 | 0.51 | 2 | same |
| complex | 2097152 | resident | OTFFT-avx2 | strips22 | 20/20 | 25.20 (1.06) | 22.58 (1.05) | 0.896 | 0.893 - 0.900 | 1.00 | 2 | faster |
| complex | 4194304 | resident | OTFFT-avx2 | strips22 | 20/20 | 48.27 (1.01) | 42.07 (1.07) | 0.872 | 0.868 - 0.904 | 1.00 | 14 | faster |
| complex | 8388608 | resident | OTFFT-avx2 | strips22 | 20/20 | 154.03 (1.01) | 154.20 (1.02) | 1.001 | 0.996 - 1.004 | 0.53 | 2 | same |
| complex | 16777216 | resident | OTFFT-avx2 | strips22 | 20/20 | 318.42 (1.01) | 318.52 (1.01) | 1.000 | 0.998 - 1.002 | 0.41 | 2 | same |
| dct | 1048576 | resident | OTFFT-avx2 | strips22 | 20/20 | 8.05 (1.01) | 8.04 (1.01) | 1.000 | 0.998 - 1.003 | 0.47 | 2 | same |
| dct | 2097152 | resident | OTFFT-avx2 | strips22 | 20/20 | 18.02 (1.02) | 18.01 (1.03) | 0.999 | 0.997 - 1.003 | 0.51 | 2 | same |
| dct | 4194304 | resident | OTFFT-avx2 | strips22 | 20/20 | 39.97 (1.02) | 39.94 (1.02) | 0.999 | 0.996 - 1.003 | 0.56 | 2 | same |
| dct | 8388608 | resident | OTFFT-avx2 | strips22 | 20/20 | 88.30 (1.01) | 80.52 (1.02) | 0.912 | 0.910 - 0.914 | 1.00 | 2 | faster |
| dct | 16777216 | resident | OTFFT-avx2 | strips22 | 20/20 | 235.23 (1.01) | 234.68 (1.02) | 0.998 | 0.996 - 0.999 | 0.80 | 2 | same |
| real | 1048576 | resident | OTFFT-avx2 | strips22 | 20/20 | 4.86 (1.02) | 4.85 (1.03) | 0.999 | 0.995 - 1.006 | 0.47 | 2 | same |
| real | 2097152 | resident | OTFFT-avx2 | strips22 | 20/20 | 11.70 (1.02) | 11.69 (1.01) | 0.999 | 0.997 - 1.001 | 0.61 | 2 | same |
| real | 4194304 | resident | OTFFT-avx2 | strips22 | 20/20 | 26.69 (1.02) | 26.71 (1.02) | 1.000 | 0.998 - 1.003 | 0.43 | 2 | same |
| real | 8388608 | resident | OTFFT-avx2 | strips22 | 20/20 | 59.88 (1.02) | 56.03 (1.05) | 0.936 | 0.933 - 0.941 | 1.00 | 2 | faster |
| real | 16777216 | resident | OTFFT-avx2 | strips22 | 20/20 | 187.66 (1.01) | 187.59 (1.01) | 1.000 | 0.996 - 1.003 | 0.57 | 2 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 1048576 | resident | OTFFT-avx2 | strips22 | 20/20 | 13.30 (1.09) | 13.28 (1.02) | 0.999 | 0.997 - 1.002 | 0.57 | 2 | same |
| complex | 2097152 | resident | OTFFT-avx2 | strips22 | 20/20 | 75.18 (1.14) | 30.05 (1.03) | 0.400 | 0.398 - 0.401 | 1.00 | 2 | faster |
| complex | 4194304 | resident | OTFFT-avx2 | strips22 | 20/20 | 110.95 (1.12) | 72.70 (1.53) | 0.655 | 0.654 - 0.657 | 1.00 | 2 | faster |
| complex | 8388608 | resident | OTFFT-avx2 | strips22 | 20/20 | 160.90 (1.12) | 160.93 (1.09) | 1.000 | 0.988 - 1.018 | 0.47 | 8 | same |
| complex | 16777216 | resident | OTFFT-avx2 | strips22 | 20/20 | 469.38 (1.62) | 472.35 (1.56) | 1.006 | 0.998 - 1.011 | 0.40 | 2 | same |
| dct | 1048576 | resident | OTFFT-avx2 | strips22 | 20/20 | 8.09 (1.02) | 8.07 (1.02) | 0.998 | 0.994 - 1.000 | 0.68 | 2 | same |
| dct | 2097152 | resident | OTFFT-avx2 | strips22 | 20/20 | 18.76 (1.03) | 18.82 (1.04) | 1.004 | 0.998 - 1.009 | 0.40 | 2 | same |
| dct | 4194304 | resident | OTFFT-avx2 | strips22 | 20/20 | 41.00 (1.06) | 40.61 (1.09) | 0.991 | 0.980 - 1.004 | 0.60 | 5 | same |
| dct | 8388608 | resident | OTFFT-avx2 | strips22 | 20/20 | 194.21 (1.32) | 105.15 (1.25) | 0.541 | 0.539 - 0.542 | 1.00 | 2 | faster |
| dct | 16777216 | resident | OTFFT-avx2 | strips22 | 20/20 | 395.14 (1.65) | 394.08 (1.40) | 0.997 | 0.942 - 0.999 | 0.73 | 29 | unclear |
| real | 1048576 | resident | OTFFT-avx2 | strips22 | 20/20 | 4.90 (1.33) | 4.90 (1.09) | 0.999 | 0.993 - 1.010 | 0.47 | 3 | same |
| real | 2097152 | resident | OTFFT-avx2 | strips22 | 20/20 | 12.74 (1.18) | 12.78 (1.14) | 1.003 | 0.993 - 1.021 | 0.45 | 7 | same |
| real | 4194304 | resident | OTFFT-avx2 | strips22 | 20/20 | 29.11 (1.16) | 29.57 (1.05) | 1.016 | 0.992 - 1.021 | 0.41 | 8 | same |
| real | 8388608 | resident | OTFFT-avx2 | strips22 | 20/20 | 128.26 (1.10) | 86.02 (1.36) | 0.671 | 0.657 - 0.681 | 1.00 | 11 | faster |
| real | 16777216 | resident | OTFFT-avx2 | strips22 | 20/20 | 236.34 (1.35) | 236.06 (1.20) | 0.999 | 0.987 - 1.007 | 0.53 | 4 | same |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 1048576 | resident | OTFFT-avx2 | strips22 | 0.999 | scatter same, contiguous same |
| complex | 2097152 | resident | OTFFT-avx2 | strips22 | 0.599 | scatter faster, contiguous faster |
| complex | 4194304 | resident | OTFFT-avx2 | strips22 | 0.756 | scatter faster, contiguous faster |
| complex | 8388608 | resident | OTFFT-avx2 | strips22 | 1.001 | scatter same, contiguous same |
| complex | 16777216 | resident | OTFFT-avx2 | strips22 | 1.003 | scatter same, contiguous same |
| dct | 1048576 | resident | OTFFT-avx2 | strips22 | 0.999 | scatter same, contiguous same |
| dct | 2097152 | resident | OTFFT-avx2 | strips22 | 1.001 | scatter same, contiguous same |
| dct | 4194304 | resident | OTFFT-avx2 | strips22 | 0.995 | scatter same, contiguous same |
| dct | 8388608 | resident | OTFFT-avx2 | strips22 | 0.703 | scatter faster, contiguous faster |
| dct | 16777216 | resident | OTFFT-avx2 | strips22 | 0.997 | scatter same, contiguous unclear |
| real | 1048576 | resident | OTFFT-avx2 | strips22 | 0.999 | scatter same, contiguous same |
| real | 2097152 | resident | OTFFT-avx2 | strips22 | 1.001 | scatter same, contiguous same |
| real | 4194304 | resident | OTFFT-avx2 | strips22 | 1.008 | scatter same, contiguous same |
| real | 8388608 | resident | OTFFT-avx2 | strips22 | 0.792 | scatter faster, contiguous faster |
| real | 16777216 | resident | OTFFT-avx2 | strips22 | 0.999 | scatter same, contiguous same |
