Baseline: plain. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 100000 | fresh | OTFFT-avx2 | nty | 20/20 | 0.42 (1.03) | 0.42 (1.11) | 0.990 | 0.977 - 1.007 | 0.66 | 8 | same |
| complex | 100000 | resident | OTFFT-avx2 | nty | 20/20 | 0.29 (1.13) | 0.26 (1.20) | 0.881 | 0.875 - 0.890 | 0.95 | 3 | faster |
| complex | 1000000 | fresh | OTFFT-avx2 | nty | 20/20 | 3.11 (1.03) | 3.10 (1.21) | 0.998 | 0.991 - 1.001 | 0.64 | 2 | same |
| complex | 1000000 | resident | OTFFT-avx2 | nty | 20/20 | 1.46 (1.21) | 1.34 (1.34) | 0.918 | 0.910 - 0.923 | 0.86 | 2 | faster |
| dct | 100000 | fresh | OTFFT-avx2 | nty | 20/20 | 0.33 (1.07) | 0.33 (1.08) | 1.003 | 0.982 - 1.022 | 0.45 | 14 | same |
| dct | 100000 | resident | OTFFT-avx2 | nty | 20/20 | 0.32 (1.06) | 0.32 (1.08) | 1.004 | 0.981 - 1.023 | 0.45 | 15 | same |
| dct | 1000000 | fresh | OTFFT-avx2 | nty | 20/20 | 5.99 (1.13) | 6.00 (1.13) | 1.002 | 0.995 - 1.031 | 0.46 | 11 | unclear |
| dct | 1000000 | resident | OTFFT-avx2 | nty | 20/20 | 5.22 (1.11) | 5.23 (1.12) | 1.001 | 0.994 - 1.033 | 0.47 | 12 | unclear |
| real | 100000 | fresh | OTFFT-avx2 | nty | 20/20 | 0.27 (1.08) | 0.27 (1.07) | 0.992 | 0.976 - 1.002 | 0.65 | 6 | same |
| real | 100000 | resident | OTFFT-avx2 | nty | 20/20 | 0.25 (1.09) | 0.25 (1.08) | 0.992 | 0.969 - 1.006 | 0.66 | 12 | same |
| real | 1000000 | fresh | OTFFT-avx2 | nty | 20/20 | 2.93 (1.16) | 2.89 (1.15) | 0.985 | 0.979 - 0.994 | 0.79 | 2 | same |
| real | 1000000 | resident | OTFFT-avx2 | nty | 20/20 | 1.68 (1.18) | 1.56 (1.18) | 0.927 | 0.914 - 0.935 | 0.88 | 5 | faster |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 100000 | fresh | OTFFT-avx2 | nty | 20/20 | 0.42 (1.13) | 0.41 (1.09) | 0.988 | 0.964 - 1.000 | 0.71 | 11 | same |
| complex | 100000 | resident | OTFFT-avx2 | nty | 20/20 | 0.29 (1.18) | 0.26 (1.03) | 0.876 | 0.870 - 0.883 | 1.00 | 2 | faster |
| complex | 1000000 | fresh | OTFFT-avx2 | nty | 20/20 | 3.05 (1.28) | 2.97 (1.18) | 0.974 | 0.962 - 0.981 | 0.95 | 4 | same |
| complex | 1000000 | resident | OTFFT-avx2 | nty | 20/20 | 1.46 (1.29) | 1.31 (1.33) | 0.895 | 0.888 - 0.904 | 0.96 | 3 | faster |
| dct | 100000 | fresh | OTFFT-avx2 | nty | 20/20 | 0.33 (1.07) | 0.33 (1.10) | 0.990 | 0.970 - 1.011 | 0.61 | 14 | same |
| dct | 100000 | resident | OTFFT-avx2 | nty | 20/20 | 0.32 (1.07) | 0.32 (1.11) | 1.001 | 0.968 - 1.024 | 0.54 | 26 | same |
| dct | 1000000 | fresh | OTFFT-avx2 | nty | 20/20 | 5.97 (1.15) | 5.98 (1.13) | 1.001 | 0.994 - 1.011 | 0.45 | 3 | same |
| dct | 1000000 | resident | OTFFT-avx2 | nty | 20/20 | 5.20 (1.14) | 5.23 (1.12) | 1.007 | 0.999 - 1.017 | 0.39 | 3 | same |
| real | 100000 | fresh | OTFFT-avx2 | nty | 20/20 | 0.27 (1.04) | 0.27 (1.06) | 1.002 | 0.986 - 1.019 | 0.50 | 10 | same |
| real | 100000 | resident | OTFFT-avx2 | nty | 20/20 | 0.25 (1.08) | 0.25 (1.07) | 1.003 | 0.978 - 1.018 | 0.54 | 14 | same |
| real | 1000000 | fresh | OTFFT-avx2 | nty | 20/20 | 2.93 (1.21) | 2.85 (1.12) | 0.975 | 0.959 - 0.990 | 0.83 | 9 | same |
| real | 1000000 | resident | OTFFT-avx2 | nty | 20/20 | 1.68 (1.23) | 1.56 (1.20) | 0.926 | 0.908 - 0.931 | 0.96 | 6 | faster |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 100000 | fresh | OTFFT-avx2 | nty | 0.989 | scatter same, contiguous same |
| complex | 100000 | resident | OTFFT-avx2 | nty | 0.878 | scatter faster, contiguous faster |
| complex | 1000000 | fresh | OTFFT-avx2 | nty | 0.986 | scatter same, contiguous same |
| complex | 1000000 | resident | OTFFT-avx2 | nty | 0.906 | scatter faster, contiguous faster |
| dct | 100000 | fresh | OTFFT-avx2 | nty | 0.996 | scatter same, contiguous same |
| dct | 100000 | resident | OTFFT-avx2 | nty | 1.003 | scatter same, contiguous same |
| dct | 1000000 | fresh | OTFFT-avx2 | nty | 1.001 | scatter unclear, contiguous same |
| dct | 1000000 | resident | OTFFT-avx2 | nty | 1.004 | scatter unclear, contiguous same |
| real | 100000 | fresh | OTFFT-avx2 | nty | 0.997 | scatter same, contiguous same |
| real | 100000 | resident | OTFFT-avx2 | nty | 0.997 | scatter same, contiguous same |
| real | 1000000 | fresh | OTFFT-avx2 | nty | 0.980 | scatter same, contiguous same |
| real | 1000000 | resident | OTFFT-avx2 | nty | 0.927 | scatter faster, contiguous faster |
