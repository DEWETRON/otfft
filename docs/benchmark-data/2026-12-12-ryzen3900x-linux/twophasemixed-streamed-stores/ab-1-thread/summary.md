Baseline: plain. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 100000 | fresh | OTFFT-avx2 | nty | 20/20 | 0.41 (1.03) | 0.41 (1.04) | 0.999 | 0.997 - 1.003 | 0.49 | 2 | same |
| complex | 100000 | resident | OTFFT-avx2 | nty | 20/20 | 0.38 (1.04) | 0.38 (1.05) | 1.000 | 0.997 - 1.003 | 0.51 | 2 | same |
| complex | 1000000 | fresh | OTFFT-avx2 | nty | 20/20 | 13.11 (1.04) | 12.47 (1.04) | 0.951 | 0.941 - 0.955 | 1.00 | 2 | unclear |
| complex | 1000000 | resident | OTFFT-avx2 | nty | 20/20 | 12.16 (1.04) | 10.88 (1.05) | 0.894 | 0.889 - 0.900 | 1.00 | 2 | faster |
| dct | 100000 | fresh | OTFFT-avx2 | nty | 20/20 | 0.32 (1.05) | 0.32 (1.04) | 1.002 | 0.999 - 1.006 | 0.32 | 2 | same |
| dct | 100000 | resident | OTFFT-avx2 | nty | 20/20 | 0.31 (1.05) | 0.31 (1.05) | 1.000 | 0.997 - 1.003 | 0.52 | 2 | same |
| dct | 1000000 | fresh | OTFFT-avx2 | nty | 20/20 | 9.17 (1.04) | 9.19 (1.08) | 1.003 | 0.996 - 1.008 | 0.42 | 2 | same |
| dct | 1000000 | resident | OTFFT-avx2 | nty | 20/20 | 8.44 (1.05) | 8.48 (1.08) | 1.004 | 0.995 - 1.012 | 0.41 | 3 | same |
| real | 100000 | fresh | OTFFT-avx2 | nty | 20/20 | 0.26 (1.05) | 0.26 (1.03) | 1.002 | 0.999 - 1.003 | 0.43 | 2 | same |
| real | 100000 | resident | OTFFT-avx2 | nty | 20/20 | 0.24 (1.05) | 0.24 (1.05) | 1.002 | 0.999 - 1.009 | 0.34 | 2 | same |
| real | 1000000 | fresh | OTFFT-avx2 | nty | 20/20 | 6.76 (1.03) | 6.79 (1.06) | 1.004 | 0.997 - 1.010 | 0.41 | 2 | same |
| real | 1000000 | resident | OTFFT-avx2 | nty | 20/20 | 5.43 (1.09) | 5.46 (1.13) | 1.005 | 0.993 - 1.047 | 0.38 | 24 | unclear |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 100000 | fresh | OTFFT-avx2 | nty | 20/20 | 0.41 (1.01) | 0.41 (1.04) | 1.000 | 0.998 - 1.002 | 0.52 | 2 | same |
| complex | 100000 | resident | OTFFT-avx2 | nty | 20/20 | 0.38 (1.04) | 0.38 (1.04) | 0.997 | 0.996 - 1.002 | 0.60 | 2 | same |
| complex | 1000000 | fresh | OTFFT-avx2 | nty | 20/20 | 12.75 (1.04) | 12.28 (1.02) | 0.963 | 0.955 - 0.967 | 1.00 | 2 | same |
| complex | 1000000 | resident | OTFFT-avx2 | nty | 20/20 | 11.61 (1.03) | 10.71 (1.04) | 0.923 | 0.914 - 0.929 | 1.00 | 3 | faster |
| dct | 100000 | fresh | OTFFT-avx2 | nty | 20/20 | 0.32 (1.05) | 0.32 (1.04) | 1.002 | 0.999 - 1.004 | 0.40 | 2 | same |
| dct | 100000 | resident | OTFFT-avx2 | nty | 20/20 | 0.31 (1.03) | 0.31 (1.04) | 1.001 | 0.997 - 1.003 | 0.47 | 2 | same |
| dct | 1000000 | fresh | OTFFT-avx2 | nty | 20/20 | 9.14 (1.17) | 8.96 (1.15) | 0.981 | 0.965 - 1.025 | 0.55 | 31 | same |
| dct | 1000000 | resident | OTFFT-avx2 | nty | 20/20 | 8.34 (1.16) | 8.28 (1.16) | 0.993 | 0.972 - 1.021 | 0.53 | 21 | same |
| real | 100000 | fresh | OTFFT-avx2 | nty | 20/20 | 0.26 (1.05) | 0.26 (1.04) | 0.998 | 0.996 - 1.002 | 0.53 | 2 | same |
| real | 100000 | resident | OTFFT-avx2 | nty | 20/20 | 0.25 (1.04) | 0.25 (1.04) | 1.000 | 0.995 - 1.003 | 0.52 | 2 | same |
| real | 1000000 | fresh | OTFFT-avx2 | nty | 20/20 | 6.41 (1.04) | 6.40 (1.05) | 0.999 | 0.992 - 1.011 | 0.51 | 3 | same |
| real | 1000000 | resident | OTFFT-avx2 | nty | 20/20 | 4.97 (1.10) | 5.00 (1.07) | 1.005 | 0.995 - 1.027 | 0.47 | 9 | same |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 100000 | fresh | OTFFT-avx2 | nty | 0.999 | scatter same, contiguous same |
| complex | 100000 | resident | OTFFT-avx2 | nty | 0.999 | scatter same, contiguous same |
| complex | 1000000 | fresh | OTFFT-avx2 | nty | 0.957 | scatter unclear, contiguous same |
| complex | 1000000 | resident | OTFFT-avx2 | nty | 0.908 | scatter faster, contiguous faster |
| dct | 100000 | fresh | OTFFT-avx2 | nty | 1.002 | scatter same, contiguous same |
| dct | 100000 | resident | OTFFT-avx2 | nty | 1.000 | scatter same, contiguous same |
| dct | 1000000 | fresh | OTFFT-avx2 | nty | 0.992 | scatter same, contiguous same |
| dct | 1000000 | resident | OTFFT-avx2 | nty | 0.998 | scatter same, contiguous same |
| real | 100000 | fresh | OTFFT-avx2 | nty | 1.000 | scatter same, contiguous same |
| real | 100000 | resident | OTFFT-avx2 | nty | 1.001 | scatter same, contiguous same |
| real | 1000000 | fresh | OTFFT-avx2 | nty | 1.002 | scatter same, contiguous same |
| real | 1000000 | resident | OTFFT-avx2 | nty | 1.005 | scatter unclear, contiguous same |
