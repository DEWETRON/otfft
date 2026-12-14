Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 16384 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.04 (1.13) | 0.04 (1.17) | 0.996 | 0.980 - 1.017 | 0.49 | 12 | same |
| complex | 16384 | resident | OTFFT-avx2 | d72 | 20/20 | 0.04 (1.15) | 0.04 (1.18) | 0.989 | 0.975 - 1.017 | 0.52 | 15 | same |
| complex | 32768 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.18 (1.08) | 0.09 (1.11) | 0.537 | 0.526 - 0.553 | 1.00 | 21 | faster |
| complex | 32768 | resident | OTFFT-avx2 | d72 | 20/20 | 0.17 (1.09) | 0.09 (1.12) | 0.518 | 0.508 - 0.529 | 1.00 | 13 | faster |
| complex | 65536 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.26 (1.13) | 0.26 (1.18) | 1.000 | 0.981 - 1.007 | 0.54 | 6 | same |
| complex | 65536 | resident | OTFFT-avx2 | d72 | 20/20 | 0.14 (1.11) | 0.14 (1.18) | 0.993 | 0.980 - 1.012 | 0.58 | 9 | same |
| complex | 131072 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.54 (1.17) | 0.54 (1.08) | 1.001 | 0.993 - 1.017 | 0.44 | 5 | same |
| complex | 131072 | resident | OTFFT-avx2 | d72 | 20/20 | 0.36 (1.16) | 0.36 (1.12) | 0.999 | 0.980 - 1.036 | 0.49 | 26 | unclear |
| dct | 16384 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.04 (1.09) | 0.04 (1.08) | 0.996 | 0.980 - 1.018 | 0.54 | 13 | same |
| dct | 16384 | resident | OTFFT-avx2 | d72 | 20/20 | 0.04 (1.10) | 0.04 (1.08) | 0.989 | 0.974 - 1.022 | 0.54 | 20 | same |
| dct | 32768 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.09 (1.07) | 0.09 (1.05) | 1.000 | 0.975 - 1.017 | 0.56 | 15 | same |
| dct | 32768 | resident | OTFFT-avx2 | d72 | 20/20 | 0.09 (1.07) | 0.09 (1.09) | 0.992 | 0.971 - 1.020 | 0.56 | 21 | same |
| dct | 65536 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.19 (1.09) | 0.19 (1.16) | 1.010 | 0.995 - 1.036 | 0.35 | 14 | unclear |
| dct | 65536 | resident | OTFFT-avx2 | d72 | 20/20 | 0.18 (1.10) | 0.19 (1.17) | 1.023 | 0.995 - 1.041 | 0.35 | 18 | unclear |
| dct | 131072 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.36 (1.11) | 0.36 (1.10) | 1.004 | 0.984 - 1.026 | 0.47 | 15 | same |
| dct | 131072 | resident | OTFFT-avx2 | d72 | 20/20 | 0.34 (1.10) | 0.34 (1.13) | 1.005 | 0.987 - 1.037 | 0.44 | 21 | unclear |
| real | 16384 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.03 (1.09) | 0.03 (1.09) | 1.011 | 0.996 - 1.026 | 0.37 | 8 | same |
| real | 16384 | resident | OTFFT-avx2 | d72 | 20/20 | 0.02 (1.11) | 0.02 (1.10) | 1.003 | 0.977 - 1.018 | 0.51 | 14 | same |
| real | 32768 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.06 (1.09) | 0.06 (1.10) | 0.993 | 0.971 - 1.018 | 0.56 | 19 | same |
| real | 32768 | resident | OTFFT-avx2 | d72 | 20/20 | 0.06 (1.09) | 0.06 (1.11) | 0.990 | 0.974 - 1.013 | 0.56 | 13 | same |
| real | 65536 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.21 (1.05) | 0.13 (1.09) | 0.620 | 0.611 - 0.632 | 1.00 | 11 | faster |
| real | 65536 | resident | OTFFT-avx2 | d72 | 20/20 | 0.20 (1.06) | 0.12 (1.09) | 0.605 | 0.593 - 0.622 | 1.00 | 19 | faster |
| real | 131072 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.29 (1.09) | 0.28 (1.06) | 0.988 | 0.976 - 1.011 | 0.56 | 11 | same |
| real | 131072 | resident | OTFFT-avx2 | d72 | 20/20 | 0.26 (1.09) | 0.26 (1.10) | 0.987 | 0.971 - 1.009 | 0.58 | 13 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 16384 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.04 (1.11) | 0.04 (1.06) | 1.003 | 0.976 - 1.015 | 0.55 | 13 | same |
| complex | 16384 | resident | OTFFT-avx2 | d72 | 20/20 | 0.04 (1.16) | 0.04 (1.08) | 1.006 | 0.981 - 1.017 | 0.52 | 11 | same |
| complex | 32768 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.18 (1.08) | 0.10 (1.11) | 0.547 | 0.535 - 0.561 | 1.00 | 19 | faster |
| complex | 32768 | resident | OTFFT-avx2 | d72 | 20/20 | 0.16 (1.09) | 0.09 (1.15) | 0.534 | 0.516 - 0.545 | 1.00 | 25 | faster |
| complex | 65536 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.26 (1.13) | 0.26 (1.17) | 1.001 | 0.994 - 1.007 | 0.43 | 2 | same |
| complex | 65536 | resident | OTFFT-avx2 | d72 | 20/20 | 0.14 (1.25) | 0.14 (1.13) | 0.998 | 0.982 - 1.005 | 0.61 | 5 | same |
| complex | 131072 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.55 (1.04) | 0.54 (1.07) | 0.994 | 0.988 - 1.002 | 0.62 | 2 | same |
| complex | 131072 | resident | OTFFT-avx2 | d72 | 20/20 | 0.37 (1.11) | 0.36 (1.09) | 0.989 | 0.969 - 1.001 | 0.70 | 9 | same |
| dct | 16384 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.04 (1.09) | 0.04 (1.11) | 1.015 | 0.998 - 1.033 | 0.36 | 10 | unclear |
| dct | 16384 | resident | OTFFT-avx2 | d72 | 20/20 | 0.04 (1.10) | 0.04 (1.10) | 1.021 | 0.998 - 1.033 | 0.36 | 10 | unclear |
| dct | 32768 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.09 (1.07) | 0.09 (1.08) | 1.027 | 1.005 - 1.038 | 0.32 | 9 | unclear |
| dct | 32768 | resident | OTFFT-avx2 | d72 | 20/20 | 0.09 (1.11) | 0.09 (1.11) | 1.015 | 0.988 - 1.043 | 0.41 | 25 | unclear |
| dct | 65536 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.19 (1.06) | 0.20 (1.18) | 1.028 | 0.992 - 1.068 | 0.32 | 45 | unclear |
| dct | 65536 | resident | OTFFT-avx2 | d72 | 20/20 | 0.18 (1.06) | 0.19 (1.19) | 1.025 | 0.990 - 1.061 | 0.31 | 40 | unclear |
| dct | 131072 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.36 (1.09) | 0.36 (1.09) | 1.005 | 0.977 - 1.022 | 0.51 | 17 | same |
| dct | 131072 | resident | OTFFT-avx2 | d72 | 20/20 | 0.34 (1.09) | 0.35 (1.10) | 1.003 | 0.970 - 1.033 | 0.55 | 33 | unclear |
| real | 16384 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.03 (1.07) | 0.03 (1.08) | 1.007 | 0.985 - 1.027 | 0.46 | 15 | same |
| real | 16384 | resident | OTFFT-avx2 | d72 | 20/20 | 0.02 (1.09) | 0.02 (1.08) | 1.017 | 0.995 - 1.025 | 0.40 | 7 | same |
| real | 32768 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.06 (1.11) | 0.06 (1.06) | 1.005 | 0.995 - 1.019 | 0.42 | 5 | same |
| real | 32768 | resident | OTFFT-avx2 | d72 | 20/20 | 0.06 (1.10) | 0.06 (1.08) | 1.000 | 0.979 - 1.016 | 0.52 | 12 | same |
| real | 65536 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.21 (1.08) | 0.13 (1.10) | 0.639 | 0.623 - 0.650 | 1.00 | 15 | faster |
| real | 65536 | resident | OTFFT-avx2 | d72 | 20/20 | 0.20 (1.09) | 0.12 (1.12) | 0.628 | 0.617 - 0.641 | 1.00 | 13 | faster |
| real | 131072 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.28 (1.08) | 0.29 (1.10) | 1.016 | 0.987 - 1.037 | 0.43 | 21 | unclear |
| real | 131072 | resident | OTFFT-avx2 | d72 | 20/20 | 0.27 (1.12) | 0.27 (1.10) | 1.024 | 0.985 - 1.048 | 0.40 | 32 | unclear |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 16384 | fresh | OTFFT-avx2 | d72 | 0.999 | scatter same, contiguous same |
| complex | 16384 | resident | OTFFT-avx2 | d72 | 0.997 | scatter same, contiguous same |
| complex | 32768 | fresh | OTFFT-avx2 | d72 | 0.542 | scatter faster, contiguous faster |
| complex | 32768 | resident | OTFFT-avx2 | d72 | 0.526 | scatter faster, contiguous faster |
| complex | 65536 | fresh | OTFFT-avx2 | d72 | 1.000 | scatter same, contiguous same |
| complex | 65536 | resident | OTFFT-avx2 | d72 | 0.996 | scatter same, contiguous same |
| complex | 131072 | fresh | OTFFT-avx2 | d72 | 0.997 | scatter same, contiguous same |
| complex | 131072 | resident | OTFFT-avx2 | d72 | 0.994 | scatter unclear, contiguous same |
| dct | 16384 | fresh | OTFFT-avx2 | d72 | 1.006 | scatter same, contiguous unclear |
| dct | 16384 | resident | OTFFT-avx2 | d72 | 1.005 | scatter same, contiguous unclear |
| dct | 32768 | fresh | OTFFT-avx2 | d72 | 1.013 | scatter same, contiguous unclear |
| dct | 32768 | resident | OTFFT-avx2 | d72 | 1.003 | scatter same, contiguous unclear |
| dct | 65536 | fresh | OTFFT-avx2 | d72 | 1.019 | scatter unclear, contiguous unclear |
| dct | 65536 | resident | OTFFT-avx2 | d72 | 1.024 | scatter unclear, contiguous unclear |
| dct | 131072 | fresh | OTFFT-avx2 | d72 | 1.005 | scatter same, contiguous same |
| dct | 131072 | resident | OTFFT-avx2 | d72 | 1.004 | scatter unclear, contiguous unclear |
| real | 16384 | fresh | OTFFT-avx2 | d72 | 1.009 | scatter same, contiguous same |
| real | 16384 | resident | OTFFT-avx2 | d72 | 1.010 | scatter same, contiguous same |
| real | 32768 | fresh | OTFFT-avx2 | d72 | 0.999 | scatter same, contiguous same |
| real | 32768 | resident | OTFFT-avx2 | d72 | 0.995 | scatter same, contiguous same |
| real | 65536 | fresh | OTFFT-avx2 | d72 | 0.630 | scatter faster, contiguous faster |
| real | 65536 | resident | OTFFT-avx2 | d72 | 0.616 | scatter faster, contiguous faster |
| real | 131072 | fresh | OTFFT-avx2 | d72 | 1.002 | scatter same, contiguous unclear |
| real | 131072 | resident | OTFFT-avx2 | d72 | 1.005 | scatter same, contiguous unclear |

