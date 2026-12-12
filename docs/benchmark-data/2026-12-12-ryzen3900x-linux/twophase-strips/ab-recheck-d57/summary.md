Baseline: strips4. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 2097152 | resident | OTFFT-avx2 | strips16 | 16/16 | 22.92 (1.02) | 20.30 (1.08) | 0.886 | 0.881 - 0.890 | 1.00 | 2 | faster |
| complex | 4194304 | resident | OTFFT-avx2 | strips16 | 16/16 | 47.57 (1.03) | 40.86 (1.06) | 0.859 | 0.851 - 0.862 | 1.00 | 2 | faster |
| complex | 8388608 | resident | OTFFT-avx2 | strips16 | 16/16 | 154.35 (1.01) | 154.32 (1.02) | 1.000 | 0.995 - 1.002 | 0.61 | 2 | same |
| complex | 16777216 | resident | OTFFT-avx2 | strips16 | 16/16 | 318.25 (1.01) | 319.81 (1.05) | 1.005 | 1.003 - 1.007 | 0.12 | 2 | same |
| dct | 2097152 | resident | OTFFT-avx2 | strips16 | 16/16 | 18.65 (1.03) | 18.56 (1.02) | 0.995 | 0.986 - 0.999 | 0.75 | 2 | same |
| dct | 4194304 | resident | OTFFT-avx2 | strips16 | 16/16 | 40.85 (1.02) | 40.77 (1.02) | 0.998 | 0.992 - 1.002 | 0.63 | 2 | same |
| dct | 8388608 | resident | OTFFT-avx2 | strips16 | 16/16 | 91.10 (1.02) | 85.34 (1.05) | 0.937 | 0.928 - 0.941 | 1.00 | 2 | faster |
| dct | 16777216 | resident | OTFFT-avx2 | strips16 | 16/16 | 235.42 (1.00) | 235.09 (1.02) | 0.999 | 0.997 - 1.001 | 0.65 | 2 | same |
| real | 2097152 | resident | OTFFT-avx2 | strips16 | 16/16 | 12.62 (1.04) | 12.52 (1.04) | 0.992 | 0.984 - 1.009 | 0.57 | 4 | same |
| real | 4194304 | resident | OTFFT-avx2 | strips16 | 16/16 | 29.17 (1.03) | 29.12 (1.04) | 0.999 | 0.987 - 1.010 | 0.54 | 4 | same |
| real | 8388608 | resident | OTFFT-avx2 | strips16 | 16/16 | 59.46 (1.01) | 52.73 (1.01) | 0.887 | 0.884 - 0.889 | 1.00 | 2 | faster |
| real | 16777216 | resident | OTFFT-avx2 | strips16 | 16/16 | 189.26 (1.02) | 188.37 (1.05) | 0.995 | 0.992 - 0.999 | 0.79 | 2 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 2097152 | resident | OTFFT-avx2 | strips16 | 16/16 | 38.80 (2.78) | 41.84 (2.80) | 1.078 | 0.440 - 1.312 | 0.63 | 7848 | unclear |
| complex | 4194304 | resident | OTFFT-avx2 | strips16 | 16/16 | 75.69 (1.25) | 64.11 (1.57) | 0.847 | 0.654 - 0.893 | 0.91 | 634 | faster |
| complex | 8388608 | resident | OTFFT-avx2 | strips16 | 16/16 | 169.74 (1.28) | 166.56 (1.23) | 0.981 | 0.937 - 1.033 | 0.54 | 64 | unclear |
| complex | 16777216 | resident | OTFFT-avx2 | strips16 | 16/16 | 438.00 (1.66) | 434.79 (1.59) | 0.993 | 0.845 - 1.276 | 0.47 | 1114 | unclear |
| dct | 2097152 | resident | OTFFT-avx2 | strips16 | 16/16 | 19.05 (1.15) | 19.48 (1.15) | 1.023 | 0.964 - 1.090 | 0.46 | 100 | unclear |
| dct | 4194304 | resident | OTFFT-avx2 | strips16 | 16/16 | 50.42 (1.24) | 50.35 (1.25) | 0.999 | 0.951 - 1.059 | 0.49 | 76 | unclear |
| dct | 8388608 | resident | OTFFT-avx2 | strips16 | 16/16 | 194.80 (1.36) | 106.06 (1.22) | 0.544 | 0.541 - 0.546 | 1.00 | 2 | faster |
| dct | 16777216 | resident | OTFFT-avx2 | strips16 | 16/16 | 394.56 (1.59) | 381.96 (1.67) | 0.968 | 0.831 - 1.019 | 0.63 | 271 | unclear |
| real | 2097152 | resident | OTFFT-avx2 | strips16 | 16/16 | 13.54 (1.24) | 13.62 (1.20) | 1.006 | 0.970 - 1.094 | 0.42 | 96 | unclear |
| real | 4194304 | resident | OTFFT-avx2 | strips16 | 16/16 | 37.75 (1.33) | 37.95 (1.30) | 1.005 | 0.992 - 1.061 | 0.41 | 30 | unclear |
| real | 8388608 | resident | OTFFT-avx2 | strips16 | 16/16 | 81.15 (1.43) | 75.11 (1.43) | 0.926 | 0.715 - 0.940 | 0.87 | 489 | faster |
| real | 16777216 | resident | OTFFT-avx2 | strips16 | 16/16 | 236.07 (1.20) | 234.77 (1.31) | 0.994 | 0.943 - 1.028 | 0.64 | 50 | unclear |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 2097152 | resident | OTFFT-avx2 | strips16 | 0.977 | scatter faster, contiguous unclear |
| complex | 4194304 | resident | OTFFT-avx2 | strips16 | 0.853 | scatter faster, contiguous faster |
| complex | 8388608 | resident | OTFFT-avx2 | strips16 | 0.990 | scatter same, contiguous unclear |
| complex | 16777216 | resident | OTFFT-avx2 | strips16 | 0.999 | scatter same, contiguous unclear |
| dct | 2097152 | resident | OTFFT-avx2 | strips16 | 1.009 | scatter same, contiguous unclear |
| dct | 4194304 | resident | OTFFT-avx2 | strips16 | 0.998 | scatter same, contiguous unclear |
| dct | 8388608 | resident | OTFFT-avx2 | strips16 | 0.714 | scatter faster, contiguous faster |
| dct | 16777216 | resident | OTFFT-avx2 | strips16 | 0.983 | scatter same, contiguous unclear |
| real | 2097152 | resident | OTFFT-avx2 | strips16 | 0.999 | scatter same, contiguous unclear |
| real | 4194304 | resident | OTFFT-avx2 | strips16 | 1.002 | scatter same, contiguous unclear |
| real | 8388608 | resident | OTFFT-avx2 | strips16 | 0.906 | scatter faster, contiguous faster |
| real | 16777216 | resident | OTFFT-avx2 | strips16 | 0.995 | scatter same, contiguous unclear |
