Baseline: realdit. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dct | 1048576 | fresh | OTFFT-avx2 | inner | 20/20 | 9.21 (1.03) | 10.16 (1.05) | 1.103 | 1.095 - 1.117 | 0.00 | 4 | slower |
| dct | 1048576 | resident | OTFFT-avx2 | inner | 20/20 | 8.38 (1.04) | 9.38 (1.05) | 1.119 | 1.108 - 1.132 | 0.00 | 4 | slower |
| dct | 2097152 | fresh | OTFFT-avx2 | inner | 20/20 | 19.84 (1.03) | 20.72 (1.03) | 1.045 | 1.040 - 1.049 | 0.00 | 2 | slower |
| dct | 2097152 | resident | OTFFT-avx2 | inner | 20/20 | 18.60 (1.04) | 19.45 (1.04) | 1.046 | 1.041 - 1.053 | 0.00 | 2 | slower |
| dct | 4194304 | fresh | OTFFT-avx2 | inner | 20/20 | 43.28 (1.03) | 42.94 (1.04) | 0.992 | 0.986 - 0.995 | 0.89 | 2 | same |
| dct | 4194304 | resident | OTFFT-avx2 | inner | 20/20 | 40.88 (1.03) | 40.45 (1.04) | 0.989 | 0.982 - 0.995 | 0.82 | 2 | same |
| dct | 8388608 | fresh | OTFFT-avx2 | inner | 20/20 | 89.75 (1.04) | 90.65 (1.03) | 1.010 | 0.997 - 1.017 | 0.27 | 4 | same |
| dct | 8388608 | resident | OTFFT-avx2 | inner | 20/20 | 84.60 (1.04) | 85.52 (1.05) | 1.011 | 1.001 - 1.016 | 0.23 | 2 | same |
| dct | 16777216 | fresh | OTFFT-avx2 | inner | 20/20 | 246.14 (1.03) | 246.34 (1.01) | 1.001 | 0.998 - 1.004 | 0.42 | 2 | same |
| dct | 16777216 | resident | OTFFT-avx2 | inner | 20/20 | 235.68 (1.01) | 236.06 (1.01) | 1.002 | 1.000 - 1.003 | 0.30 | 2 | same |
| real | 1048576 | fresh | OTFFT-avx2 | inner | 20/20 | 6.44 (1.03) | 7.43 (1.06) | 1.153 | 1.141 - 1.161 | 0.00 | 3 | slower |
| real | 1048576 | resident | OTFFT-avx2 | inner | 20/20 | 5.19 (1.05) | 6.08 (1.06) | 1.172 | 1.161 - 1.182 | 0.00 | 3 | slower |
| real | 2097152 | fresh | OTFFT-avx2 | inner | 20/20 | 13.90 (1.04) | 14.10 (1.02) | 1.015 | 1.009 - 1.020 | 0.11 | 2 | same |
| real | 2097152 | resident | OTFFT-avx2 | inner | 20/20 | 12.60 (1.03) | 12.54 (1.02) | 0.995 | 0.990 - 1.002 | 0.61 | 2 | same |
| real | 4194304 | fresh | OTFFT-avx2 | inner | 20/20 | 31.88 (1.03) | 28.73 (1.05) | 0.901 | 0.896 - 0.908 | 1.00 | 2 | faster |
| real | 4194304 | resident | OTFFT-avx2 | inner | 20/20 | 29.36 (1.03) | 25.95 (1.06) | 0.884 | 0.880 - 0.893 | 1.00 | 2 | faster |
| real | 8388608 | fresh | OTFFT-avx2 | inner | 20/20 | 57.67 (1.05) | 57.75 (1.04) | 1.001 | 0.997 - 1.008 | 0.39 | 2 | same |
| real | 8388608 | resident | OTFFT-avx2 | inner | 20/20 | 52.35 (1.04) | 52.42 (1.05) | 1.001 | 0.997 - 1.007 | 0.36 | 2 | same |
| real | 16777216 | fresh | OTFFT-avx2 | inner | 20/20 | 199.36 (1.01) | 199.36 (1.01) | 1.000 | 0.998 - 1.002 | 0.52 | 2 | same |
| real | 16777216 | resident | OTFFT-avx2 | inner | 20/20 | 189.25 (1.01) | 189.19 (1.01) | 1.000 | 0.998 - 1.001 | 0.57 | 2 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dct | 1048576 | fresh | OTFFT-avx2 | inner | 20/20 | 9.38 (1.05) | 10.06 (1.16) | 1.072 | 1.063 - 1.085 | 0.03 | 4 | slower |
| dct | 1048576 | resident | OTFFT-avx2 | inner | 20/20 | 8.53 (1.05) | 9.27 (1.17) | 1.087 | 1.077 - 1.107 | 0.01 | 7 | slower |
| dct | 2097152 | fresh | OTFFT-avx2 | inner | 20/20 | 20.05 (1.15) | 20.92 (1.30) | 1.044 | 0.934 - 1.068 | 0.43 | 149 | unclear |
| dct | 2097152 | resident | OTFFT-avx2 | inner | 20/20 | 18.85 (1.16) | 19.71 (1.32) | 1.046 | 0.929 - 1.073 | 0.43 | 172 | unclear |
| dct | 4194304 | fresh | OTFFT-avx2 | inner | 20/20 | 50.91 (1.19) | 43.70 (1.05) | 0.858 | 0.821 - 0.869 | 1.00 | 27 | faster |
| dct | 4194304 | resident | OTFFT-avx2 | inner | 20/20 | 48.42 (1.18) | 41.16 (1.05) | 0.850 | 0.816 - 0.861 | 1.00 | 24 | faster |
| dct | 8388608 | fresh | OTFFT-avx2 | inner | 20/20 | 110.10 (1.19) | 111.56 (1.20) | 1.013 | 1.010 - 1.016 | 0.10 | 2 | same |
| dct | 8388608 | resident | OTFFT-avx2 | inner | 20/20 | 105.18 (1.20) | 106.34 (1.20) | 1.011 | 1.008 - 1.015 | 0.14 | 2 | same |
| dct | 16777216 | fresh | OTFFT-avx2 | inner | 20/20 | 390.01 (1.69) | 404.50 (1.72) | 1.037 | 0.834 - 1.387 | 0.46 | 2123 | unclear |
| dct | 16777216 | resident | OTFFT-avx2 | inner | 20/20 | 379.44 (1.71) | 394.25 (1.75) | 1.039 | 0.832 - 1.397 | 0.42 | 2202 | unclear |
| real | 1048576 | fresh | OTFFT-avx2 | inner | 20/20 | 6.54 (1.05) | 8.95 (1.17) | 1.369 | 1.353 - 1.378 | 0.00 | 3 | slower |
| real | 1048576 | resident | OTFFT-avx2 | inner | 20/20 | 5.20 (1.05) | 7.68 (1.24) | 1.477 | 1.462 - 1.496 | 0.00 | 5 | slower |
| real | 2097152 | fresh | OTFFT-avx2 | inner | 20/20 | 15.65 (1.17) | 13.93 (1.04) | 0.890 | 0.854 - 0.926 | 1.00 | 54 | faster |
| real | 2097152 | resident | OTFFT-avx2 | inner | 20/20 | 14.40 (1.20) | 12.37 (1.02) | 0.859 | 0.822 - 0.902 | 1.00 | 72 | faster |
| real | 4194304 | fresh | OTFFT-avx2 | inner | 20/20 | 39.87 (1.16) | 28.97 (1.06) | 0.727 | 0.700 - 0.739 | 1.00 | 24 | faster |
| real | 4194304 | resident | OTFFT-avx2 | inner | 20/20 | 37.46 (1.17) | 26.24 (1.07) | 0.700 | 0.675 - 0.715 | 1.00 | 27 | faster |
| real | 8388608 | fresh | OTFFT-avx2 | inner | 20/20 | 80.76 (1.37) | 80.46 (1.02) | 0.996 | 0.993 - 1.000 | 0.63 | 2 | same |
| real | 8388608 | resident | OTFFT-avx2 | inner | 20/20 | 75.48 (1.38) | 75.34 (1.03) | 0.998 | 0.994 - 1.004 | 0.53 | 2 | same |
| real | 16777216 | fresh | OTFFT-avx2 | inner | 20/20 | 247.04 (1.66) | 246.55 (1.58) | 0.998 | 0.902 - 1.066 | 0.56 | 230 | unclear |
| real | 16777216 | resident | OTFFT-avx2 | inner | 20/20 | 237.29 (1.69) | 237.50 (1.61) | 1.001 | 0.893 - 1.064 | 0.57 | 252 | unclear |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| dct | 1048576 | fresh | OTFFT-avx2 | inner | 1.087 | scatter slower, contiguous slower |
| dct | 1048576 | resident | OTFFT-avx2 | inner | 1.103 | scatter slower, contiguous slower |
| dct | 2097152 | fresh | OTFFT-avx2 | inner | 1.044 | scatter slower, contiguous unclear |
| dct | 2097152 | resident | OTFFT-avx2 | inner | 1.046 | scatter slower, contiguous unclear |
| dct | 4194304 | fresh | OTFFT-avx2 | inner | 0.923 | scatter same, contiguous faster |
| dct | 4194304 | resident | OTFFT-avx2 | inner | 0.917 | scatter same, contiguous faster |
| dct | 8388608 | fresh | OTFFT-avx2 | inner | 1.012 | scatter same, contiguous same |
| dct | 8388608 | resident | OTFFT-avx2 | inner | 1.011 | scatter same, contiguous same |
| dct | 16777216 | fresh | OTFFT-avx2 | inner | 1.019 | scatter same, contiguous unclear |
| dct | 16777216 | resident | OTFFT-avx2 | inner | 1.020 | scatter same, contiguous unclear |
| real | 1048576 | fresh | OTFFT-avx2 | inner | 1.256 | scatter slower, contiguous slower |
| real | 1048576 | resident | OTFFT-avx2 | inner | 1.315 | scatter slower, contiguous slower |
| real | 2097152 | fresh | OTFFT-avx2 | inner | 0.950 | scatter same, contiguous faster |
| real | 2097152 | resident | OTFFT-avx2 | inner | 0.925 | scatter same, contiguous faster |
| real | 4194304 | fresh | OTFFT-avx2 | inner | 0.809 | scatter faster, contiguous faster |
| real | 4194304 | resident | OTFFT-avx2 | inner | 0.787 | scatter faster, contiguous faster |
| real | 8388608 | fresh | OTFFT-avx2 | inner | 0.999 | scatter same, contiguous same |
| real | 8388608 | resident | OTFFT-avx2 | inner | 1.000 | scatter same, contiguous same |
| real | 16777216 | fresh | OTFFT-avx2 | inner | 0.999 | scatter same, contiguous unclear |
| real | 16777216 | resident | OTFFT-avx2 | inner | 1.000 | scatter same, contiguous unclear |
