Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.05) | 0.00 (1.04) | 0.885 | 0.879 - 0.894 | 1.00 | 3 | faster |
| dct | 2 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.998 | 0.984 - 1.007 | 0.57 | 5 | same |
| dct | 2 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.13) | 0.00 (1.02) | 0.970 | 0.948 - 0.976 | 1.00 | 8 | unclear |
| dct | 2 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.05) | 0.00 (1.04) | 0.991 | 0.982 - 1.007 | 0.59 | 6 | same |
| dct | 4 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.02) | 0.00 (1.40) | 1.040 | 1.030 - 1.044 | 0.00 | 2 | slower |
| dct | 4 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.10) | 0.00 (1.06) | 0.991 | 0.982 - 1.004 | 0.63 | 5 | same |
| dct | 4 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.07) | 0.996 | 0.992 - 1.004 | 0.57 | 2 | same |
| dct | 4 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.11) | 0.00 (1.05) | 0.999 | 0.995 - 1.006 | 0.47 | 2 | same |
| dct | 8 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.06) | 0.00 (1.02) | 0.978 | 0.974 - 0.982 | 0.94 | 2 | same |
| dct | 8 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.997 | 0.993 - 1.000 | 0.67 | 2 | same |
| dct | 8 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.17) | 0.00 (1.02) | 1.219 | 1.209 - 1.226 | 0.00 | 2 | slower |
| dct | 8 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.999 | 0.994 - 1.002 | 0.62 | 2 | same |
| dct | 16 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.02) | 0.00 (1.01) | 0.977 | 0.974 - 0.983 | 1.00 | 2 | same |
| dct | 16 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.02) | 0.00 (1.05) | 0.988 | 0.985 - 0.994 | 0.79 | 2 | same |
| dct | 16 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 1.183 | 1.177 - 1.190 | 0.00 | 2 | slower |
| dct | 16 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.47) | 0.00 (1.03) | 0.995 | 0.989 - 1.000 | 0.73 | 2 | same |
| dct | 32 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.860 | 0.854 - 0.863 | 1.00 | 2 | faster |
| dct | 32 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.001 | 0.997 - 1.003 | 0.49 | 2 | same |
| dct | 32 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.05) | 0.00 (1.02) | 0.947 | 0.943 - 0.951 | 1.00 | 2 | faster |
| dct | 32 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 0.995 | 0.990 - 1.002 | 0.66 | 2 | same |
| dct | 64 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 0.964 | 0.955 - 0.968 | 1.00 | 2 | same |
| dct | 64 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.000 | 0.992 - 1.004 | 0.56 | 2 | same |
| dct | 64 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.004 | 1.001 - 1.009 | 0.27 | 2 | same |
| dct | 64 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.000 | 0.993 - 1.005 | 0.57 | 2 | same |
| real | 2 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.11) | 0.00 (1.17) | 1.407 | 1.382 - 1.413 | 0.00 | 5 | slower |
| real | 2 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.08) | 0.00 (1.06) | 1.008 | 0.985 - 1.015 | 0.49 | 8 | same |
| real | 2 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.13) | 0.00 (1.14) | 1.485 | 1.476 - 1.524 | 0.00 | 9 | slower |
| real | 2 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.08) | 0.00 (1.05) | 0.998 | 0.989 - 1.010 | 0.49 | 4 | same |
| real | 4 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.26) | 0.00 (1.08) | 1.357 | 1.351 - 1.366 | 0.00 | 2 | slower |
| real | 4 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.11) | 0.00 (1.10) | 0.970 | 0.955 - 1.001 | 0.71 | 18 | same |
| real | 4 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.30) | 0.00 (1.08) | 1.415 | 1.407 - 1.429 | 0.00 | 2 | slower |
| real | 4 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.16) | 0.00 (1.10) | 0.983 | 0.951 - 1.043 | 0.57 | 69 | unclear |
| real | 8 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.05) | 0.00 (1.08) | 1.398 | 1.385 - 1.410 | 0.00 | 3 | slower |
| real | 8 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.06) | 0.00 (1.02) | 0.993 | 0.984 - 0.999 | 0.75 | 2 | same |
| real | 8 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.21) | 0.00 (1.09) | 1.400 | 1.388 - 1.409 | 0.00 | 2 | slower |
| real | 8 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.06) | 0.00 (1.02) | 0.996 | 0.990 - 1.007 | 0.55 | 3 | same |
| real | 16 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.07) | 0.00 (1.04) | 1.325 | 1.317 - 1.333 | 0.00 | 2 | slower |
| real | 16 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.07) | 0.00 (1.04) | 0.995 | 0.981 - 1.002 | 0.68 | 4 | same |
| real | 16 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.12) | 0.00 (1.07) | 1.330 | 1.324 - 1.341 | 0.00 | 2 | slower |
| real | 16 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.06) | 0.00 (1.03) | 0.992 | 0.985 - 1.002 | 0.66 | 3 | same |
| real | 32 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.13) | 0.00 (1.10) | 0.923 | 0.917 - 0.926 | 0.96 | 2 | faster |
| real | 32 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.05) | 0.00 (1.02) | 1.002 | 0.994 - 1.005 | 0.47 | 2 | same |
| real | 32 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.16) | 0.00 (1.02) | 0.916 | 0.913 - 0.919 | 1.00 | 2 | faster |
| real | 32 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 0.998 | 0.995 - 1.003 | 0.56 | 2 | same |
| real | 64 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.02) | 0.00 (1.04) | 1.006 | 0.999 - 1.011 | 0.24 | 2 | same |
| real | 64 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 0.999 | 0.993 - 1.005 | 0.54 | 2 | same |
| real | 64 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 1.007 | 1.001 - 1.019 | 0.26 | 3 | same |
| real | 64 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.996 | 0.991 - 1.004 | 0.60 | 2 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.887 | 0.878 - 0.892 | 1.00 | 3 | faster |
| dct | 2 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.07) | 0.00 (1.05) | 0.999 | 0.980 - 1.007 | 0.57 | 7 | same |
| dct | 2 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.11) | 0.00 (1.01) | 0.959 | 0.932 - 0.970 | 1.00 | 14 | unclear |
| dct | 2 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.998 | 0.984 - 1.011 | 0.53 | 7 | same |
| dct | 4 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 1.036 | 1.032 - 1.043 | 0.00 | 2 | slower |
| dct | 4 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.999 | 0.990 - 1.010 | 0.50 | 4 | same |
| dct | 4 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 0.996 | 0.992 - 1.002 | 0.60 | 2 | same |
| dct | 4 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.994 | 0.989 - 1.001 | 0.65 | 2 | same |
| dct | 8 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 0.983 | 0.975 - 1.000 | 0.68 | 6 | same |
| dct | 8 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 0.999 | 0.996 - 1.005 | 0.52 | 2 | same |
| dct | 8 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.09) | 0.00 (1.02) | 1.217 | 1.215 - 1.225 | 0.00 | 2 | slower |
| dct | 8 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.999 | 0.995 - 1.002 | 0.55 | 2 | same |
| dct | 16 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.02) | 0.00 (1.06) | 0.977 | 0.972 - 0.979 | 0.95 | 2 | same |
| dct | 16 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.995 | 0.990 - 1.001 | 0.66 | 2 | same |
| dct | 16 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.09) | 0.00 (1.02) | 1.178 | 1.171 - 1.185 | 0.00 | 2 | slower |
| dct | 16 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.997 | 0.993 - 1.002 | 0.61 | 2 | same |
| dct | 32 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.858 | 0.855 - 0.862 | 1.00 | 2 | faster |
| dct | 32 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.000 | 0.995 - 1.003 | 0.56 | 2 | same |
| dct | 32 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.948 | 0.943 - 0.953 | 1.00 | 2 | faster |
| dct | 32 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.02) | 0.00 (1.01) | 0.999 | 0.997 - 1.005 | 0.47 | 2 | same |
| dct | 64 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 0.960 | 0.954 - 0.966 | 0.99 | 2 | same |
| dct | 64 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.001 | 0.996 - 1.004 | 0.49 | 2 | same |
| dct | 64 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.02) | 0.00 (1.04) | 1.003 | 0.997 - 1.009 | 0.43 | 2 | same |
| dct | 64 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.001 | 0.997 - 1.005 | 0.41 | 2 | same |
| real | 2 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.12) | 0.00 (1.06) | 1.377 | 1.368 - 1.397 | 0.00 | 4 | slower |
| real | 2 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 1.007 | 0.989 - 1.019 | 0.51 | 8 | same |
| real | 2 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.04) | 0.00 (1.13) | 1.494 | 1.476 - 1.512 | 0.00 | 5 | slower |
| real | 2 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 1.002 | 0.995 - 1.016 | 0.41 | 4 | same |
| real | 4 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.08) | 0.00 (1.04) | 1.369 | 1.360 - 1.375 | 0.00 | 2 | slower |
| real | 4 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.07) | 0.00 (1.07) | 1.019 | 0.981 - 1.036 | 0.48 | 25 | unclear |
| real | 4 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.425 | 1.415 - 1.433 | 0.00 | 2 | slower |
| real | 4 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.09) | 0.00 (1.08) | 1.004 | 0.983 - 1.030 | 0.48 | 19 | unclear |
| real | 8 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.08) | 0.00 (1.04) | 1.399 | 1.383 - 1.404 | 0.00 | 2 | slower |
| real | 8 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 0.999 | 0.993 - 1.005 | 0.57 | 2 | same |
| real | 8 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.20) | 0.00 (1.06) | 1.416 | 1.405 - 1.428 | 0.00 | 3 | slower |
| real | 8 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.001 | 0.993 - 1.006 | 0.48 | 2 | same |
| real | 16 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.09) | 0.00 (1.03) | 1.327 | 1.319 - 1.335 | 0.00 | 2 | slower |
| real | 16 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 1.001 | 0.988 - 1.012 | 0.51 | 5 | same |
| real | 16 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.13) | 0.00 (1.02) | 1.343 | 1.333 - 1.348 | 0.00 | 2 | slower |
| real | 16 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 1.004 | 0.989 - 1.015 | 0.48 | 6 | same |
| real | 32 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.15) | 0.00 (1.09) | 0.922 | 0.914 - 0.929 | 0.99 | 2 | faster |
| real | 32 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.002 | 0.997 - 1.009 | 0.39 | 2 | same |
| real | 32 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.16) | 0.00 (1.03) | 0.922 | 0.915 - 0.924 | 1.00 | 2 | faster |
| real | 32 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.000 | 0.994 - 1.004 | 0.55 | 2 | same |
| real | 64 | fresh | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 1.001 | 0.997 - 1.009 | 0.40 | 2 | same |
| real | 64 | fresh | PocketFFT | nocopy2 | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.001 | 0.993 - 1.006 | 0.48 | 2 | same |
| real | 64 | resident | OTFFT-avx2 | nocopy2 | 20/20 | 0.00 (1.06) | 0.00 (1.04) | 1.015 | 1.007 - 1.020 | 0.14 | 2 | same |
| real | 64 | resident | PocketFFT | nocopy2 | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 0.998 | 0.993 - 1.005 | 0.55 | 2 | same |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | nocopy2 | 0.886 | scatter faster, contiguous faster |
| dct | 2 | fresh | PocketFFT | nocopy2 | 0.998 | scatter same, contiguous same |
| dct | 2 | resident | OTFFT-avx2 | nocopy2 | 0.965 | scatter unclear, contiguous unclear |
| dct | 2 | resident | PocketFFT | nocopy2 | 0.995 | scatter same, contiguous same |
| dct | 4 | fresh | OTFFT-avx2 | nocopy2 | 1.038 | scatter slower, contiguous slower |
| dct | 4 | fresh | PocketFFT | nocopy2 | 0.995 | scatter same, contiguous same |
| dct | 4 | resident | OTFFT-avx2 | nocopy2 | 0.996 | scatter same, contiguous same |
| dct | 4 | resident | PocketFFT | nocopy2 | 0.997 | scatter same, contiguous same |
| dct | 8 | fresh | OTFFT-avx2 | nocopy2 | 0.981 | scatter same, contiguous same |
| dct | 8 | fresh | PocketFFT | nocopy2 | 0.998 | scatter same, contiguous same |
| dct | 8 | resident | OTFFT-avx2 | nocopy2 | 1.218 | scatter slower, contiguous slower |
| dct | 8 | resident | PocketFFT | nocopy2 | 0.999 | scatter same, contiguous same |
| dct | 16 | fresh | OTFFT-avx2 | nocopy2 | 0.977 | scatter same, contiguous same |
| dct | 16 | fresh | PocketFFT | nocopy2 | 0.991 | scatter same, contiguous same |
| dct | 16 | resident | OTFFT-avx2 | nocopy2 | 1.181 | scatter slower, contiguous slower |
| dct | 16 | resident | PocketFFT | nocopy2 | 0.996 | scatter same, contiguous same |
| dct | 32 | fresh | OTFFT-avx2 | nocopy2 | 0.859 | scatter faster, contiguous faster |
| dct | 32 | fresh | PocketFFT | nocopy2 | 1.001 | scatter same, contiguous same |
| dct | 32 | resident | OTFFT-avx2 | nocopy2 | 0.947 | scatter faster, contiguous faster |
| dct | 32 | resident | PocketFFT | nocopy2 | 0.997 | scatter same, contiguous same |
| dct | 64 | fresh | OTFFT-avx2 | nocopy2 | 0.962 | scatter same, contiguous same |
| dct | 64 | fresh | PocketFFT | nocopy2 | 1.001 | scatter same, contiguous same |
| dct | 64 | resident | OTFFT-avx2 | nocopy2 | 1.003 | scatter same, contiguous same |
| dct | 64 | resident | PocketFFT | nocopy2 | 1.001 | scatter same, contiguous same |
| real | 2 | fresh | OTFFT-avx2 | nocopy2 | 1.392 | scatter slower, contiguous slower |
| real | 2 | fresh | PocketFFT | nocopy2 | 1.007 | scatter same, contiguous same |
| real | 2 | resident | OTFFT-avx2 | nocopy2 | 1.489 | scatter slower, contiguous slower |
| real | 2 | resident | PocketFFT | nocopy2 | 1.000 | scatter same, contiguous same |
| real | 4 | fresh | OTFFT-avx2 | nocopy2 | 1.363 | scatter slower, contiguous slower |
| real | 4 | fresh | PocketFFT | nocopy2 | 0.994 | scatter same, contiguous unclear |
| real | 4 | resident | OTFFT-avx2 | nocopy2 | 1.420 | scatter slower, contiguous slower |
| real | 4 | resident | PocketFFT | nocopy2 | 0.994 | scatter unclear, contiguous unclear |
| real | 8 | fresh | OTFFT-avx2 | nocopy2 | 1.398 | scatter slower, contiguous slower |
| real | 8 | fresh | PocketFFT | nocopy2 | 0.996 | scatter same, contiguous same |
| real | 8 | resident | OTFFT-avx2 | nocopy2 | 1.408 | scatter slower, contiguous slower |
| real | 8 | resident | PocketFFT | nocopy2 | 0.999 | scatter same, contiguous same |
| real | 16 | fresh | OTFFT-avx2 | nocopy2 | 1.326 | scatter slower, contiguous slower |
| real | 16 | fresh | PocketFFT | nocopy2 | 0.998 | scatter same, contiguous same |
| real | 16 | resident | OTFFT-avx2 | nocopy2 | 1.337 | scatter slower, contiguous slower |
| real | 16 | resident | PocketFFT | nocopy2 | 0.998 | scatter same, contiguous same |
| real | 32 | fresh | OTFFT-avx2 | nocopy2 | 0.922 | scatter faster, contiguous faster |
| real | 32 | fresh | PocketFFT | nocopy2 | 1.002 | scatter same, contiguous same |
| real | 32 | resident | OTFFT-avx2 | nocopy2 | 0.919 | scatter faster, contiguous faster |
| real | 32 | resident | PocketFFT | nocopy2 | 0.999 | scatter same, contiguous same |
| real | 64 | fresh | OTFFT-avx2 | nocopy2 | 1.004 | scatter same, contiguous same |
| real | 64 | fresh | PocketFFT | nocopy2 | 1.000 | scatter same, contiguous same |
| real | 64 | resident | OTFFT-avx2 | nocopy2 | 1.011 | scatter same, contiguous same |
| real | 64 | resident | PocketFFT | nocopy2 | 0.997 | scatter same, contiguous same |

