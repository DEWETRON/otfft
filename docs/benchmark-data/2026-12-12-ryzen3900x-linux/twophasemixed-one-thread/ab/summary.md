Baseline: mixed. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 100000 | fresh | OTFFT-avx2 | tpm | 20/20 | 0.41 (1.04) | 0.41 (1.04) | 1.001 | 0.987 - 1.016 | 0.47 | 8 | same |
| complex | 100000 | resident | OTFFT-avx2 | tpm | 20/20 | 0.39 (1.05) | 0.38 (1.04) | 0.990 | 0.975 - 1.027 | 0.47 | 23 | same |
| complex | 1000000 | fresh | OTFFT-avx2 | tpm | 20/20 | 16.37 (1.04) | 12.98 (1.03) | 0.793 | 0.784 - 0.797 | 1.00 | 3 | faster |
| complex | 1000000 | resident | OTFFT-avx2 | tpm | 20/20 | 15.15 (1.03) | 12.11 (1.03) | 0.799 | 0.795 - 0.802 | 1.00 | 2 | faster |
| dct | 100000 | fresh | OTFFT-avx2 | tpm | 20/20 | 0.32 (1.07) | 0.32 (1.05) | 0.998 | 0.969 - 1.004 | 0.56 | 11 | same |
| dct | 100000 | resident | OTFFT-avx2 | tpm | 20/20 | 0.31 (1.06) | 0.31 (1.05) | 0.978 | 0.968 - 1.019 | 0.61 | 22 | same |
| dct | 1000000 | fresh | OTFFT-avx2 | tpm | 20/20 | 9.19 (1.05) | 9.20 (1.06) | 1.001 | 0.987 - 1.031 | 0.41 | 16 | unclear |
| dct | 1000000 | resident | OTFFT-avx2 | tpm | 20/20 | 8.68 (1.06) | 8.48 (1.06) | 0.977 | 0.968 - 1.014 | 0.53 | 18 | same |
| real | 100000 | fresh | OTFFT-avx2 | tpm | 20/20 | 0.26 (1.05) | 0.26 (1.04) | 0.998 | 0.974 - 1.003 | 0.59 | 7 | same |
| real | 100000 | resident | OTFFT-avx2 | tpm | 20/20 | 0.25 (1.12) | 0.24 (1.05) | 0.989 | 0.973 - 1.011 | 0.55 | 13 | same |
| real | 1000000 | fresh | OTFFT-avx2 | tpm | 20/20 | 6.79 (1.06) | 6.78 (1.08) | 0.999 | 0.971 - 1.006 | 0.54 | 11 | same |
| real | 1000000 | resident | OTFFT-avx2 | tpm | 20/20 | 5.56 (1.09) | 5.47 (1.10) | 0.983 | 0.961 - 1.011 | 0.58 | 22 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 100000 | fresh | OTFFT-avx2 | tpm | 20/20 | 0.41 (1.05) | 0.41 (1.04) | 1.001 | 0.998 - 1.003 | 0.48 | 2 | same |
| complex | 100000 | resident | OTFFT-avx2 | tpm | 20/20 | 0.38 (1.05) | 0.38 (1.04) | 1.002 | 0.988 - 1.028 | 0.47 | 14 | same |
| complex | 1000000 | fresh | OTFFT-avx2 | tpm | 20/20 | 16.31 (1.02) | 12.59 (1.04) | 0.772 | 0.769 - 0.776 | 1.00 | 2 | faster |
| complex | 1000000 | resident | OTFFT-avx2 | tpm | 20/20 | 15.11 (1.01) | 11.53 (1.05) | 0.763 | 0.760 - 0.765 | 1.00 | 2 | faster |
| dct | 100000 | fresh | OTFFT-avx2 | tpm | 20/20 | 0.34 (1.06) | 0.32 (1.05) | 0.934 | 0.914 - 0.964 | 1.00 | 23 | faster |
| dct | 100000 | resident | OTFFT-avx2 | tpm | 20/20 | 0.31 (1.05) | 0.31 (1.04) | 1.020 | 0.974 - 1.030 | 0.47 | 27 | unclear |
| dct | 1000000 | fresh | OTFFT-avx2 | tpm | 20/20 | 8.95 (1.09) | 9.09 (1.17) | 1.016 | 0.994 - 1.044 | 0.31 | 21 | unclear |
| dct | 1000000 | resident | OTFFT-avx2 | tpm | 20/20 | 8.22 (1.08) | 8.32 (1.19) | 1.013 | 0.995 - 1.041 | 0.33 | 17 | unclear |
| real | 100000 | fresh | OTFFT-avx2 | tpm | 20/20 | 0.28 (1.12) | 0.26 (1.05) | 0.923 | 0.917 - 0.935 | 1.00 | 3 | faster |
| real | 100000 | resident | OTFFT-avx2 | tpm | 20/20 | 0.25 (1.12) | 0.24 (1.05) | 0.973 | 0.966 - 0.998 | 0.77 | 9 | same |
| real | 1000000 | fresh | OTFFT-avx2 | tpm | 20/20 | 6.24 (1.07) | 6.44 (1.06) | 1.032 | 1.020 - 1.050 | 0.12 | 8 | slower |
| real | 1000000 | resident | OTFFT-avx2 | tpm | 20/20 | 4.94 (1.08) | 5.01 (1.07) | 1.014 | 1.000 - 1.053 | 0.30 | 23 | unclear |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 100000 | fresh | OTFFT-avx2 | tpm | 1.001 | scatter same, contiguous same |
| complex | 100000 | resident | OTFFT-avx2 | tpm | 0.996 | scatter same, contiguous same |
| complex | 1000000 | fresh | OTFFT-avx2 | tpm | 0.782 | scatter faster, contiguous faster |
| complex | 1000000 | resident | OTFFT-avx2 | tpm | 0.781 | scatter faster, contiguous faster |
| dct | 100000 | fresh | OTFFT-avx2 | tpm | 0.966 | scatter same, contiguous faster |
| dct | 100000 | resident | OTFFT-avx2 | tpm | 0.999 | scatter same, contiguous unclear |
| dct | 1000000 | fresh | OTFFT-avx2 | tpm | 1.008 | scatter unclear, contiguous unclear |
| dct | 1000000 | resident | OTFFT-avx2 | tpm | 0.995 | scatter same, contiguous unclear |
| real | 100000 | fresh | OTFFT-avx2 | tpm | 0.960 | scatter same, contiguous faster |
| real | 100000 | resident | OTFFT-avx2 | tpm | 0.981 | scatter same, contiguous same |
| real | 1000000 | fresh | OTFFT-avx2 | tpm | 1.016 | scatter same, contiguous slower |
| real | 1000000 | resident | OTFFT-avx2 | tpm | 0.998 | scatter same, contiguous unclear |
