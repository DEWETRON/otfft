Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 16384 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.04 (1.07) | 0.04 (1.09) | 0.999 | 0.986 - 1.015 | 0.47 | 7 | same |
| complex | 16384 | resident | OTFFT-avx2 | d72 | 20/20 | 0.04 (1.08) | 0.04 (1.08) | 0.995 | 0.977 - 1.015 | 0.53 | 12 | same |
| complex | 32768 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.18 (1.08) | 0.10 (1.11) | 0.546 | 0.529 - 0.566 | 1.00 | 38 | faster |
| complex | 32768 | resident | OTFFT-avx2 | d72 | 20/20 | 0.17 (1.08) | 0.09 (1.14) | 0.532 | 0.508 - 0.550 | 1.00 | 52 | faster |
| complex | 65536 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.21 (1.05) | 0.21 (1.10) | 1.001 | 0.990 - 1.020 | 0.47 | 8 | same |
| complex | 65536 | resident | OTFFT-avx2 | d72 | 20/20 | 0.19 (1.06) | 0.19 (1.10) | 0.996 | 0.978 - 1.025 | 0.52 | 19 | same |
| complex | 131072 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.45 (1.09) | 0.46 (1.07) | 1.014 | 1.000 - 1.029 | 0.34 | 7 | same |
| complex | 131072 | resident | OTFFT-avx2 | d72 | 20/20 | 0.41 (1.07) | 0.41 (1.06) | 1.008 | 0.989 - 1.020 | 0.40 | 8 | same |
| dct | 16384 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.04 (1.08) | 0.04 (1.06) | 1.013 | 0.985 - 1.030 | 0.45 | 17 | same |
| dct | 16384 | resident | OTFFT-avx2 | d72 | 20/20 | 0.04 (1.07) | 0.04 (1.06) | 1.013 | 0.993 - 1.024 | 0.41 | 9 | same |
| dct | 32768 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.09 (1.07) | 0.09 (1.06) | 1.005 | 0.997 - 1.015 | 0.39 | 3 | same |
| dct | 32768 | resident | OTFFT-avx2 | d72 | 20/20 | 0.09 (1.07) | 0.09 (1.10) | 1.003 | 1.000 - 1.016 | 0.32 | 3 | same |
| dct | 65536 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.19 (1.07) | 0.19 (1.26) | 1.017 | 1.003 - 1.038 | 0.26 | 10 | unclear |
| dct | 65536 | resident | OTFFT-avx2 | d72 | 20/20 | 0.18 (1.08) | 0.18 (1.25) | 1.007 | 0.993 - 1.027 | 0.39 | 10 | same |
| dct | 131072 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.36 (1.12) | 0.36 (1.08) | 0.996 | 0.985 - 1.018 | 0.49 | 9 | same |
| dct | 131072 | resident | OTFFT-avx2 | d72 | 20/20 | 0.34 (1.08) | 0.34 (1.08) | 1.010 | 0.992 - 1.022 | 0.39 | 8 | same |
| real | 16384 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.03 (1.10) | 0.03 (1.05) | 1.005 | 0.989 - 1.022 | 0.43 | 9 | same |
| real | 16384 | resident | OTFFT-avx2 | d72 | 20/20 | 0.02 (1.17) | 0.02 (1.08) | 1.007 | 0.993 - 1.025 | 0.38 | 8 | same |
| real | 32768 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.06 (1.08) | 0.06 (1.08) | 1.014 | 0.993 - 1.028 | 0.42 | 10 | same |
| real | 32768 | resident | OTFFT-avx2 | d72 | 20/20 | 0.06 (1.09) | 0.06 (1.11) | 1.010 | 0.987 - 1.029 | 0.43 | 14 | same |
| real | 65536 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.21 (1.07) | 0.13 (1.09) | 0.636 | 0.627 - 0.641 | 1.00 | 5 | faster |
| real | 65536 | resident | OTFFT-avx2 | d72 | 20/20 | 0.20 (1.09) | 0.12 (1.10) | 0.620 | 0.609 - 0.631 | 1.00 | 11 | faster |
| real | 131072 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.28 (1.10) | 0.28 (1.08) | 1.009 | 0.999 - 1.021 | 0.34 | 4 | same |
| real | 131072 | resident | OTFFT-avx2 | d72 | 20/20 | 0.26 (1.11) | 0.26 (1.09) | 1.012 | 1.002 - 1.024 | 0.33 | 5 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 16384 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.05 (1.08) | 0.05 (1.05) | 1.009 | 0.991 - 1.022 | 0.45 | 8 | same |
| complex | 16384 | resident | OTFFT-avx2 | d72 | 20/20 | 0.04 (1.08) | 0.04 (1.06) | 1.011 | 0.989 - 1.022 | 0.43 | 9 | same |
| complex | 32768 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.18 (1.09) | 0.10 (1.14) | 0.538 | 0.524 - 0.555 | 1.00 | 27 | faster |
| complex | 32768 | resident | OTFFT-avx2 | d72 | 20/20 | 0.17 (1.10) | 0.09 (1.16) | 0.525 | 0.507 - 0.537 | 1.00 | 26 | faster |
| complex | 65536 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.21 (1.09) | 0.21 (1.08) | 1.011 | 1.000 - 1.028 | 0.34 | 7 | same |
| complex | 65536 | resident | OTFFT-avx2 | d72 | 20/20 | 0.19 (1.11) | 0.19 (1.08) | 1.005 | 0.986 - 1.025 | 0.46 | 13 | same |
| complex | 131072 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.45 (1.10) | 0.46 (1.07) | 1.005 | 0.989 - 1.012 | 0.46 | 5 | same |
| complex | 131072 | resident | OTFFT-avx2 | d72 | 20/20 | 0.41 (1.08) | 0.42 (1.08) | 1.012 | 0.997 - 1.029 | 0.37 | 9 | same |
| dct | 16384 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.04 (1.07) | 0.04 (1.06) | 1.000 | 0.985 - 1.011 | 0.52 | 6 | same |
| dct | 16384 | resident | OTFFT-avx2 | d72 | 20/20 | 0.04 (1.07) | 0.04 (1.06) | 1.002 | 0.983 - 1.021 | 0.48 | 12 | same |
| dct | 32768 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.09 (1.06) | 0.09 (1.10) | 0.995 | 0.986 - 1.009 | 0.55 | 5 | same |
| dct | 32768 | resident | OTFFT-avx2 | d72 | 20/20 | 0.09 (1.07) | 0.09 (1.12) | 1.002 | 0.989 - 1.017 | 0.44 | 7 | same |
| dct | 65536 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.19 (1.10) | 0.19 (1.34) | 1.007 | 0.987 - 1.026 | 0.43 | 13 | same |
| dct | 65536 | resident | OTFFT-avx2 | d72 | 20/20 | 0.18 (1.11) | 0.18 (1.33) | 1.009 | 0.979 - 1.021 | 0.44 | 15 | same |
| dct | 131072 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.36 (1.10) | 0.36 (1.07) | 1.002 | 0.984 - 1.014 | 0.53 | 8 | same |
| dct | 131072 | resident | OTFFT-avx2 | d72 | 20/20 | 0.34 (1.09) | 0.34 (1.13) | 1.001 | 0.990 - 1.008 | 0.51 | 3 | same |
| real | 16384 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.03 (1.07) | 0.03 (1.08) | 1.007 | 0.985 - 1.013 | 0.53 | 7 | same |
| real | 16384 | resident | OTFFT-avx2 | d72 | 20/20 | 0.02 (1.09) | 0.02 (1.07) | 1.007 | 0.986 - 1.018 | 0.51 | 9 | same |
| real | 32768 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.06 (1.10) | 0.06 (1.12) | 0.998 | 0.984 - 1.015 | 0.54 | 8 | same |
| real | 32768 | resident | OTFFT-avx2 | d72 | 20/20 | 0.06 (1.12) | 0.06 (1.12) | 1.001 | 0.983 - 1.019 | 0.53 | 11 | same |
| real | 65536 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.21 (1.05) | 0.13 (1.10) | 0.628 | 0.621 - 0.632 | 1.00 | 3 | faster |
| real | 65536 | resident | OTFFT-avx2 | d72 | 20/20 | 0.20 (1.06) | 0.12 (1.11) | 0.611 | 0.603 - 0.618 | 1.00 | 5 | faster |
| real | 131072 | fresh | OTFFT-avx2 | d72 | 20/20 | 0.28 (1.06) | 0.28 (1.11) | 1.003 | 0.987 - 1.015 | 0.47 | 7 | same |
| real | 131072 | resident | OTFFT-avx2 | d72 | 20/20 | 0.26 (1.08) | 0.26 (1.13) | 0.997 | 0.981 - 1.010 | 0.53 | 8 | same |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 16384 | fresh | OTFFT-avx2 | d72 | 1.004 | scatter same, contiguous same |
| complex | 16384 | resident | OTFFT-avx2 | d72 | 1.003 | scatter same, contiguous same |
| complex | 32768 | fresh | OTFFT-avx2 | d72 | 0.542 | scatter faster, contiguous faster |
| complex | 32768 | resident | OTFFT-avx2 | d72 | 0.528 | scatter faster, contiguous faster |
| complex | 65536 | fresh | OTFFT-avx2 | d72 | 1.006 | scatter same, contiguous same |
| complex | 65536 | resident | OTFFT-avx2 | d72 | 1.000 | scatter same, contiguous same |
| complex | 131072 | fresh | OTFFT-avx2 | d72 | 1.010 | scatter same, contiguous same |
| complex | 131072 | resident | OTFFT-avx2 | d72 | 1.010 | scatter same, contiguous same |
| dct | 16384 | fresh | OTFFT-avx2 | d72 | 1.007 | scatter same, contiguous same |
| dct | 16384 | resident | OTFFT-avx2 | d72 | 1.007 | scatter same, contiguous same |
| dct | 32768 | fresh | OTFFT-avx2 | d72 | 1.000 | scatter same, contiguous same |
| dct | 32768 | resident | OTFFT-avx2 | d72 | 1.002 | scatter same, contiguous same |
| dct | 65536 | fresh | OTFFT-avx2 | d72 | 1.012 | scatter unclear, contiguous same |
| dct | 65536 | resident | OTFFT-avx2 | d72 | 1.008 | scatter same, contiguous same |
| dct | 131072 | fresh | OTFFT-avx2 | d72 | 0.999 | scatter same, contiguous same |
| dct | 131072 | resident | OTFFT-avx2 | d72 | 1.005 | scatter same, contiguous same |
| real | 16384 | fresh | OTFFT-avx2 | d72 | 1.006 | scatter same, contiguous same |
| real | 16384 | resident | OTFFT-avx2 | d72 | 1.007 | scatter same, contiguous same |
| real | 32768 | fresh | OTFFT-avx2 | d72 | 1.006 | scatter same, contiguous same |
| real | 32768 | resident | OTFFT-avx2 | d72 | 1.006 | scatter same, contiguous same |
| real | 65536 | fresh | OTFFT-avx2 | d72 | 0.632 | scatter faster, contiguous faster |
| real | 65536 | resident | OTFFT-avx2 | d72 | 0.616 | scatter faster, contiguous faster |
| real | 131072 | fresh | OTFFT-avx2 | d72 | 1.006 | scatter same, contiguous same |
| real | 131072 | resident | OTFFT-avx2 | d72 | 1.005 | scatter same, contiguous same |

