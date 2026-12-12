Baseline: base. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 1048576 | resident | OTFFT-avx2 | nt | 12/12 | 11.67 (1.01) | 9.94 (1.01) | 0.852 | 0.847 - 0.856 | 1.00 | 2 | faster |
| complex | 1048576 | resident | OTFFT-avx2 | nt_tp | 12/12 | 11.67 (1.01) | 9.93 (1.01) | 0.851 | 0.847 - 0.855 | 1.00 | 2 | faster |
| complex | 2097152 | resident | OTFFT-avx2 | nt | 12/12 | 22.70 (1.02) | 26.03 (1.04) | 1.147 | 1.143 - 1.151 | 0.00 | 2 | slower |
| complex | 2097152 | resident | OTFFT-avx2 | nt_tp | 12/12 | 22.70 (1.02) | 20.35 (1.07) | 0.897 | 0.892 - 0.901 | 1.00 | 2 | faster |
| complex | 4194304 | resident | OTFFT-avx2 | nt | 12/12 | 42.21 (1.05) | 64.74 (1.01) | 1.534 | 1.474 - 1.542 | 0.00 | 11 | slower |
| complex | 4194304 | resident | OTFFT-avx2 | nt_tp | 12/12 | 42.21 (1.05) | 37.33 (1.07) | 0.884 | 0.850 - 0.930 | 1.00 | 40 | faster |
| complex | 8388608 | resident | OTFFT-avx2 | nt | 12/12 | 154.43 (1.01) | 154.70 (1.01) | 1.002 | 0.999 - 1.004 | 0.42 | 2 | same |
| complex | 8388608 | resident | OTFFT-avx2 | nt_tp | 12/12 | 154.43 (1.01) | 102.03 (1.02) | 0.661 | 0.659 - 0.664 | 1.00 | 2 | faster |
| complex | 16777216 | resident | OTFFT-avx2 | nt | 12/12 | 320.57 (1.01) | 320.78 (1.01) | 1.001 | 0.996 - 1.004 | 0.48 | 2 | same |
| complex | 16777216 | resident | OTFFT-avx2 | nt_tp | 12/12 | 320.57 (1.01) | 216.66 (1.06) | 0.676 | 0.670 - 0.683 | 1.00 | 2 | faster |
| dct | 1048576 | resident | OTFFT-avx2 | nt | 12/12 | 8.05 (1.01) | 7.99 (1.06) | 0.992 | 0.988 - 0.997 | 0.83 | 2 | same |
| dct | 1048576 | resident | OTFFT-avx2 | nt_tp | 12/12 | 8.05 (1.01) | 8.04 (1.01) | 0.999 | 0.995 - 1.002 | 0.61 | 2 | same |
| dct | 2097152 | resident | OTFFT-avx2 | nt | 12/12 | 18.06 (1.01) | 18.51 (1.01) | 1.025 | 1.019 - 1.028 | 0.00 | 2 | same |
| dct | 2097152 | resident | OTFFT-avx2 | nt_tp | 12/12 | 18.06 (1.01) | 18.05 (1.02) | 0.999 | 0.995 - 1.002 | 0.55 | 2 | same |
| dct | 4194304 | resident | OTFFT-avx2 | nt | 12/12 | 40.84 (1.03) | 39.89 (1.02) | 0.977 | 0.973 - 0.984 | 0.96 | 2 | same |
| dct | 4194304 | resident | OTFFT-avx2 | nt_tp | 12/12 | 40.84 (1.03) | 40.52 (1.02) | 0.992 | 0.986 - 1.000 | 0.80 | 2 | same |
| dct | 8388608 | resident | OTFFT-avx2 | nt | 12/12 | 80.65 (1.02) | 80.99 (1.03) | 1.004 | 1.000 - 1.021 | 0.22 | 3 | same |
| dct | 8388608 | resident | OTFFT-avx2 | nt_tp | 12/12 | 80.65 (1.02) | 80.78 (1.01) | 1.002 | 0.998 - 1.004 | 0.35 | 2 | same |
| dct | 16777216 | resident | OTFFT-avx2 | nt | 12/12 | 235.77 (1.01) | 235.66 (1.00) | 1.000 | 0.998 - 1.002 | 0.48 | 2 | same |
| dct | 16777216 | resident | OTFFT-avx2 | nt_tp | 12/12 | 235.77 (1.01) | 185.49 (1.02) | 0.787 | 0.785 - 0.789 | 1.00 | 2 | faster |
| real | 1048576 | resident | OTFFT-avx2 | nt | 12/12 | 4.88 (1.02) | 4.85 (1.02) | 0.995 | 0.989 - 1.001 | 0.72 | 2 | same |
| real | 1048576 | resident | OTFFT-avx2 | nt_tp | 12/12 | 4.88 (1.02) | 4.87 (1.03) | 0.999 | 0.994 - 1.008 | 0.50 | 2 | same |
| real | 2097152 | resident | OTFFT-avx2 | nt | 12/12 | 11.75 (1.01) | 11.71 (1.01) | 0.997 | 0.995 - 1.004 | 0.62 | 2 | same |
| real | 2097152 | resident | OTFFT-avx2 | nt_tp | 12/12 | 11.75 (1.01) | 11.70 (1.01) | 0.996 | 0.994 - 1.000 | 0.72 | 2 | same |
| real | 4194304 | resident | OTFFT-avx2 | nt | 12/12 | 27.66 (1.02) | 28.76 (1.02) | 1.040 | 1.034 - 1.047 | 0.00 | 2 | slower |
| real | 4194304 | resident | OTFFT-avx2 | nt_tp | 12/12 | 27.66 (1.02) | 27.88 (1.03) | 1.008 | 0.996 - 1.013 | 0.32 | 2 | same |
| real | 8388608 | resident | OTFFT-avx2 | nt | 12/12 | 56.18 (1.05) | 76.56 (1.01) | 1.363 | 1.355 - 1.368 | 0.00 | 2 | slower |
| real | 8388608 | resident | OTFFT-avx2 | nt_tp | 12/12 | 56.18 (1.05) | 48.72 (1.02) | 0.867 | 0.862 - 0.872 | 1.00 | 2 | faster |
| real | 16777216 | resident | OTFFT-avx2 | nt | 12/12 | 188.37 (1.01) | 189.25 (1.01) | 1.005 | 1.002 - 1.008 | 0.04 | 2 | same |
| real | 16777216 | resident | OTFFT-avx2 | nt_tp | 12/12 | 188.37 (1.01) | 124.93 (1.02) | 0.663 | 0.662 - 0.666 | 1.00 | 2 | faster |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 1048576 | resident | OTFFT-avx2 | nt | 12/12 | 13.30 (1.10) | 8.89 (1.03) | 0.668 | 0.665 - 0.670 | 1.00 | 2 | faster |
| complex | 1048576 | resident | OTFFT-avx2 | nt_tp | 12/12 | 13.30 (1.10) | 8.91 (1.01) | 0.670 | 0.667 - 0.674 | 1.00 | 2 | faster |
| complex | 2097152 | resident | OTFFT-avx2 | nt | 12/12 | 30.12 (1.10) | 25.76 (1.05) | 0.855 | 0.851 - 0.880 | 1.00 | 6 | faster |
| complex | 2097152 | resident | OTFFT-avx2 | nt_tp | 12/12 | 30.12 (1.10) | 25.94 (1.05) | 0.861 | 0.856 - 0.876 | 1.00 | 3 | faster |
| complex | 4194304 | resident | OTFFT-avx2 | nt | 12/12 | 72.41 (1.05) | 64.51 (1.02) | 0.891 | 0.882 - 0.903 | 1.00 | 3 | faster |
| complex | 4194304 | resident | OTFFT-avx2 | nt_tp | 12/12 | 72.41 (1.05) | 64.53 (1.53) | 0.891 | 0.758 - 0.903 | 1.00 | 151 | faster |
| complex | 8388608 | resident | OTFFT-avx2 | nt | 12/12 | 166.65 (1.26) | 168.91 (1.31) | 1.014 | 0.949 - 1.100 | 0.42 | 108 | unclear |
| complex | 8388608 | resident | OTFFT-avx2 | nt_tp | 12/12 | 166.65 (1.26) | 212.91 (1.37) | 1.278 | 1.158 - 1.339 | 0.03 | 105 | slower |
| complex | 16777216 | resident | OTFFT-avx2 | nt | 12/12 | 476.22 (1.16) | 471.86 (1.44) | 0.991 | 0.880 - 1.052 | 0.65 | 158 | unclear |
| complex | 16777216 | resident | OTFFT-avx2 | nt_tp | 12/12 | 476.22 (1.16) | 451.71 (1.28) | 0.949 | 0.859 - 0.978 | 0.94 | 83 | faster |
| dct | 1048576 | resident | OTFFT-avx2 | nt | 12/12 | 8.11 (1.02) | 8.08 (1.02) | 0.997 | 0.994 - 1.003 | 0.59 | 2 | same |
| dct | 1048576 | resident | OTFFT-avx2 | nt_tp | 12/12 | 8.11 (1.02) | 8.05 (1.03) | 0.993 | 0.989 - 0.998 | 0.77 | 2 | same |
| dct | 2097152 | resident | OTFFT-avx2 | nt | 12/12 | 18.93 (1.11) | 18.96 (1.06) | 1.002 | 0.984 - 1.018 | 0.53 | 6 | same |
| dct | 2097152 | resident | OTFFT-avx2 | nt_tp | 12/12 | 18.93 (1.11) | 19.13 (1.06) | 1.011 | 1.000 - 1.021 | 0.31 | 3 | same |
| dct | 4194304 | resident | OTFFT-avx2 | nt | 12/12 | 41.50 (1.11) | 41.58 (1.08) | 1.002 | 0.966 - 1.030 | 0.44 | 21 | unclear |
| dct | 4194304 | resident | OTFFT-avx2 | nt_tp | 12/12 | 41.50 (1.11) | 42.09 (1.08) | 1.014 | 0.975 - 1.036 | 0.40 | 19 | unclear |
| dct | 8388608 | resident | OTFFT-avx2 | nt | 12/12 | 105.25 (1.01) | 105.01 (1.01) | 0.998 | 0.991 - 1.002 | 0.71 | 2 | same |
| dct | 8388608 | resident | OTFFT-avx2 | nt_tp | 12/12 | 105.25 (1.01) | 105.21 (1.28) | 1.000 | 0.904 - 1.007 | 0.58 | 58 | unclear |
| dct | 16777216 | resident | OTFFT-avx2 | nt | 12/12 | 395.97 (1.45) | 380.28 (1.58) | 0.960 | 0.738 - 1.003 | 0.69 | 465 | unclear |
| dct | 16777216 | resident | OTFFT-avx2 | nt_tp | 12/12 | 395.97 (1.45) | 397.54 (1.03) | 1.004 | 1.000 - 1.039 | 0.24 | 8 | unclear |
| real | 1048576 | resident | OTFFT-avx2 | nt | 12/12 | 4.92 (1.20) | 4.94 (1.29) | 1.003 | 0.909 - 1.098 | 0.40 | 178 | unclear |
| real | 1048576 | resident | OTFFT-avx2 | nt_tp | 12/12 | 4.92 (1.20) | 4.89 (1.21) | 0.994 | 0.899 - 1.039 | 0.65 | 103 | unclear |
| real | 2097152 | resident | OTFFT-avx2 | nt | 12/12 | 12.50 (1.21) | 12.66 (1.16) | 1.013 | 0.959 - 1.052 | 0.46 | 42 | unclear |
| real | 2097152 | resident | OTFFT-avx2 | nt_tp | 12/12 | 12.50 (1.21) | 12.62 (1.18) | 1.010 | 0.982 - 1.069 | 0.38 | 36 | unclear |
| real | 4194304 | resident | OTFFT-avx2 | nt | 12/12 | 29.95 (1.06) | 29.92 (1.06) | 0.999 | 0.979 - 1.035 | 0.42 | 16 | unclear |
| real | 4194304 | resident | OTFFT-avx2 | nt_tp | 12/12 | 29.95 (1.06) | 29.78 (1.04) | 0.994 | 0.978 - 1.020 | 0.51 | 9 | same |
| real | 8388608 | resident | OTFFT-avx2 | nt | 12/12 | 86.18 (1.02) | 76.48 (1.02) | 0.888 | 0.880 - 0.892 | 1.00 | 2 | faster |
| real | 8388608 | resident | OTFFT-avx2 | nt_tp | 12/12 | 86.18 (1.02) | 76.65 (1.41) | 0.890 | 0.776 - 0.895 | 1.00 | 99 | faster |
| real | 16777216 | resident | OTFFT-avx2 | nt | 12/12 | 239.51 (1.08) | 237.88 (1.17) | 0.993 | 0.955 - 1.054 | 0.43 | 48 | unclear |
| real | 16777216 | resident | OTFFT-avx2 | nt_tp | 12/12 | 239.51 (1.08) | 258.66 (1.11) | 1.080 | 0.991 - 1.113 | 0.19 | 67 | unclear |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 1048576 | resident | OTFFT-avx2 | nt | 0.754 | scatter faster, contiguous faster |
| complex | 1048576 | resident | OTFFT-avx2 | nt_tp | 0.755 | scatter faster, contiguous faster |
| complex | 2097152 | resident | OTFFT-avx2 | nt | 0.990 | scatter slower, contiguous faster |
| complex | 2097152 | resident | OTFFT-avx2 | nt_tp | 0.879 | scatter faster, contiguous faster |
| complex | 4194304 | resident | OTFFT-avx2 | nt | 1.169 | scatter slower, contiguous faster |
| complex | 4194304 | resident | OTFFT-avx2 | nt_tp | 0.888 | scatter faster, contiguous faster |
| complex | 8388608 | resident | OTFFT-avx2 | nt | 1.008 | scatter same, contiguous unclear |
| complex | 8388608 | resident | OTFFT-avx2 | nt_tp | 0.919 | scatter faster, contiguous slower |
| complex | 16777216 | resident | OTFFT-avx2 | nt | 0.996 | scatter same, contiguous unclear |
| complex | 16777216 | resident | OTFFT-avx2 | nt_tp | 0.801 | scatter faster, contiguous faster |
| dct | 1048576 | resident | OTFFT-avx2 | nt | 0.994 | scatter same, contiguous same |
| dct | 1048576 | resident | OTFFT-avx2 | nt_tp | 0.996 | scatter same, contiguous same |
| dct | 2097152 | resident | OTFFT-avx2 | nt | 1.013 | scatter same, contiguous same |
| dct | 2097152 | resident | OTFFT-avx2 | nt_tp | 1.005 | scatter same, contiguous same |
| dct | 4194304 | resident | OTFFT-avx2 | nt | 0.989 | scatter same, contiguous unclear |
| dct | 4194304 | resident | OTFFT-avx2 | nt_tp | 1.003 | scatter same, contiguous unclear |
| dct | 8388608 | resident | OTFFT-avx2 | nt | 1.001 | scatter same, contiguous same |
| dct | 8388608 | resident | OTFFT-avx2 | nt_tp | 1.001 | scatter same, contiguous unclear |
| dct | 16777216 | resident | OTFFT-avx2 | nt | 0.980 | scatter same, contiguous unclear |
| dct | 16777216 | resident | OTFFT-avx2 | nt_tp | 0.889 | scatter faster, contiguous unclear |
| real | 1048576 | resident | OTFFT-avx2 | nt | 0.999 | scatter same, contiguous unclear |
| real | 1048576 | resident | OTFFT-avx2 | nt_tp | 0.997 | scatter same, contiguous unclear |
| real | 2097152 | resident | OTFFT-avx2 | nt | 1.005 | scatter same, contiguous unclear |
| real | 2097152 | resident | OTFFT-avx2 | nt_tp | 1.003 | scatter same, contiguous unclear |
| real | 4194304 | resident | OTFFT-avx2 | nt | 1.019 | scatter slower, contiguous unclear |
| real | 4194304 | resident | OTFFT-avx2 | nt_tp | 1.001 | scatter same, contiguous same |
| real | 8388608 | resident | OTFFT-avx2 | nt | 1.100 | scatter slower, contiguous faster |
| real | 8388608 | resident | OTFFT-avx2 | nt_tp | 0.878 | scatter faster, contiguous faster |
| real | 16777216 | resident | OTFFT-avx2 | nt | 0.999 | scatter same, contiguous unclear |
| real | 16777216 | resident | OTFFT-avx2 | nt_tp | 0.846 | scatter faster, contiguous unclear |
