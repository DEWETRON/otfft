Baseline: base. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 1048576 | resident | OTFFT-avx2 | nt | 12/12 | 11.66 (1.01) | 9.93 (1.03) | 0.852 | 0.848 - 0.858 | 1.00 | 2 | faster |
| complex | 1048576 | resident | OTFFT-avx2 | nt_tp | 12/12 | 11.66 (1.01) | 9.92 (1.04) | 0.851 | 0.848 - 0.855 | 1.00 | 2 | faster |
| complex | 2097152 | resident | OTFFT-avx2 | nt | 12/12 | 22.87 (1.05) | 20.39 (1.05) | 0.892 | 0.879 - 0.900 | 1.00 | 3 | faster |
| complex | 2097152 | resident | OTFFT-avx2 | nt_tp | 12/12 | 22.87 (1.05) | 20.41 (1.02) | 0.893 | 0.877 - 0.900 | 1.00 | 4 | faster |
| complex | 4194304 | resident | OTFFT-avx2 | nt | 12/12 | 46.66 (1.06) | 41.02 (1.05) | 0.879 | 0.848 - 0.894 | 1.00 | 14 | faster |
| complex | 4194304 | resident | OTFFT-avx2 | nt_tp | 12/12 | 46.66 (1.06) | 40.93 (1.05) | 0.877 | 0.845 - 0.889 | 1.00 | 13 | faster |
| complex | 8388608 | resident | OTFFT-avx2 | nt | 12/12 | 154.46 (1.01) | 154.37 (1.01) | 0.999 | 0.998 - 1.002 | 0.50 | 2 | same |
| complex | 8388608 | resident | OTFFT-avx2 | nt_tp | 12/12 | 154.46 (1.01) | 100.46 (1.02) | 0.650 | 0.649 - 0.653 | 1.00 | 2 | faster |
| complex | 16777216 | resident | OTFFT-avx2 | nt | 12/12 | 319.55 (1.01) | 319.73 (1.01) | 1.001 | 0.996 - 1.003 | 0.53 | 2 | same |
| complex | 16777216 | resident | OTFFT-avx2 | nt_tp | 12/12 | 319.55 (1.01) | 210.89 (1.05) | 0.660 | 0.658 - 0.663 | 1.00 | 2 | faster |
| dct | 1048576 | resident | OTFFT-avx2 | nt | 12/12 | 8.39 (1.02) | 8.39 (1.03) | 1.000 | 0.995 - 1.008 | 0.49 | 2 | same |
| dct | 1048576 | resident | OTFFT-avx2 | nt_tp | 12/12 | 8.39 (1.02) | 8.39 (1.03) | 1.001 | 0.994 - 1.010 | 0.47 | 2 | same |
| dct | 2097152 | resident | OTFFT-avx2 | nt | 12/12 | 18.58 (1.02) | 18.54 (1.02) | 0.998 | 0.990 - 1.006 | 0.54 | 2 | same |
| dct | 2097152 | resident | OTFFT-avx2 | nt_tp | 12/12 | 18.58 (1.02) | 18.57 (1.02) | 1.000 | 0.992 - 1.008 | 0.47 | 2 | same |
| dct | 4194304 | resident | OTFFT-avx2 | nt | 12/12 | 40.83 (1.03) | 40.78 (1.02) | 0.999 | 0.992 - 1.006 | 0.51 | 2 | same |
| dct | 4194304 | resident | OTFFT-avx2 | nt_tp | 12/12 | 40.83 (1.03) | 40.88 (1.02) | 1.001 | 0.995 - 1.007 | 0.44 | 2 | same |
| dct | 8388608 | resident | OTFFT-avx2 | nt | 12/12 | 84.60 (1.03) | 84.46 (1.03) | 0.998 | 0.983 - 1.000 | 0.76 | 2 | same |
| dct | 8388608 | resident | OTFFT-avx2 | nt_tp | 12/12 | 84.60 (1.03) | 84.49 (1.01) | 0.999 | 0.983 - 1.000 | 0.74 | 2 | same |
| dct | 16777216 | resident | OTFFT-avx2 | nt | 12/12 | 236.09 (1.01) | 235.63 (1.01) | 0.998 | 0.996 - 1.006 | 0.49 | 2 | same |
| dct | 16777216 | resident | OTFFT-avx2 | nt_tp | 12/12 | 236.09 (1.01) | 190.91 (1.01) | 0.809 | 0.806 - 0.811 | 1.00 | 2 | faster |
| real | 1048576 | resident | OTFFT-avx2 | nt | 12/12 | 5.19 (1.06) | 5.20 (1.03) | 1.003 | 0.989 - 1.012 | 0.42 | 3 | same |
| real | 1048576 | resident | OTFFT-avx2 | nt_tp | 12/12 | 5.19 (1.06) | 5.16 (1.04) | 0.994 | 0.980 - 1.013 | 0.58 | 6 | same |
| real | 2097152 | resident | OTFFT-avx2 | nt | 12/12 | 12.62 (1.05) | 12.66 (1.03) | 1.003 | 0.996 - 1.012 | 0.40 | 2 | same |
| real | 2097152 | resident | OTFFT-avx2 | nt_tp | 12/12 | 12.62 (1.05) | 12.55 (1.05) | 0.994 | 0.983 - 1.009 | 0.56 | 4 | same |
| real | 4194304 | resident | OTFFT-avx2 | nt | 12/12 | 29.20 (1.03) | 29.30 (1.03) | 1.004 | 0.994 - 1.010 | 0.41 | 2 | same |
| real | 4194304 | resident | OTFFT-avx2 | nt_tp | 12/12 | 29.20 (1.03) | 29.19 (1.04) | 1.000 | 0.989 - 1.012 | 0.51 | 3 | same |
| real | 8388608 | resident | OTFFT-avx2 | nt | 12/12 | 60.01 (1.03) | 52.57 (1.03) | 0.876 | 0.870 - 0.881 | 1.00 | 2 | faster |
| real | 8388608 | resident | OTFFT-avx2 | nt_tp | 12/12 | 60.01 (1.03) | 52.52 (1.02) | 0.875 | 0.869 - 0.880 | 1.00 | 2 | faster |
| real | 16777216 | resident | OTFFT-avx2 | nt | 12/12 | 188.15 (1.01) | 188.21 (1.01) | 1.000 | 0.999 - 1.002 | 0.43 | 2 | same |
| real | 16777216 | resident | OTFFT-avx2 | nt_tp | 12/12 | 188.15 (1.01) | 123.37 (1.01) | 0.656 | 0.654 - 0.658 | 1.00 | 2 | faster |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 1048576 | resident | OTFFT-avx2 | nt | 12/12 | 32.70 (3.36) | 21.16 (3.14) | 0.647 | 0.386 - 0.912 | 0.80 | 3642 | faster |
| complex | 1048576 | resident | OTFFT-avx2 | nt_tp | 12/12 | 32.70 (3.36) | 16.76 (3.13) | 0.512 | 0.396 - 0.764 | 0.86 | 2122 | faster |
| complex | 2097152 | resident | OTFFT-avx2 | nt | 12/12 | 23.89 (1.43) | 23.33 (1.43) | 0.976 | 0.684 - 1.187 | 0.71 | 1496 | unclear |
| complex | 2097152 | resident | OTFFT-avx2 | nt_tp | 12/12 | 23.89 (1.43) | 27.80 (1.43) | 1.164 | 0.795 - 1.191 | 0.61 | 801 | unclear |
| complex | 4194304 | resident | OTFFT-avx2 | nt | 12/12 | 71.05 (1.46) | 64.09 (1.55) | 0.902 | 0.751 - 0.909 | 0.88 | 181 | faster |
| complex | 4194304 | resident | OTFFT-avx2 | nt_tp | 12/12 | 71.05 (1.46) | 64.14 (1.57) | 0.903 | 0.613 - 0.911 | 0.89 | 777 | faster |
| complex | 8388608 | resident | OTFFT-avx2 | nt | 12/12 | 165.05 (1.14) | 169.93 (1.11) | 1.030 | 0.971 - 1.080 | 0.34 | 56 | unclear |
| complex | 8388608 | resident | OTFFT-avx2 | nt_tp | 12/12 | 165.05 (1.14) | 222.98 (1.17) | 1.351 | 1.248 - 1.419 | 0.00 | 82 | slower |
| complex | 16777216 | resident | OTFFT-avx2 | nt | 12/12 | 467.29 (1.66) | 470.28 (1.38) | 1.006 | 0.917 - 1.087 | 0.51 | 143 | unclear |
| complex | 16777216 | resident | OTFFT-avx2 | nt_tp | 12/12 | 467.29 (1.66) | 462.38 (1.28) | 0.990 | 0.922 - 1.066 | 0.56 | 104 | unclear |
| dct | 1048576 | resident | OTFFT-avx2 | nt | 12/12 | 8.41 (1.04) | 8.41 (1.09) | 1.000 | 0.989 - 1.011 | 0.54 | 3 | same |
| dct | 1048576 | resident | OTFFT-avx2 | nt_tp | 12/12 | 8.41 (1.04) | 8.42 (1.03) | 1.001 | 0.990 - 1.008 | 0.56 | 2 | same |
| dct | 2097152 | resident | OTFFT-avx2 | nt | 12/12 | 20.76 (1.16) | 20.62 (1.16) | 0.993 | 0.891 - 1.053 | 0.66 | 139 | unclear |
| dct | 2097152 | resident | OTFFT-avx2 | nt_tp | 12/12 | 20.76 (1.16) | 21.00 (1.14) | 1.012 | 0.974 - 1.072 | 0.46 | 46 | unclear |
| dct | 4194304 | resident | OTFFT-avx2 | nt | 12/12 | 47.95 (1.23) | 49.69 (1.23) | 1.036 | 0.974 - 1.181 | 0.42 | 183 | unclear |
| dct | 4194304 | resident | OTFFT-avx2 | nt_tp | 12/12 | 47.95 (1.23) | 44.00 (1.24) | 0.918 | 0.843 - 1.109 | 0.61 | 372 | unclear |
| dct | 8388608 | resident | OTFFT-avx2 | nt | 12/12 | 105.05 (1.02) | 105.20 (1.02) | 1.001 | 0.997 - 1.008 | 0.37 | 2 | same |
| dct | 8388608 | resident | OTFFT-avx2 | nt_tp | 12/12 | 105.05 (1.02) | 105.05 (1.02) | 1.000 | 0.996 - 1.008 | 0.39 | 2 | same |
| dct | 16777216 | resident | OTFFT-avx2 | nt | 12/12 | 396.13 (1.31) | 396.93 (1.64) | 1.002 | 0.997 - 1.121 | 0.41 | 68 | unclear |
| dct | 16777216 | resident | OTFFT-avx2 | nt_tp | 12/12 | 396.13 (1.31) | 396.04 (1.03) | 1.000 | 0.996 - 1.118 | 0.49 | 66 | unclear |
| real | 1048576 | resident | OTFFT-avx2 | nt | 12/12 | 5.24 (1.07) | 5.17 (1.09) | 0.987 | 0.975 - 1.000 | 0.74 | 4 | same |
| real | 1048576 | resident | OTFFT-avx2 | nt_tp | 12/12 | 5.24 (1.07) | 5.19 (1.15) | 0.991 | 0.979 - 1.017 | 0.60 | 8 | same |
| real | 2097152 | resident | OTFFT-avx2 | nt | 12/12 | 14.48 (1.23) | 14.09 (1.22) | 0.973 | 0.880 - 1.087 | 0.58 | 220 | unclear |
| real | 2097152 | resident | OTFFT-avx2 | nt_tp | 12/12 | 14.48 (1.23) | 14.27 (1.22) | 0.986 | 0.919 - 1.081 | 0.55 | 130 | unclear |
| real | 4194304 | resident | OTFFT-avx2 | nt | 12/12 | 38.33 (1.08) | 38.23 (1.17) | 0.997 | 0.982 - 1.015 | 0.55 | 6 | same |
| real | 4194304 | resident | OTFFT-avx2 | nt_tp | 12/12 | 38.33 (1.08) | 38.03 (1.06) | 0.992 | 0.978 - 1.013 | 0.52 | 6 | same |
| real | 8388608 | resident | OTFFT-avx2 | nt | 12/12 | 86.16 (1.36) | 75.90 (1.39) | 0.881 | 0.873 - 0.893 | 0.86 | 3 | faster |
| real | 8388608 | resident | OTFFT-avx2 | nt_tp | 12/12 | 86.16 (1.36) | 75.50 (1.39) | 0.876 | 0.869 - 0.891 | 0.86 | 4 | faster |
| real | 16777216 | resident | OTFFT-avx2 | nt | 12/12 | 248.11 (1.38) | 246.73 (1.08) | 0.994 | 0.976 - 1.053 | 0.51 | 29 | unclear |
| real | 16777216 | resident | OTFFT-avx2 | nt_tp | 12/12 | 248.11 (1.38) | 243.00 (1.19) | 0.979 | 0.944 - 1.033 | 0.63 | 41 | unclear |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 1048576 | resident | OTFFT-avx2 | nt | 0.742 | scatter faster, contiguous faster |
| complex | 1048576 | resident | OTFFT-avx2 | nt_tp | 0.660 | scatter faster, contiguous faster |
| complex | 2097152 | resident | OTFFT-avx2 | nt | 0.933 | scatter faster, contiguous unclear |
| complex | 2097152 | resident | OTFFT-avx2 | nt_tp | 1.019 | scatter faster, contiguous unclear |
| complex | 4194304 | resident | OTFFT-avx2 | nt | 0.890 | scatter faster, contiguous faster |
| complex | 4194304 | resident | OTFFT-avx2 | nt_tp | 0.890 | scatter faster, contiguous faster |
| complex | 8388608 | resident | OTFFT-avx2 | nt | 1.014 | scatter same, contiguous unclear |
| complex | 8388608 | resident | OTFFT-avx2 | nt_tp | 0.937 | scatter faster, contiguous slower |
| complex | 16777216 | resident | OTFFT-avx2 | nt | 1.003 | scatter same, contiguous unclear |
| complex | 16777216 | resident | OTFFT-avx2 | nt_tp | 0.808 | scatter faster, contiguous unclear |
| dct | 1048576 | resident | OTFFT-avx2 | nt | 1.000 | scatter same, contiguous same |
| dct | 1048576 | resident | OTFFT-avx2 | nt_tp | 1.001 | scatter same, contiguous same |
| dct | 2097152 | resident | OTFFT-avx2 | nt | 0.996 | scatter same, contiguous unclear |
| dct | 2097152 | resident | OTFFT-avx2 | nt_tp | 1.006 | scatter same, contiguous unclear |
| dct | 4194304 | resident | OTFFT-avx2 | nt | 1.017 | scatter same, contiguous unclear |
| dct | 4194304 | resident | OTFFT-avx2 | nt_tp | 0.959 | scatter same, contiguous unclear |
| dct | 8388608 | resident | OTFFT-avx2 | nt | 1.000 | scatter same, contiguous same |
| dct | 8388608 | resident | OTFFT-avx2 | nt_tp | 0.999 | scatter same, contiguous same |
| dct | 16777216 | resident | OTFFT-avx2 | nt | 1.000 | scatter same, contiguous unclear |
| dct | 16777216 | resident | OTFFT-avx2 | nt_tp | 0.899 | scatter faster, contiguous unclear |
| real | 1048576 | resident | OTFFT-avx2 | nt | 0.995 | scatter same, contiguous same |
| real | 1048576 | resident | OTFFT-avx2 | nt_tp | 0.993 | scatter same, contiguous same |
| real | 2097152 | resident | OTFFT-avx2 | nt | 0.988 | scatter same, contiguous unclear |
| real | 2097152 | resident | OTFFT-avx2 | nt_tp | 0.990 | scatter same, contiguous unclear |
| real | 4194304 | resident | OTFFT-avx2 | nt | 1.000 | scatter same, contiguous same |
| real | 4194304 | resident | OTFFT-avx2 | nt_tp | 0.996 | scatter same, contiguous same |
| real | 8388608 | resident | OTFFT-avx2 | nt | 0.878 | scatter faster, contiguous faster |
| real | 8388608 | resident | OTFFT-avx2 | nt_tp | 0.876 | scatter faster, contiguous faster |
| real | 16777216 | resident | OTFFT-avx2 | nt | 0.997 | scatter same, contiguous unclear |
| real | 16777216 | resident | OTFFT-avx2 | nt_tp | 0.801 | scatter faster, contiguous unclear |
