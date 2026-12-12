Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 1048576 | fresh | OTFFT-avx2 | stream | 20/20 | 3.26 (1.30) | 3.83 (1.28) | 1.174 | 1.163 - 1.188 | 0.12 | 4 | slower |
| complex | 1048576 | resident | OTFFT-avx2 | stream | 20/20 | 1.51 (1.46) | 2.64 (1.41) | 1.743 | 1.718 - 1.768 | 0.00 | 7 | slower |
| complex | 2097152 | fresh | OTFFT-avx2 | stream | 20/20 | 8.44 (1.18) | 7.90 (1.15) | 0.936 | 0.902 - 0.958 | 0.84 | 30 | faster |
| complex | 2097152 | resident | OTFFT-avx2 | stream | 20/20 | 6.00 (1.20) | 5.29 (1.17) | 0.882 | 0.814 - 0.964 | 0.88 | 237 | faster |
| complex | 4194304 | fresh | OTFFT-avx2 | stream | 20/20 | 19.33 (1.10) | 15.83 (1.11) | 0.819 | 0.762 - 0.830 | 1.00 | 60 | faster |
| complex | 4194304 | resident | OTFFT-avx2 | stream | 20/20 | 15.09 (1.09) | 10.66 (1.18) | 0.706 | 0.660 - 0.712 | 1.00 | 48 | faster |
| complex | 8388608 | fresh | OTFFT-avx2 | stream | 20/20 | 43.97 (1.11) | 35.47 (1.15) | 0.807 | 0.722 - 0.817 | 1.00 | 126 | faster |
| complex | 8388608 | resident | OTFFT-avx2 | stream | 20/20 | 34.18 (1.13) | 24.98 (1.21) | 0.731 | 0.628 - 0.749 | 1.00 | 251 | faster |
| complex | 16777216 | fresh | OTFFT-avx2 | stream | 20/20 | 90.54 (1.12) | 72.88 (1.16) | 0.805 | 0.796 - 0.811 | 1.00 | 3 | faster |
| complex | 16777216 | resident | OTFFT-avx2 | stream | 20/20 | 69.68 (1.15) | 51.42 (1.23) | 0.738 | 0.732 - 0.748 | 1.00 | 4 | faster |
| dct | 1048576 | fresh | OTFFT-avx2 | stream | 20/20 | 4.85 (1.11) | 4.82 (1.17) | 0.994 | 0.981 - 1.014 | 0.59 | 10 | same |
| dct | 1048576 | resident | OTFFT-avx2 | stream | 20/20 | 3.61 (1.17) | 3.58 (1.16) | 0.991 | 0.969 - 1.014 | 0.62 | 17 | same |
| dct | 2097152 | fresh | OTFFT-avx2 | stream | 20/20 | 11.68 (1.05) | 11.62 (1.07) | 0.995 | 0.985 - 1.004 | 0.61 | 4 | same |
| dct | 2097152 | resident | OTFFT-avx2 | stream | 20/20 | 10.25 (1.06) | 10.15 (1.12) | 0.990 | 0.980 - 1.000 | 0.68 | 4 | same |
| dct | 4194304 | fresh | OTFFT-avx2 | stream | 20/20 | 26.31 (1.05) | 26.35 (1.10) | 1.002 | 0.992 - 1.010 | 0.47 | 3 | same |
| dct | 4194304 | resident | OTFFT-avx2 | stream | 20/20 | 24.04 (1.07) | 24.04 (1.08) | 1.000 | 0.990 - 1.008 | 0.51 | 3 | same |
| dct | 8388608 | fresh | OTFFT-avx2 | stream | 20/20 | 58.74 (1.08) | 58.71 (1.09) | 1.000 | 0.987 - 1.009 | 0.51 | 4 | same |
| dct | 8388608 | resident | OTFFT-avx2 | stream | 20/20 | 54.02 (1.08) | 53.99 (1.09) | 1.000 | 0.987 - 1.010 | 0.51 | 5 | same |
| dct | 16777216 | fresh | OTFFT-avx2 | stream | 20/20 | 126.89 (1.05) | 127.49 (1.07) | 1.005 | 0.987 - 1.018 | 0.52 | 8 | same |
| dct | 16777216 | resident | OTFFT-avx2 | stream | 20/20 | 117.46 (1.05) | 117.38 (1.08) | 0.999 | 0.985 - 1.014 | 0.53 | 7 | same |
| real | 1048576 | fresh | OTFFT-avx2 | stream | 20/20 | 3.11 (1.17) | 3.28 (1.19) | 1.056 | 0.993 - 1.092 | 0.36 | 75 | unclear |
| real | 1048576 | resident | OTFFT-avx2 | stream | 20/20 | 1.82 (1.18) | 1.83 (1.17) | 1.003 | 0.977 - 1.033 | 0.48 | 27 | unclear |
| real | 2097152 | fresh | OTFFT-avx2 | stream | 20/20 | 6.01 (1.22) | 6.15 (1.13) | 1.023 | 0.996 - 1.036 | 0.34 | 14 | unclear |
| real | 2097152 | resident | OTFFT-avx2 | stream | 20/20 | 4.20 (1.37) | 4.13 (1.20) | 0.984 | 0.949 - 1.010 | 0.61 | 32 | unclear |
| real | 4194304 | fresh | OTFFT-avx2 | stream | 20/20 | 14.59 (1.07) | 13.43 (1.10) | 0.921 | 0.905 - 0.932 | 0.99 | 7 | faster |
| real | 4194304 | resident | OTFFT-avx2 | stream | 20/20 | 11.66 (1.09) | 10.56 (1.15) | 0.905 | 0.889 - 0.915 | 0.99 | 7 | faster |
| real | 8388608 | fresh | OTFFT-avx2 | stream | 20/20 | 32.56 (1.05) | 28.46 (1.07) | 0.874 | 0.866 - 0.882 | 1.00 | 3 | faster |
| real | 8388608 | resident | OTFFT-avx2 | stream | 20/20 | 27.18 (1.06) | 23.39 (1.08) | 0.860 | 0.850 - 0.870 | 1.00 | 5 | faster |
| real | 16777216 | fresh | OTFFT-avx2 | stream | 20/20 | 67.13 (1.08) | 58.33 (1.08) | 0.869 | 0.863 - 0.876 | 1.00 | 2 | faster |
| real | 16777216 | resident | OTFFT-avx2 | stream | 20/20 | 56.84 (1.07) | 48.36 (1.10) | 0.851 | 0.842 - 0.860 | 1.00 | 4 | faster |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 1048576 | fresh | OTFFT-avx2 | stream | 20/20 | 4.58 (1.83) | 4.28 (1.52) | 0.936 | 0.843 - 1.062 | 0.60 | 438 | unclear |
| complex | 1048576 | resident | OTFFT-avx2 | stream | 20/20 | 3.22 (2.95) | 3.13 (1.64) | 0.972 | 0.884 - 1.147 | 0.51 | 560 | unclear |
| complex | 2097152 | fresh | OTFFT-avx2 | stream | 20/20 | 9.27 (1.38) | 8.21 (1.18) | 0.885 | 0.856 - 0.910 | 0.95 | 31 | faster |
| complex | 2097152 | resident | OTFFT-avx2 | stream | 20/20 | 6.89 (1.53) | 5.75 (1.24) | 0.834 | 0.799 - 0.870 | 0.97 | 59 | faster |
| complex | 4194304 | fresh | OTFFT-avx2 | stream | 20/20 | 20.63 (1.20) | 17.37 (1.65) | 0.842 | 0.816 - 0.868 | 0.95 | 32 | faster |
| complex | 4194304 | resident | OTFFT-avx2 | stream | 20/20 | 16.02 (1.25) | 12.17 (1.87) | 0.760 | 0.729 - 0.791 | 0.95 | 55 | faster |
| complex | 8388608 | fresh | OTFFT-avx2 | stream | 20/20 | 46.21 (1.45) | 39.00 (1.28) | 0.844 | 0.789 - 0.875 | 1.00 | 89 | faster |
| complex | 8388608 | resident | OTFFT-avx2 | stream | 20/20 | 36.37 (1.56) | 29.17 (1.40) | 0.802 | 0.735 - 0.827 | 1.00 | 116 | faster |
| complex | 16777216 | fresh | OTFFT-avx2 | stream | 20/20 | 103.87 (1.55) | 78.64 (1.63) | 0.757 | 0.721 - 0.831 | 0.97 | 166 | faster |
| complex | 16777216 | resident | OTFFT-avx2 | stream | 20/20 | 83.47 (1.66) | 58.67 (1.87) | 0.703 | 0.663 - 0.765 | 0.97 | 168 | faster |
| dct | 1048576 | fresh | OTFFT-avx2 | stream | 20/20 | 4.89 (1.19) | 4.90 (1.22) | 1.001 | 0.955 - 1.046 | 0.51 | 68 | unclear |
| dct | 1048576 | resident | OTFFT-avx2 | stream | 20/20 | 3.63 (1.26) | 3.65 (1.40) | 1.005 | 0.953 - 1.070 | 0.50 | 112 | unclear |
| dct | 2097152 | fresh | OTFFT-avx2 | stream | 20/20 | 11.64 (1.16) | 11.62 (1.12) | 0.998 | 0.981 - 1.018 | 0.52 | 12 | same |
| dct | 2097152 | resident | OTFFT-avx2 | stream | 20/20 | 10.16 (1.17) | 10.22 (1.12) | 1.006 | 0.986 - 1.029 | 0.44 | 15 | same |
| dct | 4194304 | fresh | OTFFT-avx2 | stream | 20/20 | 26.96 (1.19) | 26.74 (1.25) | 0.992 | 0.969 - 1.017 | 0.56 | 20 | same |
| dct | 4194304 | resident | OTFFT-avx2 | stream | 20/20 | 24.76 (1.20) | 24.41 (1.27) | 0.986 | 0.964 - 1.018 | 0.60 | 25 | same |
| dct | 8388608 | fresh | OTFFT-avx2 | stream | 20/20 | 60.56 (1.07) | 59.94 (1.09) | 0.990 | 0.970 - 1.011 | 0.61 | 14 | same |
| dct | 8388608 | resident | OTFFT-avx2 | stream | 20/20 | 56.04 (1.08) | 55.24 (1.11) | 0.986 | 0.965 - 1.011 | 0.61 | 19 | same |
| dct | 16777216 | fresh | OTFFT-avx2 | stream | 20/20 | 130.45 (1.07) | 129.62 (1.07) | 0.994 | 0.979 - 1.007 | 0.62 | 7 | same |
| dct | 16777216 | resident | OTFFT-avx2 | stream | 20/20 | 120.92 (1.09) | 120.25 (1.10) | 0.995 | 0.982 - 1.012 | 0.53 | 8 | same |
| real | 1048576 | fresh | OTFFT-avx2 | stream | 20/20 | 3.19 (1.45) | 3.10 (1.33) | 0.971 | 0.944 - 1.050 | 0.56 | 93 | unclear |
| real | 1048576 | resident | OTFFT-avx2 | stream | 20/20 | 1.89 (1.82) | 1.86 (1.57) | 0.985 | 0.943 - 1.041 | 0.54 | 81 | unclear |
| real | 2097152 | fresh | OTFFT-avx2 | stream | 20/20 | 6.29 (1.43) | 6.08 (1.42) | 0.967 | 0.936 - 1.029 | 0.58 | 74 | unclear |
| real | 2097152 | resident | OTFFT-avx2 | stream | 20/20 | 4.61 (1.66) | 4.27 (1.69) | 0.927 | 0.887 - 0.996 | 0.66 | 111 | faster |
| real | 4194304 | fresh | OTFFT-avx2 | stream | 20/20 | 14.97 (1.13) | 13.47 (1.20) | 0.899 | 0.878 - 0.915 | 0.96 | 14 | faster |
| real | 4194304 | resident | OTFFT-avx2 | stream | 20/20 | 12.08 (1.16) | 10.50 (1.24) | 0.869 | 0.847 - 0.889 | 0.96 | 20 | faster |
| real | 8388608 | fresh | OTFFT-avx2 | stream | 20/20 | 32.88 (1.07) | 28.62 (1.18) | 0.870 | 0.860 - 0.876 | 0.99 | 4 | faster |
| real | 8388608 | resident | OTFFT-avx2 | stream | 20/20 | 27.61 (1.08) | 23.18 (1.21) | 0.840 | 0.826 - 0.849 | 1.00 | 7 | faster |
| real | 16777216 | fresh | OTFFT-avx2 | stream | 20/20 | 76.03 (1.19) | 62.56 (1.14) | 0.823 | 0.807 - 0.860 | 1.00 | 34 | faster |
| real | 16777216 | resident | OTFFT-avx2 | stream | 20/20 | 65.54 (1.21) | 52.07 (1.15) | 0.794 | 0.772 - 0.831 | 1.00 | 45 | faster |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 1048576 | fresh | OTFFT-avx2 | stream | 1.048 | scatter slower, contiguous unclear |
| complex | 1048576 | resident | OTFFT-avx2 | stream | 1.302 | scatter slower, contiguous unclear |
| complex | 2097152 | fresh | OTFFT-avx2 | stream | 0.910 | scatter faster, contiguous faster |
| complex | 2097152 | resident | OTFFT-avx2 | stream | 0.857 | scatter faster, contiguous faster |
| complex | 4194304 | fresh | OTFFT-avx2 | stream | 0.830 | scatter faster, contiguous faster |
| complex | 4194304 | resident | OTFFT-avx2 | stream | 0.733 | scatter faster, contiguous faster |
| complex | 8388608 | fresh | OTFFT-avx2 | stream | 0.825 | scatter faster, contiguous faster |
| complex | 8388608 | resident | OTFFT-avx2 | stream | 0.766 | scatter faster, contiguous faster |
| complex | 16777216 | fresh | OTFFT-avx2 | stream | 0.781 | scatter faster, contiguous faster |
| complex | 16777216 | resident | OTFFT-avx2 | stream | 0.720 | scatter faster, contiguous faster |
| dct | 1048576 | fresh | OTFFT-avx2 | stream | 0.998 | scatter same, contiguous unclear |
| dct | 1048576 | resident | OTFFT-avx2 | stream | 0.998 | scatter same, contiguous unclear |
| dct | 2097152 | fresh | OTFFT-avx2 | stream | 0.996 | scatter same, contiguous same |
| dct | 2097152 | resident | OTFFT-avx2 | stream | 0.998 | scatter same, contiguous same |
| dct | 4194304 | fresh | OTFFT-avx2 | stream | 0.997 | scatter same, contiguous same |
| dct | 4194304 | resident | OTFFT-avx2 | stream | 0.993 | scatter same, contiguous same |
| dct | 8388608 | fresh | OTFFT-avx2 | stream | 0.995 | scatter same, contiguous same |
| dct | 8388608 | resident | OTFFT-avx2 | stream | 0.993 | scatter same, contiguous same |
| dct | 16777216 | fresh | OTFFT-avx2 | stream | 0.999 | scatter same, contiguous same |
| dct | 16777216 | resident | OTFFT-avx2 | stream | 0.997 | scatter same, contiguous same |
| real | 1048576 | fresh | OTFFT-avx2 | stream | 1.012 | scatter unclear, contiguous unclear |
| real | 1048576 | resident | OTFFT-avx2 | stream | 0.994 | scatter unclear, contiguous unclear |
| real | 2097152 | fresh | OTFFT-avx2 | stream | 0.995 | scatter unclear, contiguous unclear |
| real | 2097152 | resident | OTFFT-avx2 | stream | 0.955 | scatter unclear, contiguous faster |
| real | 4194304 | fresh | OTFFT-avx2 | stream | 0.910 | scatter faster, contiguous faster |
| real | 4194304 | resident | OTFFT-avx2 | stream | 0.887 | scatter faster, contiguous faster |
| real | 8388608 | fresh | OTFFT-avx2 | stream | 0.872 | scatter faster, contiguous faster |
| real | 8388608 | resident | OTFFT-avx2 | stream | 0.850 | scatter faster, contiguous faster |
| real | 16777216 | fresh | OTFFT-avx2 | stream | 0.846 | scatter faster, contiguous faster |
| real | 16777216 | resident | OTFFT-avx2 | stream | 0.822 | scatter faster, contiguous faster |
