Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.893 | 0.881 - 0.911 | 1.00 | 9 | faster |
| complex | 480 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.884 | 0.874 - 0.902 | 1.00 | 9 | faster |
| complex | 1000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.932 | 0.914 - 0.944 | 1.00 | 9 | faster |
| complex | 1000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.05) | 0.00 (1.04) | 0.929 | 0.911 - 0.938 | 1.00 | 7 | faster |
| complex | 3000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.05) | 0.01 (1.04) | 0.940 | 0.926 - 0.953 | 1.00 | 7 | faster |
| complex | 3000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.05) | 0.01 (1.04) | 0.940 | 0.924 - 0.953 | 1.00 | 8 | faster |
| complex | 10080 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.03 (1.07) | 0.03 (1.07) | 0.961 | 0.949 - 0.976 | 0.95 | 7 | unclear |
| complex | 10080 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.03 (1.07) | 0.03 (1.04) | 0.947 | 0.933 - 0.968 | 0.99 | 11 | faster |
| complex | 100000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.42 (1.12) | 0.43 (1.09) | 1.015 | 0.976 - 1.037 | 0.46 | 31 | unclear |
| complex | 100000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.26 (1.14) | 0.26 (1.05) | 0.996 | 0.982 - 1.004 | 0.64 | 4 | same |
| complex | 1000000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 3.05 (1.19) | 3.03 (1.19) | 0.994 | 0.991 - 0.997 | 0.83 | 2 | same |
| complex | 1000000 | resident | OTFFT-avx2 | firstpass | 20/20 | 1.31 (1.30) | 1.28 (1.29) | 0.981 | 0.971 - 0.994 | 0.76 | 5 | same |
| dct | 480 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.05) | 0.00 (1.03) | 0.970 | 0.957 - 0.985 | 0.95 | 7 | same |
| dct | 480 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 0.967 | 0.955 - 0.983 | 0.99 | 7 | same |
| dct | 1000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.990 | 0.967 - 1.004 | 0.73 | 12 | same |
| dct | 1000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.987 | 0.965 - 1.002 | 0.76 | 12 | same |
| dct | 3000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.05) | 0.01 (1.05) | 0.990 | 0.977 - 1.006 | 0.67 | 8 | same |
| dct | 3000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.12) | 0.01 (1.05) | 0.983 | 0.967 - 1.003 | 0.73 | 12 | same |
| dct | 10080 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.03 (1.09) | 0.03 (1.08) | 0.969 | 0.950 - 0.985 | 0.88 | 11 | same |
| dct | 10080 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.03 (1.10) | 0.02 (1.09) | 0.975 | 0.959 - 0.990 | 0.83 | 9 | same |
| dct | 100000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.31 (1.06) | 0.31 (1.08) | 0.993 | 0.970 - 1.007 | 0.61 | 12 | same |
| dct | 100000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.30 (1.05) | 0.29 (1.07) | 0.986 | 0.971 - 1.012 | 0.65 | 14 | same |
| dct | 1000000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 5.94 (1.15) | 5.94 (1.14) | 0.999 | 0.941 - 1.048 | 0.54 | 94 | unclear |
| dct | 1000000 | resident | OTFFT-avx2 | firstpass | 20/20 | 5.18 (1.13) | 5.21 (1.12) | 1.005 | 0.949 - 1.057 | 0.52 | 95 | unclear |
| real | 480 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.951 | 0.938 - 0.965 | 1.00 | 7 | unclear |
| real | 480 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.948 | 0.936 - 0.962 | 1.00 | 7 | faster |
| real | 1000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.976 | 0.963 - 0.990 | 0.86 | 6 | same |
| real | 1000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.15) | 0.00 (1.20) | 0.968 | 0.957 - 0.987 | 0.85 | 8 | same |
| real | 3000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.13) | 0.01 (1.05) | 0.983 | 0.973 - 1.000 | 0.74 | 7 | same |
| real | 3000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.05) | 0.00 (1.16) | 0.982 | 0.967 - 0.997 | 0.78 | 8 | same |
| real | 10080 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.02 (1.05) | 0.02 (1.04) | 0.958 | 0.947 - 0.972 | 0.99 | 6 | unclear |
| real | 10080 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.02 (1.05) | 0.02 (1.04) | 0.954 | 0.944 - 0.977 | 0.99 | 10 | unclear |
| real | 100000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.25 (1.05) | 0.24 (1.06) | 0.987 | 0.978 - 1.009 | 0.65 | 8 | same |
| real | 100000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.23 (1.06) | 0.23 (1.08) | 0.988 | 0.976 - 1.007 | 0.66 | 8 | same |
| real | 1000000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 2.84 (1.19) | 2.88 (1.17) | 1.011 | 0.999 - 1.061 | 0.33 | 31 | unclear |
| real | 1000000 | resident | OTFFT-avx2 | firstpass | 20/20 | 1.53 (1.22) | 1.70 (1.25) | 1.109 | 0.994 - 1.143 | 0.36 | 160 | unclear |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.907 | 0.893 - 0.917 | 1.00 | 6 | faster |
| complex | 480 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.20) | 0.00 (1.05) | 0.902 | 0.879 - 0.911 | 1.00 | 11 | faster |
| complex | 1000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.06) | 0.00 (1.08) | 0.946 | 0.926 - 0.952 | 1.00 | 7 | faster |
| complex | 1000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.06) | 0.00 (1.09) | 0.934 | 0.920 - 0.948 | 0.98 | 8 | faster |
| complex | 3000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.06) | 0.01 (1.05) | 0.951 | 0.933 - 0.960 | 1.00 | 7 | unclear |
| complex | 3000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.06) | 0.01 (1.05) | 0.947 | 0.929 - 0.962 | 1.00 | 10 | faster |
| complex | 10080 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.03 (1.06) | 0.03 (1.08) | 0.971 | 0.958 - 0.987 | 0.88 | 8 | same |
| complex | 10080 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.03 (1.06) | 0.03 (1.06) | 0.961 | 0.947 - 0.976 | 0.96 | 8 | unclear |
| complex | 100000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.42 (1.10) | 0.43 (1.17) | 1.007 | 0.983 - 1.024 | 0.43 | 14 | same |
| complex | 100000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.25 (1.15) | 0.26 (1.17) | 1.004 | 0.993 - 1.028 | 0.39 | 10 | same |
| complex | 1000000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 2.95 (1.18) | 2.94 (1.17) | 0.998 | 0.993 - 1.012 | 0.57 | 4 | same |
| complex | 1000000 | resident | OTFFT-avx2 | firstpass | 20/20 | 1.29 (1.36) | 1.28 (1.28) | 0.993 | 0.985 - 1.029 | 0.60 | 17 | same |
| dct | 480 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.05) | 0.00 (1.04) | 0.977 | 0.961 - 0.984 | 0.96 | 5 | same |
| dct | 480 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 0.973 | 0.955 - 0.981 | 0.98 | 6 | same |
| dct | 1000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.996 | 0.980 - 1.003 | 0.67 | 5 | same |
| dct | 1000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.997 | 0.978 - 1.007 | 0.66 | 7 | same |
| dct | 3000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.05) | 0.01 (1.05) | 0.997 | 0.984 - 1.012 | 0.57 | 7 | same |
| dct | 3000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.04) | 0.01 (1.05) | 0.995 | 0.981 - 1.006 | 0.64 | 6 | same |
| dct | 10080 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.03 (1.08) | 0.03 (1.06) | 0.989 | 0.971 - 1.002 | 0.74 | 9 | same |
| dct | 10080 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.02 (1.07) | 0.02 (1.12) | 0.983 | 0.963 - 0.999 | 0.78 | 12 | same |
| dct | 100000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.31 (1.08) | 0.30 (1.05) | 0.988 | 0.977 - 1.001 | 0.71 | 6 | same |
| dct | 100000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.29 (1.09) | 0.29 (1.05) | 0.994 | 0.963 - 1.003 | 0.70 | 14 | same |
| dct | 1000000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 5.95 (1.13) | 5.97 (1.13) | 1.004 | 0.968 - 1.021 | 0.51 | 25 | same |
| dct | 1000000 | resident | OTFFT-avx2 | firstpass | 20/20 | 5.16 (1.12) | 5.18 (1.12) | 1.004 | 0.955 - 1.026 | 0.48 | 43 | same |
| real | 480 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.04) | 0.00 (1.06) | 0.963 | 0.948 - 0.968 | 0.99 | 4 | unclear |
| real | 480 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 0.959 | 0.944 - 0.965 | 0.99 | 4 | unclear |
| real | 1000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.985 | 0.966 - 0.990 | 0.88 | 5 | same |
| real | 1000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 0.977 | 0.960 - 0.986 | 0.95 | 6 | same |
| real | 3000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.04) | 0.01 (1.05) | 0.995 | 0.978 - 1.001 | 0.72 | 5 | same |
| real | 3000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.13) | 0.00 (1.05) | 0.995 | 0.977 - 1.002 | 0.72 | 6 | same |
| real | 10080 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.02 (1.05) | 0.02 (1.05) | 0.969 | 0.956 - 0.981 | 0.94 | 6 | same |
| real | 10080 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.02 (1.05) | 0.02 (1.05) | 0.968 | 0.954 - 0.980 | 0.98 | 6 | same |
| real | 100000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.24 (1.09) | 0.24 (1.15) | 0.994 | 0.974 - 1.002 | 0.67 | 7 | same |
| real | 100000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.23 (1.08) | 0.23 (1.11) | 0.992 | 0.971 - 1.002 | 0.71 | 9 | same |
| real | 1000000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 2.81 (1.19) | 2.83 (1.15) | 1.005 | 0.941 - 1.014 | 0.56 | 47 | unclear |
| real | 1000000 | resident | OTFFT-avx2 | firstpass | 20/20 | 1.52 (1.19) | 1.51 (1.21) | 0.993 | 0.934 - 1.003 | 0.57 | 43 | unclear |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | firstpass | 0.900 | scatter faster, contiguous faster |
| complex | 480 | resident | OTFFT-avx2 | firstpass | 0.893 | scatter faster, contiguous faster |
| complex | 1000 | fresh | OTFFT-avx2 | firstpass | 0.939 | scatter faster, contiguous faster |
| complex | 1000 | resident | OTFFT-avx2 | firstpass | 0.931 | scatter faster, contiguous faster |
| complex | 3000 | fresh | OTFFT-avx2 | firstpass | 0.945 | scatter faster, contiguous unclear |
| complex | 3000 | resident | OTFFT-avx2 | firstpass | 0.944 | scatter faster, contiguous faster |
| complex | 10080 | fresh | OTFFT-avx2 | firstpass | 0.966 | scatter unclear, contiguous same |
| complex | 10080 | resident | OTFFT-avx2 | firstpass | 0.954 | scatter faster, contiguous unclear |
| complex | 100000 | fresh | OTFFT-avx2 | firstpass | 1.011 | scatter unclear, contiguous same |
| complex | 100000 | resident | OTFFT-avx2 | firstpass | 1.000 | scatter same, contiguous same |
| complex | 1000000 | fresh | OTFFT-avx2 | firstpass | 0.996 | scatter same, contiguous same |
| complex | 1000000 | resident | OTFFT-avx2 | firstpass | 0.987 | scatter same, contiguous same |
| dct | 480 | fresh | OTFFT-avx2 | firstpass | 0.973 | scatter same, contiguous same |
| dct | 480 | resident | OTFFT-avx2 | firstpass | 0.970 | scatter same, contiguous same |
| dct | 1000 | fresh | OTFFT-avx2 | firstpass | 0.993 | scatter same, contiguous same |
| dct | 1000 | resident | OTFFT-avx2 | firstpass | 0.992 | scatter same, contiguous same |
| dct | 3000 | fresh | OTFFT-avx2 | firstpass | 0.994 | scatter same, contiguous same |
| dct | 3000 | resident | OTFFT-avx2 | firstpass | 0.989 | scatter same, contiguous same |
| dct | 10080 | fresh | OTFFT-avx2 | firstpass | 0.979 | scatter same, contiguous same |
| dct | 10080 | resident | OTFFT-avx2 | firstpass | 0.979 | scatter same, contiguous same |
| dct | 100000 | fresh | OTFFT-avx2 | firstpass | 0.991 | scatter same, contiguous same |
| dct | 100000 | resident | OTFFT-avx2 | firstpass | 0.990 | scatter same, contiguous same |
| dct | 1000000 | fresh | OTFFT-avx2 | firstpass | 1.001 | scatter unclear, contiguous same |
| dct | 1000000 | resident | OTFFT-avx2 | firstpass | 1.005 | scatter unclear, contiguous same |
| real | 480 | fresh | OTFFT-avx2 | firstpass | 0.957 | scatter unclear, contiguous unclear |
| real | 480 | resident | OTFFT-avx2 | firstpass | 0.953 | scatter faster, contiguous unclear |
| real | 1000 | fresh | OTFFT-avx2 | firstpass | 0.980 | scatter same, contiguous same |
| real | 1000 | resident | OTFFT-avx2 | firstpass | 0.973 | scatter same, contiguous same |
| real | 3000 | fresh | OTFFT-avx2 | firstpass | 0.989 | scatter same, contiguous same |
| real | 3000 | resident | OTFFT-avx2 | firstpass | 0.988 | scatter same, contiguous same |
| real | 10080 | fresh | OTFFT-avx2 | firstpass | 0.964 | scatter unclear, contiguous same |
| real | 10080 | resident | OTFFT-avx2 | firstpass | 0.961 | scatter unclear, contiguous same |
| real | 100000 | fresh | OTFFT-avx2 | firstpass | 0.991 | scatter same, contiguous same |
| real | 100000 | resident | OTFFT-avx2 | firstpass | 0.990 | scatter same, contiguous same |
| real | 1000000 | fresh | OTFFT-avx2 | firstpass | 1.008 | scatter unclear, contiguous unclear |
| real | 1000000 | resident | OTFFT-avx2 | firstpass | 1.049 | scatter unclear, contiguous unclear |

