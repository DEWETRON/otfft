Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.896 | 0.891 - 0.900 | 1.00 | 2 | faster |
| complex | 480 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.01) | 0.00 (1.02) | 0.882 | 0.877 - 0.886 | 1.00 | 2 | faster |
| complex | 1000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.927 | 0.920 - 0.931 | 1.00 | 2 | faster |
| complex | 1000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.920 | 0.916 - 0.925 | 1.00 | 2 | faster |
| complex | 3000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.01) | 0.01 (1.02) | 0.937 | 0.932 - 0.942 | 1.00 | 2 | faster |
| complex | 3000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.01) | 0.01 (1.02) | 0.935 | 0.932 - 0.938 | 1.00 | 2 | faster |
| complex | 10080 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.03 (1.02) | 0.03 (1.05) | 0.961 | 0.958 - 0.965 | 0.98 | 2 | same |
| complex | 10080 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.03 (1.02) | 0.03 (1.04) | 0.947 | 0.944 - 0.954 | 1.00 | 2 | faster |
| complex | 100000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.38 (1.05) | 0.37 (1.02) | 0.977 | 0.972 - 0.983 | 0.99 | 2 | same |
| complex | 100000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.35 (1.05) | 0.34 (1.06) | 0.974 | 0.970 - 0.979 | 0.92 | 2 | same |
| complex | 1000000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 12.08 (1.05) | 11.61 (1.02) | 0.961 | 0.953 - 0.966 | 0.99 | 2 | same |
| complex | 1000000 | resident | OTFFT-avx2 | firstpass | 20/20 | 11.33 (1.04) | 10.82 (1.02) | 0.955 | 0.951 - 0.960 | 1.00 | 2 | same |
| dct | 480 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.964 | 0.961 - 0.968 | 1.00 | 2 | same |
| dct | 480 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.961 | 0.956 - 0.965 | 1.00 | 2 | same |
| dct | 1000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.983 | 0.977 - 0.986 | 1.00 | 2 | same |
| dct | 1000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.981 | 0.976 - 0.986 | 0.98 | 2 | same |
| dct | 3000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.01) | 0.01 (1.02) | 0.991 | 0.986 - 0.995 | 0.84 | 2 | same |
| dct | 3000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.01) | 0.01 (1.03) | 0.991 | 0.988 - 0.996 | 0.79 | 2 | same |
| dct | 10080 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.03 (1.03) | 0.02 (1.02) | 0.974 | 0.969 - 0.979 | 1.00 | 2 | same |
| dct | 10080 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.02 (1.02) | 0.02 (1.04) | 0.975 | 0.970 - 0.977 | 0.96 | 2 | same |
| dct | 100000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.30 (1.05) | 0.30 (1.06) | 0.988 | 0.984 - 0.992 | 0.93 | 2 | same |
| dct | 100000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.29 (1.07) | 0.28 (1.05) | 0.989 | 0.985 - 0.995 | 0.91 | 2 | same |
| dct | 1000000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 9.10 (1.04) | 9.11 (1.05) | 1.001 | 0.994 - 1.005 | 0.55 | 2 | same |
| dct | 1000000 | resident | OTFFT-avx2 | firstpass | 20/20 | 8.39 (1.04) | 8.37 (1.05) | 0.998 | 0.990 - 1.006 | 0.59 | 2 | same |
| real | 480 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.955 | 0.951 - 0.958 | 1.00 | 2 | same |
| real | 480 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.953 | 0.947 - 0.957 | 1.00 | 2 | unclear |
| real | 1000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.970 | 0.966 - 0.976 | 1.00 | 2 | same |
| real | 1000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.965 | 0.961 - 0.969 | 1.00 | 2 | same |
| real | 3000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.981 | 0.978 - 0.984 | 1.00 | 2 | same |
| real | 3000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.01) | 0.980 | 0.977 - 0.982 | 1.00 | 2 | same |
| real | 10080 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.02 (1.02) | 0.02 (1.03) | 0.958 | 0.953 - 0.962 | 1.00 | 2 | same |
| real | 10080 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.02 (1.01) | 0.02 (1.02) | 0.956 | 0.952 - 0.961 | 1.00 | 2 | same |
| real | 100000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.24 (1.06) | 0.24 (1.04) | 0.982 | 0.979 - 0.988 | 0.94 | 2 | same |
| real | 100000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.23 (1.06) | 0.22 (1.06) | 0.980 | 0.978 - 0.985 | 0.91 | 2 | same |
| real | 1000000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 6.71 (1.04) | 6.69 (1.04) | 0.996 | 0.988 - 1.004 | 0.63 | 3 | same |
| real | 1000000 | resident | OTFFT-avx2 | firstpass | 20/20 | 5.39 (1.05) | 5.33 (1.08) | 0.990 | 0.982 - 1.004 | 0.64 | 4 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.899 | 0.896 - 0.902 | 1.00 | 2 | faster |
| complex | 480 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.890 | 0.884 - 0.893 | 1.00 | 2 | faster |
| complex | 1000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.932 | 0.927 - 0.936 | 1.00 | 2 | faster |
| complex | 1000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.927 | 0.921 - 0.931 | 1.00 | 2 | faster |
| complex | 3000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.01) | 0.01 (1.01) | 0.938 | 0.933 - 0.940 | 1.00 | 2 | faster |
| complex | 3000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.01) | 0.01 (1.02) | 0.941 | 0.936 - 0.945 | 1.00 | 2 | faster |
| complex | 10080 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.03 (1.02) | 0.03 (1.06) | 0.961 | 0.956 - 0.966 | 0.95 | 2 | same |
| complex | 10080 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.03 (1.02) | 0.03 (1.03) | 0.950 | 0.945 - 0.956 | 1.00 | 2 | faster |
| complex | 100000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.38 (1.06) | 0.37 (1.04) | 0.983 | 0.977 - 0.985 | 0.96 | 2 | same |
| complex | 100000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.35 (1.06) | 0.34 (1.06) | 0.978 | 0.974 - 0.983 | 0.86 | 2 | same |
| complex | 1000000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 11.71 (1.05) | 11.14 (1.03) | 0.951 | 0.942 - 0.961 | 1.00 | 3 | unclear |
| complex | 1000000 | resident | OTFFT-avx2 | firstpass | 20/20 | 10.68 (1.03) | 10.15 (1.04) | 0.950 | 0.940 - 0.958 | 1.00 | 3 | unclear |
| dct | 480 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.967 | 0.963 - 0.969 | 1.00 | 2 | same |
| dct | 480 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.961 | 0.957 - 0.965 | 1.00 | 2 | same |
| dct | 1000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.985 | 0.980 - 0.989 | 0.97 | 2 | same |
| dct | 1000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.986 | 0.981 - 0.989 | 0.97 | 2 | same |
| dct | 3000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.992 | 0.988 - 0.996 | 0.91 | 2 | same |
| dct | 3000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.991 | 0.988 - 0.994 | 0.94 | 2 | same |
| dct | 10080 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.03 (1.02) | 0.02 (1.02) | 0.972 | 0.968 - 0.978 | 1.00 | 2 | same |
| dct | 10080 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.02 (1.01) | 0.02 (1.02) | 0.973 | 0.970 - 0.978 | 1.00 | 2 | same |
| dct | 100000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.30 (1.05) | 0.30 (1.01) | 0.989 | 0.984 - 0.993 | 0.95 | 2 | same |
| dct | 100000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.29 (1.05) | 0.28 (1.04) | 0.989 | 0.985 - 0.994 | 0.91 | 2 | same |
| dct | 1000000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 9.17 (1.19) | 9.11 (1.13) | 0.993 | 0.967 - 1.024 | 0.59 | 28 | same |
| dct | 1000000 | resident | OTFFT-avx2 | firstpass | 20/20 | 8.46 (1.20) | 8.37 (1.15) | 0.989 | 0.972 - 1.026 | 0.60 | 24 | same |
| real | 480 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.954 | 0.950 - 0.958 | 1.00 | 2 | unclear |
| real | 480 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.951 | 0.946 - 0.956 | 1.00 | 2 | unclear |
| real | 1000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.977 | 0.973 - 0.980 | 1.00 | 2 | same |
| real | 1000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.01) | 0.966 | 0.962 - 0.971 | 1.00 | 2 | same |
| real | 3000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.01 (1.03) | 0.01 (1.02) | 0.986 | 0.977 - 0.990 | 1.00 | 2 | same |
| real | 3000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.978 | 0.975 - 0.985 | 1.00 | 2 | same |
| real | 10080 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.02 (1.02) | 0.02 (1.02) | 0.964 | 0.958 - 0.968 | 1.00 | 2 | same |
| real | 10080 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.02 (1.02) | 0.02 (1.02) | 0.958 | 0.951 - 0.963 | 1.00 | 2 | same |
| real | 100000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 0.24 (1.04) | 0.24 (1.02) | 0.984 | 0.979 - 0.988 | 1.00 | 2 | same |
| real | 100000 | resident | OTFFT-avx2 | firstpass | 20/20 | 0.23 (1.04) | 0.22 (1.01) | 0.985 | 0.980 - 0.990 | 0.98 | 2 | same |
| real | 1000000 | fresh | OTFFT-avx2 | firstpass | 20/20 | 6.25 (1.03) | 6.24 (1.05) | 0.999 | 0.994 - 1.003 | 0.51 | 2 | same |
| real | 1000000 | resident | OTFFT-avx2 | firstpass | 20/20 | 4.85 (1.05) | 4.80 (1.06) | 0.989 | 0.983 - 0.994 | 0.79 | 2 | same |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | firstpass | 0.898 | scatter faster, contiguous faster |
| complex | 480 | resident | OTFFT-avx2 | firstpass | 0.886 | scatter faster, contiguous faster |
| complex | 1000 | fresh | OTFFT-avx2 | firstpass | 0.929 | scatter faster, contiguous faster |
| complex | 1000 | resident | OTFFT-avx2 | firstpass | 0.924 | scatter faster, contiguous faster |
| complex | 3000 | fresh | OTFFT-avx2 | firstpass | 0.937 | scatter faster, contiguous faster |
| complex | 3000 | resident | OTFFT-avx2 | firstpass | 0.938 | scatter faster, contiguous faster |
| complex | 10080 | fresh | OTFFT-avx2 | firstpass | 0.961 | scatter same, contiguous same |
| complex | 10080 | resident | OTFFT-avx2 | firstpass | 0.949 | scatter faster, contiguous faster |
| complex | 100000 | fresh | OTFFT-avx2 | firstpass | 0.980 | scatter same, contiguous same |
| complex | 100000 | resident | OTFFT-avx2 | firstpass | 0.976 | scatter same, contiguous same |
| complex | 1000000 | fresh | OTFFT-avx2 | firstpass | 0.956 | scatter same, contiguous unclear |
| complex | 1000000 | resident | OTFFT-avx2 | firstpass | 0.953 | scatter same, contiguous unclear |
| dct | 480 | fresh | OTFFT-avx2 | firstpass | 0.965 | scatter same, contiguous same |
| dct | 480 | resident | OTFFT-avx2 | firstpass | 0.961 | scatter same, contiguous same |
| dct | 1000 | fresh | OTFFT-avx2 | firstpass | 0.984 | scatter same, contiguous same |
| dct | 1000 | resident | OTFFT-avx2 | firstpass | 0.984 | scatter same, contiguous same |
| dct | 3000 | fresh | OTFFT-avx2 | firstpass | 0.991 | scatter same, contiguous same |
| dct | 3000 | resident | OTFFT-avx2 | firstpass | 0.991 | scatter same, contiguous same |
| dct | 10080 | fresh | OTFFT-avx2 | firstpass | 0.973 | scatter same, contiguous same |
| dct | 10080 | resident | OTFFT-avx2 | firstpass | 0.974 | scatter same, contiguous same |
| dct | 100000 | fresh | OTFFT-avx2 | firstpass | 0.989 | scatter same, contiguous same |
| dct | 100000 | resident | OTFFT-avx2 | firstpass | 0.989 | scatter same, contiguous same |
| dct | 1000000 | fresh | OTFFT-avx2 | firstpass | 0.997 | scatter same, contiguous same |
| dct | 1000000 | resident | OTFFT-avx2 | firstpass | 0.994 | scatter same, contiguous same |
| real | 480 | fresh | OTFFT-avx2 | firstpass | 0.955 | scatter same, contiguous unclear |
| real | 480 | resident | OTFFT-avx2 | firstpass | 0.952 | scatter unclear, contiguous unclear |
| real | 1000 | fresh | OTFFT-avx2 | firstpass | 0.973 | scatter same, contiguous same |
| real | 1000 | resident | OTFFT-avx2 | firstpass | 0.966 | scatter same, contiguous same |
| real | 3000 | fresh | OTFFT-avx2 | firstpass | 0.983 | scatter same, contiguous same |
| real | 3000 | resident | OTFFT-avx2 | firstpass | 0.979 | scatter same, contiguous same |
| real | 10080 | fresh | OTFFT-avx2 | firstpass | 0.961 | scatter same, contiguous same |
| real | 10080 | resident | OTFFT-avx2 | firstpass | 0.957 | scatter same, contiguous same |
| real | 100000 | fresh | OTFFT-avx2 | firstpass | 0.983 | scatter same, contiguous same |
| real | 100000 | resident | OTFFT-avx2 | firstpass | 0.983 | scatter same, contiguous same |
| real | 1000000 | fresh | OTFFT-avx2 | firstpass | 0.998 | scatter same, contiguous same |
| real | 1000000 | resident | OTFFT-avx2 | firstpass | 0.990 | scatter same, contiguous same |

