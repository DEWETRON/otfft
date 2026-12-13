Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.945 | 0.933 - 0.969 | 0.98 | 12 | faster |
| complex | 480 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.938 | 0.930 - 0.967 | 0.98 | 13 | faster |
| complex | 1000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 0.930 | 0.918 - 0.945 | 1.00 | 7 | faster |
| complex | 1000 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.04) | 0.00 (1.06) | 0.924 | 0.908 - 0.939 | 1.00 | 10 | faster |
| complex | 3000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.01 (1.04) | 0.01 (1.06) | 0.921 | 0.900 - 0.937 | 1.00 | 14 | faster |
| complex | 3000 | resident | OTFFT-avx2 | tw | 20/20 | 0.01 (1.05) | 0.01 (1.06) | 0.915 | 0.898 - 0.931 | 1.00 | 11 | faster |
| complex | 10080 | fresh | OTFFT-avx2 | tw | 20/20 | 0.03 (1.05) | 0.03 (1.06) | 0.931 | 0.917 - 0.952 | 1.00 | 12 | faster |
| complex | 10080 | resident | OTFFT-avx2 | tw | 20/20 | 0.03 (1.08) | 0.02 (1.07) | 0.925 | 0.912 - 0.940 | 1.00 | 8 | faster |
| complex | 100000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.42 (1.12) | 0.42 (1.11) | 0.994 | 0.966 - 1.013 | 0.57 | 19 | same |
| complex | 100000 | resident | OTFFT-avx2 | tw | 20/20 | 0.26 (1.17) | 0.26 (1.20) | 0.997 | 0.983 - 1.013 | 0.53 | 8 | same |
| complex | 1000000 | fresh | OTFFT-avx2 | tw | 20/20 | 3.03 (1.20) | 3.04 (1.20) | 1.003 | 0.999 - 1.050 | 0.36 | 21 | unclear |
| complex | 1000000 | resident | OTFFT-avx2 | tw | 20/20 | 1.29 (1.31) | 1.28 (1.33) | 0.990 | 0.985 - 1.005 | 0.57 | 4 | same |
| dct | 480 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.961 | 0.951 - 0.979 | 0.95 | 7 | same |
| dct | 480 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.05) | 0.00 (1.04) | 0.970 | 0.960 - 0.991 | 0.87 | 9 | same |
| dct | 1000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.04) | 0.00 (1.11) | 0.964 | 0.954 - 0.982 | 0.92 | 7 | same |
| dct | 1000 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 0.960 | 0.950 - 0.984 | 0.94 | 11 | unclear |
| dct | 3000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.01 (1.12) | 0.01 (1.07) | 0.949 | 0.938 - 0.972 | 0.97 | 11 | faster |
| dct | 3000 | resident | OTFFT-avx2 | tw | 20/20 | 0.01 (1.10) | 0.01 (1.06) | 0.947 | 0.931 - 0.981 | 0.99 | 22 | faster |
| dct | 10080 | fresh | OTFFT-avx2 | tw | 20/20 | 0.02 (1.06) | 0.02 (1.08) | 0.956 | 0.938 - 0.980 | 0.96 | 17 | unclear |
| dct | 10080 | resident | OTFFT-avx2 | tw | 20/20 | 0.02 (1.06) | 0.02 (1.09) | 0.949 | 0.933 - 0.981 | 0.94 | 22 | faster |
| dct | 100000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.30 (1.04) | 0.28 (1.10) | 0.943 | 0.932 - 0.955 | 0.96 | 6 | faster |
| dct | 100000 | resident | OTFFT-avx2 | tw | 20/20 | 0.28 (1.08) | 0.27 (1.11) | 0.942 | 0.927 - 0.966 | 0.97 | 15 | faster |
| dct | 1000000 | fresh | OTFFT-avx2 | tw | 20/20 | 5.90 (1.12) | 6.03 (1.14) | 1.021 | 0.998 - 1.052 | 0.35 | 24 | unclear |
| dct | 1000000 | resident | OTFFT-avx2 | tw | 20/20 | 5.15 (1.11) | 5.17 (1.13) | 1.003 | 0.998 - 1.053 | 0.40 | 24 | unclear |
| real | 480 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.05) | 0.00 (1.04) | 0.944 | 0.932 - 0.958 | 1.00 | 7 | faster |
| real | 480 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.961 | 0.945 - 0.981 | 0.93 | 12 | unclear |
| real | 1000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.14) | 0.00 (1.06) | 0.944 | 0.936 - 0.962 | 0.96 | 7 | faster |
| real | 1000 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.942 | 0.934 - 0.965 | 0.98 | 9 | faster |
| real | 3000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.938 | 0.929 - 0.954 | 1.00 | 6 | faster |
| real | 3000 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.929 | 0.920 - 0.947 | 1.00 | 8 | faster |
| real | 10080 | fresh | OTFFT-avx2 | tw | 20/20 | 0.02 (1.05) | 0.02 (1.05) | 0.946 | 0.937 - 0.954 | 1.00 | 3 | faster |
| real | 10080 | resident | OTFFT-avx2 | tw | 20/20 | 0.02 (1.05) | 0.02 (1.05) | 0.936 | 0.929 - 0.953 | 1.00 | 6 | faster |
| real | 100000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.24 (1.07) | 0.22 (1.05) | 0.935 | 0.922 - 0.952 | 1.00 | 9 | faster |
| real | 100000 | resident | OTFFT-avx2 | tw | 20/20 | 0.22 (1.08) | 0.21 (1.06) | 0.929 | 0.917 - 0.947 | 1.00 | 9 | faster |
| real | 1000000 | fresh | OTFFT-avx2 | tw | 20/20 | 2.82 (1.15) | 2.84 (1.18) | 1.005 | 0.994 - 1.035 | 0.40 | 14 | unclear |
| real | 1000000 | resident | OTFFT-avx2 | tw | 20/20 | 1.51 (1.22) | 1.52 (1.22) | 1.006 | 0.997 - 1.121 | 0.38 | 115 | unclear |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 0.959 | 0.950 - 0.973 | 1.00 | 5 | same |
| complex | 480 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.959 | 0.946 - 0.971 | 1.00 | 6 | unclear |
| complex | 1000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.948 | 0.934 - 0.960 | 1.00 | 7 | faster |
| complex | 1000 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.940 | 0.930 - 0.956 | 1.00 | 7 | faster |
| complex | 3000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.01 (1.05) | 0.01 (1.07) | 0.931 | 0.920 - 0.946 | 1.00 | 7 | faster |
| complex | 3000 | resident | OTFFT-avx2 | tw | 20/20 | 0.01 (1.14) | 0.01 (1.07) | 0.923 | 0.911 - 0.940 | 1.00 | 9 | faster |
| complex | 10080 | fresh | OTFFT-avx2 | tw | 20/20 | 0.03 (1.08) | 0.03 (1.07) | 0.938 | 0.927 - 0.957 | 0.99 | 9 | faster |
| complex | 10080 | resident | OTFFT-avx2 | tw | 20/20 | 0.03 (1.08) | 0.02 (1.06) | 0.928 | 0.913 - 0.946 | 1.00 | 11 | faster |
| complex | 100000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.42 (1.11) | 0.42 (1.07) | 0.992 | 0.980 - 1.011 | 0.53 | 9 | same |
| complex | 100000 | resident | OTFFT-avx2 | tw | 20/20 | 0.25 (1.15) | 0.26 (1.14) | 1.005 | 0.986 - 1.020 | 0.44 | 10 | same |
| complex | 1000000 | fresh | OTFFT-avx2 | tw | 20/20 | 2.93 (1.23) | 2.93 (1.18) | 1.001 | 0.995 - 1.007 | 0.50 | 2 | same |
| complex | 1000000 | resident | OTFFT-avx2 | tw | 20/20 | 1.28 (1.31) | 1.27 (1.29) | 0.991 | 0.987 - 1.002 | 0.59 | 2 | same |
| dct | 480 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.968 | 0.958 - 0.981 | 0.97 | 5 | same |
| dct | 480 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.981 | 0.972 - 0.998 | 0.80 | 6 | same |
| dct | 1000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 0.974 | 0.965 - 0.985 | 0.97 | 4 | same |
| dct | 1000 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 0.970 | 0.956 - 0.984 | 0.96 | 7 | same |
| dct | 3000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.01 (1.04) | 0.01 (1.04) | 0.958 | 0.949 - 0.969 | 1.00 | 4 | unclear |
| dct | 3000 | resident | OTFFT-avx2 | tw | 20/20 | 0.01 (1.04) | 0.01 (1.05) | 0.956 | 0.945 - 0.964 | 1.00 | 4 | unclear |
| dct | 10080 | fresh | OTFFT-avx2 | tw | 20/20 | 0.02 (1.04) | 0.02 (1.12) | 0.965 | 0.953 - 0.978 | 0.87 | 6 | same |
| dct | 10080 | resident | OTFFT-avx2 | tw | 20/20 | 0.02 (1.07) | 0.02 (1.13) | 0.965 | 0.952 - 0.979 | 0.86 | 7 | same |
| dct | 100000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.30 (1.14) | 0.28 (1.24) | 0.946 | 0.933 - 0.960 | 0.88 | 7 | faster |
| dct | 100000 | resident | OTFFT-avx2 | tw | 20/20 | 0.28 (1.12) | 0.27 (1.20) | 0.946 | 0.932 - 0.961 | 0.87 | 8 | faster |
| dct | 1000000 | fresh | OTFFT-avx2 | tw | 20/20 | 5.94 (1.13) | 5.94 (1.14) | 1.000 | 0.966 - 1.038 | 0.46 | 43 | unclear |
| dct | 1000000 | resident | OTFFT-avx2 | tw | 20/20 | 5.15 (1.13) | 5.16 (1.12) | 1.001 | 0.963 - 1.037 | 0.44 | 45 | unclear |
| real | 480 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 0.949 | 0.941 - 0.960 | 1.00 | 4 | faster |
| real | 480 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.971 | 0.963 - 0.986 | 0.92 | 5 | same |
| real | 1000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.959 | 0.941 - 0.972 | 0.97 | 9 | unclear |
| real | 1000 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 0.950 | 0.939 - 0.967 | 0.99 | 8 | faster |
| real | 3000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 0.942 | 0.936 - 0.952 | 1.00 | 3 | faster |
| real | 3000 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.940 | 0.929 - 0.944 | 1.00 | 3 | faster |
| real | 10080 | fresh | OTFFT-avx2 | tw | 20/20 | 0.02 (1.10) | 0.02 (1.08) | 0.948 | 0.935 - 0.958 | 0.98 | 6 | faster |
| real | 10080 | resident | OTFFT-avx2 | tw | 20/20 | 0.02 (1.10) | 0.01 (1.07) | 0.945 | 0.930 - 0.956 | 0.99 | 6 | faster |
| real | 100000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.23 (1.13) | 0.22 (1.12) | 0.948 | 0.933 - 0.955 | 0.95 | 5 | faster |
| real | 100000 | resident | OTFFT-avx2 | tw | 20/20 | 0.22 (1.08) | 0.21 (1.09) | 0.937 | 0.920 - 0.952 | 0.97 | 10 | faster |
| real | 1000000 | fresh | OTFFT-avx2 | tw | 20/20 | 2.82 (1.21) | 2.82 (1.17) | 1.001 | 0.967 - 1.025 | 0.54 | 29 | same |
| real | 1000000 | resident | OTFFT-avx2 | tw | 20/20 | 1.51 (1.31) | 1.53 (1.24) | 1.012 | 0.935 - 1.124 | 0.43 | 279 | unclear |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | tw | 0.952 | scatter faster, contiguous same |
| complex | 480 | resident | OTFFT-avx2 | tw | 0.948 | scatter faster, contiguous unclear |
| complex | 1000 | fresh | OTFFT-avx2 | tw | 0.939 | scatter faster, contiguous faster |
| complex | 1000 | resident | OTFFT-avx2 | tw | 0.932 | scatter faster, contiguous faster |
| complex | 3000 | fresh | OTFFT-avx2 | tw | 0.926 | scatter faster, contiguous faster |
| complex | 3000 | resident | OTFFT-avx2 | tw | 0.919 | scatter faster, contiguous faster |
| complex | 10080 | fresh | OTFFT-avx2 | tw | 0.935 | scatter faster, contiguous faster |
| complex | 10080 | resident | OTFFT-avx2 | tw | 0.927 | scatter faster, contiguous faster |
| complex | 100000 | fresh | OTFFT-avx2 | tw | 0.993 | scatter same, contiguous same |
| complex | 100000 | resident | OTFFT-avx2 | tw | 1.001 | scatter same, contiguous same |
| complex | 1000000 | fresh | OTFFT-avx2 | tw | 1.002 | scatter unclear, contiguous same |
| complex | 1000000 | resident | OTFFT-avx2 | tw | 0.991 | scatter same, contiguous same |
| dct | 480 | fresh | OTFFT-avx2 | tw | 0.964 | scatter same, contiguous same |
| dct | 480 | resident | OTFFT-avx2 | tw | 0.976 | scatter same, contiguous same |
| dct | 1000 | fresh | OTFFT-avx2 | tw | 0.969 | scatter same, contiguous same |
| dct | 1000 | resident | OTFFT-avx2 | tw | 0.965 | scatter unclear, contiguous same |
| dct | 3000 | fresh | OTFFT-avx2 | tw | 0.954 | scatter faster, contiguous unclear |
| dct | 3000 | resident | OTFFT-avx2 | tw | 0.952 | scatter faster, contiguous unclear |
| dct | 10080 | fresh | OTFFT-avx2 | tw | 0.960 | scatter unclear, contiguous same |
| dct | 10080 | resident | OTFFT-avx2 | tw | 0.957 | scatter faster, contiguous same |
| dct | 100000 | fresh | OTFFT-avx2 | tw | 0.944 | scatter faster, contiguous faster |
| dct | 100000 | resident | OTFFT-avx2 | tw | 0.944 | scatter faster, contiguous faster |
| dct | 1000000 | fresh | OTFFT-avx2 | tw | 1.010 | scatter unclear, contiguous unclear |
| dct | 1000000 | resident | OTFFT-avx2 | tw | 1.002 | scatter unclear, contiguous unclear |
| real | 480 | fresh | OTFFT-avx2 | tw | 0.947 | scatter faster, contiguous faster |
| real | 480 | resident | OTFFT-avx2 | tw | 0.966 | scatter unclear, contiguous same |
| real | 1000 | fresh | OTFFT-avx2 | tw | 0.952 | scatter faster, contiguous unclear |
| real | 1000 | resident | OTFFT-avx2 | tw | 0.946 | scatter faster, contiguous faster |
| real | 3000 | fresh | OTFFT-avx2 | tw | 0.940 | scatter faster, contiguous faster |
| real | 3000 | resident | OTFFT-avx2 | tw | 0.935 | scatter faster, contiguous faster |
| real | 10080 | fresh | OTFFT-avx2 | tw | 0.947 | scatter faster, contiguous faster |
| real | 10080 | resident | OTFFT-avx2 | tw | 0.941 | scatter faster, contiguous faster |
| real | 100000 | fresh | OTFFT-avx2 | tw | 0.941 | scatter faster, contiguous faster |
| real | 100000 | resident | OTFFT-avx2 | tw | 0.933 | scatter faster, contiguous faster |
| real | 1000000 | fresh | OTFFT-avx2 | tw | 1.003 | scatter unclear, contiguous same |
| real | 1000000 | resident | OTFFT-avx2 | tw | 1.009 | scatter unclear, contiguous unclear |

