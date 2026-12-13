Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.06) | 0.00 (1.04) | 0.894 | 0.883 - 0.907 | 1.00 | 6 | faster |
| complex | 480 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.895 | 0.881 - 0.908 | 1.00 | 8 | faster |
| complex | 1000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.888 | 0.871 - 0.898 | 1.00 | 8 | faster |
| complex | 1000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.871 | 0.858 - 0.888 | 1.00 | 11 | faster |
| complex | 3000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.05) | 0.01 (1.05) | 0.935 | 0.917 - 0.951 | 1.00 | 11 | faster |
| complex | 3000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.06) | 0.01 (1.14) | 0.933 | 0.911 - 0.951 | 0.95 | 15 | faster |
| complex | 10080 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.03 (1.06) | 0.03 (1.06) | 0.892 | 0.875 - 0.905 | 1.00 | 10 | faster |
| complex | 10080 | resident | OTFFT-avx2 | endymm | 20/20 | 0.03 (1.06) | 0.03 (1.06) | 0.886 | 0.866 - 0.901 | 1.00 | 13 | faster |
| complex | 100000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.42 (1.14) | 0.43 (1.13) | 1.018 | 0.981 - 1.041 | 0.39 | 30 | unclear |
| complex | 100000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.26 (1.15) | 0.26 (1.15) | 1.002 | 0.987 - 1.012 | 0.52 | 6 | same |
| complex | 1000000 | fresh | OTFFT-avx2 | endymm | 20/20 | 3.07 (1.20) | 3.05 (1.19) | 0.995 | 0.991 - 1.004 | 0.62 | 2 | same |
| complex | 1000000 | resident | OTFFT-avx2 | endymm | 20/20 | 1.33 (1.36) | 1.30 (1.36) | 0.983 | 0.970 - 0.991 | 0.78 | 4 | same |
| dct | 480 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.15) | 0.00 (1.05) | 0.969 | 0.960 - 0.988 | 0.86 | 8 | same |
| dct | 480 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.974 | 0.960 - 0.991 | 0.83 | 9 | same |
| dct | 1000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.12) | 0.00 (1.05) | 0.925 | 0.910 - 0.938 | 1.00 | 8 | faster |
| dct | 1000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 0.920 | 0.908 - 0.938 | 1.00 | 9 | faster |
| dct | 3000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.04) | 0.01 (1.05) | 0.955 | 0.945 - 0.970 | 0.99 | 6 | unclear |
| dct | 3000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.05) | 0.01 (1.05) | 0.951 | 0.940 - 0.968 | 0.99 | 8 | unclear |
| dct | 10080 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.03 (1.06) | 0.03 (1.05) | 0.927 | 0.915 - 0.944 | 1.00 | 9 | faster |
| dct | 10080 | resident | OTFFT-avx2 | endymm | 20/20 | 0.03 (1.07) | 0.02 (1.06) | 0.917 | 0.906 - 0.940 | 1.00 | 11 | faster |
| dct | 100000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.33 (1.07) | 0.31 (1.07) | 0.935 | 0.927 - 0.961 | 0.98 | 11 | faster |
| dct | 100000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.31 (1.06) | 0.29 (1.08) | 0.942 | 0.926 - 0.964 | 0.97 | 13 | faster |
| dct | 1000000 | fresh | OTFFT-avx2 | endymm | 20/20 | 5.92 (1.13) | 5.92 (1.13) | 1.000 | 0.994 - 1.014 | 0.53 | 4 | same |
| dct | 1000000 | resident | OTFFT-avx2 | endymm | 20/20 | 5.16 (1.13) | 5.17 (1.11) | 1.001 | 0.961 - 1.028 | 0.56 | 38 | same |
| real | 480 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 0.959 | 0.944 - 0.976 | 1.00 | 9 | unclear |
| real | 480 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.05) | 0.00 (1.19) | 0.963 | 0.944 - 0.978 | 0.95 | 11 | unclear |
| real | 1000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.14) | 0.00 (1.05) | 0.904 | 0.887 - 0.918 | 1.00 | 10 | faster |
| real | 1000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.899 | 0.882 - 0.915 | 1.00 | 11 | faster |
| real | 3000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.05) | 0.01 (1.05) | 0.952 | 0.931 - 0.965 | 1.00 | 11 | unclear |
| real | 3000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.14) | 0.01 (1.10) | 0.947 | 0.927 - 0.958 | 0.96 | 9 | faster |
| real | 10080 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.02 (1.06) | 0.02 (1.06) | 0.911 | 0.893 - 0.925 | 1.00 | 10 | faster |
| real | 10080 | resident | OTFFT-avx2 | endymm | 20/20 | 0.02 (1.05) | 0.02 (1.06) | 0.909 | 0.889 - 0.923 | 1.00 | 12 | faster |
| real | 100000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.26 (1.06) | 0.25 (1.06) | 0.944 | 0.925 - 0.957 | 1.00 | 10 | faster |
| real | 100000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.25 (1.05) | 0.23 (1.06) | 0.937 | 0.919 - 0.956 | 1.00 | 13 | faster |
| real | 1000000 | fresh | OTFFT-avx2 | endymm | 20/20 | 2.86 (1.15) | 2.85 (1.16) | 0.999 | 0.991 - 1.006 | 0.53 | 2 | same |
| real | 1000000 | resident | OTFFT-avx2 | endymm | 20/20 | 1.52 (1.24) | 1.52 (1.21) | 1.001 | 0.948 - 1.008 | 0.48 | 31 | unclear |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.901 | 0.885 - 0.913 | 1.00 | 8 | faster |
| complex | 480 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.05) | 0.00 (1.04) | 0.902 | 0.882 - 0.918 | 1.00 | 13 | faster |
| complex | 1000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.884 | 0.868 - 0.902 | 1.00 | 13 | faster |
| complex | 1000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.874 | 0.863 - 0.895 | 1.00 | 11 | faster |
| complex | 3000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.06) | 0.01 (1.05) | 0.933 | 0.917 - 0.955 | 1.00 | 14 | faster |
| complex | 3000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.16) | 0.01 (1.05) | 0.924 | 0.910 - 0.951 | 1.00 | 16 | faster |
| complex | 10080 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.03 (1.06) | 0.03 (1.06) | 0.888 | 0.875 - 0.911 | 1.00 | 14 | faster |
| complex | 10080 | resident | OTFFT-avx2 | endymm | 20/20 | 0.03 (1.06) | 0.03 (1.06) | 0.878 | 0.866 - 0.901 | 1.00 | 13 | faster |
| complex | 100000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.42 (1.11) | 0.43 (1.11) | 1.033 | 1.013 - 1.051 | 0.23 | 12 | slower |
| complex | 100000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.26 (1.21) | 0.26 (1.16) | 1.005 | 0.989 - 1.016 | 0.45 | 6 | same |
| complex | 1000000 | fresh | OTFFT-avx2 | endymm | 20/20 | 2.97 (1.23) | 2.95 (1.21) | 0.994 | 0.986 - 1.000 | 0.70 | 2 | same |
| complex | 1000000 | resident | OTFFT-avx2 | endymm | 20/20 | 1.32 (1.36) | 1.29 (1.26) | 0.978 | 0.969 - 1.000 | 0.74 | 9 | same |
| dct | 480 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.05) | 0.00 (1.04) | 0.974 | 0.963 - 0.994 | 0.82 | 9 | same |
| dct | 480 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.977 | 0.962 - 0.995 | 0.84 | 10 | same |
| dct | 1000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.927 | 0.914 - 0.939 | 1.00 | 7 | faster |
| dct | 1000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.925 | 0.911 - 0.938 | 1.00 | 8 | faster |
| dct | 3000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.05) | 0.01 (1.05) | 0.953 | 0.946 - 0.973 | 0.99 | 7 | unclear |
| dct | 3000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.04) | 0.01 (1.05) | 0.953 | 0.940 - 0.972 | 0.99 | 9 | unclear |
| dct | 10080 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.03 (1.05) | 0.03 (1.07) | 0.924 | 0.915 - 0.938 | 1.00 | 5 | faster |
| dct | 10080 | resident | OTFFT-avx2 | endymm | 20/20 | 0.03 (1.05) | 0.02 (1.06) | 0.925 | 0.917 - 0.943 | 1.00 | 7 | faster |
| dct | 100000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.33 (1.11) | 0.31 (1.26) | 0.942 | 0.930 - 0.963 | 0.94 | 10 | faster |
| dct | 100000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.32 (1.10) | 0.30 (1.20) | 0.941 | 0.929 - 0.964 | 0.94 | 12 | faster |
| dct | 1000000 | fresh | OTFFT-avx2 | endymm | 20/20 | 5.94 (1.15) | 5.95 (1.13) | 1.002 | 0.942 - 1.007 | 0.57 | 37 | unclear |
| dct | 1000000 | resident | OTFFT-avx2 | endymm | 20/20 | 5.17 (1.13) | 5.18 (1.12) | 1.002 | 0.943 - 1.008 | 0.56 | 37 | unclear |
| real | 480 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.05) | 0.00 (1.19) | 0.960 | 0.942 - 0.974 | 0.94 | 10 | unclear |
| real | 480 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.957 | 0.934 - 0.972 | 0.99 | 13 | unclear |
| real | 1000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 0.900 | 0.879 - 0.916 | 1.00 | 15 | faster |
| real | 1000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.04) | 0.00 (1.13) | 0.893 | 0.874 - 0.909 | 0.99 | 14 | faster |
| real | 3000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.04) | 0.01 (1.05) | 0.942 | 0.924 - 0.955 | 1.00 | 10 | faster |
| real | 3000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.05) | 0.01 (1.05) | 0.940 | 0.922 - 0.957 | 1.00 | 12 | faster |
| real | 10080 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.02 (1.08) | 0.02 (1.05) | 0.903 | 0.895 - 0.920 | 1.00 | 7 | faster |
| real | 10080 | resident | OTFFT-avx2 | endymm | 20/20 | 0.02 (1.06) | 0.02 (1.06) | 0.909 | 0.889 - 0.920 | 1.00 | 10 | faster |
| real | 100000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.26 (1.10) | 0.25 (1.08) | 0.941 | 0.914 - 0.956 | 0.98 | 17 | faster |
| real | 100000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.25 (1.08) | 0.23 (1.06) | 0.931 | 0.909 - 0.949 | 1.00 | 15 | faster |
| real | 1000000 | fresh | OTFFT-avx2 | endymm | 20/20 | 2.81 (1.19) | 2.82 (1.17) | 1.003 | 0.983 - 1.023 | 0.47 | 13 | same |
| real | 1000000 | resident | OTFFT-avx2 | endymm | 20/20 | 1.53 (1.21) | 1.53 (1.22) | 0.998 | 0.982 - 1.106 | 0.55 | 116 | unclear |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | endymm | 0.898 | scatter faster, contiguous faster |
| complex | 480 | resident | OTFFT-avx2 | endymm | 0.899 | scatter faster, contiguous faster |
| complex | 1000 | fresh | OTFFT-avx2 | endymm | 0.886 | scatter faster, contiguous faster |
| complex | 1000 | resident | OTFFT-avx2 | endymm | 0.873 | scatter faster, contiguous faster |
| complex | 3000 | fresh | OTFFT-avx2 | endymm | 0.934 | scatter faster, contiguous faster |
| complex | 3000 | resident | OTFFT-avx2 | endymm | 0.928 | scatter faster, contiguous faster |
| complex | 10080 | fresh | OTFFT-avx2 | endymm | 0.890 | scatter faster, contiguous faster |
| complex | 10080 | resident | OTFFT-avx2 | endymm | 0.882 | scatter faster, contiguous faster |
| complex | 100000 | fresh | OTFFT-avx2 | endymm | 1.026 | scatter unclear, contiguous slower |
| complex | 100000 | resident | OTFFT-avx2 | endymm | 1.004 | scatter same, contiguous same |
| complex | 1000000 | fresh | OTFFT-avx2 | endymm | 0.995 | scatter same, contiguous same |
| complex | 1000000 | resident | OTFFT-avx2 | endymm | 0.980 | scatter same, contiguous same |
| dct | 480 | fresh | OTFFT-avx2 | endymm | 0.972 | scatter same, contiguous same |
| dct | 480 | resident | OTFFT-avx2 | endymm | 0.976 | scatter same, contiguous same |
| dct | 1000 | fresh | OTFFT-avx2 | endymm | 0.926 | scatter faster, contiguous faster |
| dct | 1000 | resident | OTFFT-avx2 | endymm | 0.922 | scatter faster, contiguous faster |
| dct | 3000 | fresh | OTFFT-avx2 | endymm | 0.954 | scatter unclear, contiguous unclear |
| dct | 3000 | resident | OTFFT-avx2 | endymm | 0.952 | scatter unclear, contiguous unclear |
| dct | 10080 | fresh | OTFFT-avx2 | endymm | 0.926 | scatter faster, contiguous faster |
| dct | 10080 | resident | OTFFT-avx2 | endymm | 0.921 | scatter faster, contiguous faster |
| dct | 100000 | fresh | OTFFT-avx2 | endymm | 0.939 | scatter faster, contiguous faster |
| dct | 100000 | resident | OTFFT-avx2 | endymm | 0.942 | scatter faster, contiguous faster |
| dct | 1000000 | fresh | OTFFT-avx2 | endymm | 1.001 | scatter same, contiguous unclear |
| dct | 1000000 | resident | OTFFT-avx2 | endymm | 1.002 | scatter same, contiguous unclear |
| real | 480 | fresh | OTFFT-avx2 | endymm | 0.960 | scatter unclear, contiguous unclear |
| real | 480 | resident | OTFFT-avx2 | endymm | 0.960 | scatter unclear, contiguous unclear |
| real | 1000 | fresh | OTFFT-avx2 | endymm | 0.902 | scatter faster, contiguous faster |
| real | 1000 | resident | OTFFT-avx2 | endymm | 0.896 | scatter faster, contiguous faster |
| real | 3000 | fresh | OTFFT-avx2 | endymm | 0.947 | scatter unclear, contiguous faster |
| real | 3000 | resident | OTFFT-avx2 | endymm | 0.943 | scatter faster, contiguous faster |
| real | 10080 | fresh | OTFFT-avx2 | endymm | 0.907 | scatter faster, contiguous faster |
| real | 10080 | resident | OTFFT-avx2 | endymm | 0.909 | scatter faster, contiguous faster |
| real | 100000 | fresh | OTFFT-avx2 | endymm | 0.943 | scatter faster, contiguous faster |
| real | 100000 | resident | OTFFT-avx2 | endymm | 0.934 | scatter faster, contiguous faster |
| real | 1000000 | fresh | OTFFT-avx2 | endymm | 1.001 | scatter same, contiguous same |
| real | 1000000 | resident | OTFFT-avx2 | endymm | 1.000 | scatter unclear, contiguous unclear |

