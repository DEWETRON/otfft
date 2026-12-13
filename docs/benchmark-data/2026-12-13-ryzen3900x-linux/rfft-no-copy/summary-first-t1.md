Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 1.000 | 0.992 - 1.008 | 0.51 | 2 | same |
| dct | 2 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.09) | 0.00 (1.07) | 0.991 | 0.978 - 1.018 | 0.52 | 14 | same |
| dct | 2 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.14) | 0.00 (1.16) | 1.083 | 1.076 - 1.095 | 0.06 | 3 | slower |
| dct | 2 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 1.002 | 0.989 - 1.009 | 0.52 | 4 | same |
| dct | 4 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.14) | 0.00 (1.27) | 0.984 | 0.976 - 0.988 | 0.84 | 2 | same |
| dct | 4 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.06) | 0.999 | 0.992 - 1.007 | 0.50 | 2 | same |
| dct | 4 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.16) | 0.00 (1.02) | 1.006 | 0.998 - 1.012 | 0.31 | 2 | same |
| dct | 4 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 0.994 | 0.988 - 1.002 | 0.63 | 2 | same |
| dct | 8 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.858 | 0.853 - 0.863 | 1.00 | 2 | faster |
| dct | 8 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.003 | 0.997 - 1.008 | 0.39 | 2 | same |
| dct | 8 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.15) | 0.00 (1.06) | 1.039 | 1.030 - 1.049 | 0.05 | 3 | slower |
| dct | 8 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 1.001 | 0.994 - 1.007 | 0.50 | 2 | same |
| dct | 16 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.021 | 1.016 - 1.028 | 0.00 | 2 | same |
| dct | 16 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 0.991 | 0.987 - 0.997 | 0.77 | 2 | same |
| dct | 16 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.08) | 0.00 (1.03) | 1.213 | 1.205 - 1.221 | 0.00 | 2 | slower |
| dct | 16 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.997 | 0.992 - 1.004 | 0.56 | 2 | same |
| dct | 32 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.950 | 0.942 - 0.954 | 1.00 | 2 | faster |
| dct | 32 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.999 | 0.992 - 1.005 | 0.55 | 2 | same |
| dct | 32 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.03) | 0.937 | 0.931 - 0.942 | 1.00 | 2 | faster |
| dct | 32 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.997 | 0.991 - 1.006 | 0.58 | 2 | same |
| dct | 64 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 0.967 | 0.958 - 0.974 | 1.00 | 3 | same |
| dct | 64 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 0.999 | 0.993 - 1.007 | 0.51 | 2 | same |
| dct | 64 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 0.999 | 0.997 - 1.011 | 0.42 | 2 | same |
| dct | 64 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.03) | 0.996 | 0.992 - 1.002 | 0.63 | 2 | same |
| dct | 128 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.910 | 0.903 - 0.913 | 1.00 | 2 | faster |
| dct | 128 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.998 | 0.993 - 1.005 | 0.57 | 2 | same |
| dct | 128 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.944 | 0.939 - 0.946 | 1.00 | 2 | faster |
| dct | 128 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.997 | 0.992 - 1.004 | 0.59 | 2 | same |
| dct | 256 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.954 | 0.949 - 0.958 | 1.00 | 2 | unclear |
| dct | 256 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 1.000 | 0.993 - 1.006 | 0.52 | 2 | same |
| dct | 256 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.945 | 0.941 - 0.950 | 1.00 | 2 | faster |
| dct | 256 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.000 | 0.994 - 1.003 | 0.55 | 2 | same |
| dct | 480 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.962 | 0.958 - 0.967 | 1.00 | 2 | same |
| dct | 480 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.999 | 0.994 - 1.002 | 0.63 | 2 | same |
| dct | 480 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 0.967 | 0.961 - 0.974 | 1.00 | 2 | same |
| dct | 480 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.000 | 0.993 - 1.005 | 0.56 | 2 | same |
| dct | 512 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.963 | 0.958 - 0.969 | 1.00 | 2 | same |
| dct | 512 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.997 | 0.994 - 1.005 | 0.57 | 2 | same |
| dct | 512 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.960 | 0.956 - 0.965 | 1.00 | 2 | same |
| dct | 512 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.997 | 0.992 - 1.002 | 0.59 | 2 | same |
| dct | 1000 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.969 | 0.964 - 0.974 | 1.00 | 2 | same |
| dct | 1000 | fresh | PocketFFT | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.997 | 0.996 - 1.001 | 0.60 | 2 | same |
| dct | 1000 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.973 | 0.965 - 0.980 | 1.00 | 2 | same |
| dct | 1000 | resident | PocketFFT | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.996 | 0.993 - 1.005 | 0.54 | 2 | same |
| dct | 1024 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.965 | 0.962 - 0.971 | 1.00 | 2 | same |
| dct | 1024 | fresh | PocketFFT | nocopy | 20/20 | 0.01 (1.03) | 0.01 (1.02) | 0.997 | 0.991 - 1.002 | 0.65 | 2 | same |
| dct | 1024 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.01) | 0.00 (1.02) | 0.965 | 0.960 - 0.970 | 1.00 | 2 | same |
| dct | 1024 | resident | PocketFFT | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.998 | 0.993 - 1.003 | 0.59 | 2 | same |
| dct | 2048 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.979 | 0.975 - 0.983 | 0.98 | 2 | same |
| dct | 2048 | fresh | PocketFFT | nocopy | 20/20 | 0.01 (1.03) | 0.01 (1.03) | 0.998 | 0.994 - 1.003 | 0.57 | 2 | same |
| dct | 2048 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.973 | 0.970 - 0.979 | 1.00 | 2 | same |
| dct | 2048 | resident | PocketFFT | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.03) | 0.996 | 0.990 - 1.001 | 0.61 | 2 | same |
| dct | 3000 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.05) | 0.01 (1.02) | 0.950 | 0.944 - 0.955 | 1.00 | 2 | faster |
| dct | 3000 | fresh | PocketFFT | nocopy | 20/20 | 0.02 (1.01) | 0.02 (1.02) | 1.002 | 0.997 - 1.005 | 0.47 | 2 | same |
| dct | 3000 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.03) | 0.01 (1.02) | 0.950 | 0.947 - 0.957 | 1.00 | 2 | faster |
| dct | 3000 | resident | PocketFFT | nocopy | 20/20 | 0.02 (1.02) | 0.02 (1.12) | 1.002 | 0.996 - 1.008 | 0.38 | 2 | same |
| dct | 4096 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.941 | 0.937 - 0.945 | 1.00 | 2 | faster |
| dct | 4096 | fresh | PocketFFT | nocopy | 20/20 | 0.03 (1.02) | 0.03 (1.02) | 0.996 | 0.994 - 1.001 | 0.66 | 2 | same |
| dct | 4096 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.942 | 0.935 - 0.946 | 1.00 | 2 | faster |
| dct | 4096 | resident | PocketFFT | nocopy | 20/20 | 0.03 (1.02) | 0.03 (1.02) | 0.997 | 0.993 - 1.000 | 0.66 | 2 | same |
| dct | 8192 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.02) | 0.02 (1.03) | 0.997 | 0.993 - 1.003 | 0.63 | 2 | same |
| dct | 8192 | fresh | PocketFFT | nocopy | 20/20 | 0.06 (1.04) | 0.06 (1.03) | 0.999 | 0.994 - 1.005 | 0.56 | 2 | same |
| dct | 8192 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.02) | 0.02 (1.04) | 1.001 | 0.994 - 1.006 | 0.49 | 2 | same |
| dct | 8192 | resident | PocketFFT | nocopy | 20/20 | 0.05 (1.02) | 0.05 (1.01) | 0.995 | 0.992 - 1.002 | 0.63 | 2 | same |
| dct | 10080 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.09) | 0.02 (1.03) | 0.949 | 0.942 - 0.953 | 1.00 | 2 | faster |
| dct | 10080 | fresh | PocketFFT | nocopy | 20/20 | 0.12 (1.03) | 0.12 (1.02) | 1.000 | 0.995 - 1.006 | 0.47 | 2 | same |
| dct | 10080 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.09) | 0.02 (1.03) | 0.946 | 0.942 - 0.951 | 1.00 | 2 | faster |
| dct | 10080 | resident | PocketFFT | nocopy | 20/20 | 0.12 (1.03) | 0.12 (1.04) | 0.999 | 0.994 - 1.004 | 0.52 | 2 | same |
| dct | 16384 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.04 (1.02) | 0.04 (1.05) | 0.856 | 0.851 - 0.860 | 1.00 | 2 | faster |
| dct | 16384 | fresh | PocketFFT | nocopy | 20/20 | 0.24 (1.02) | 0.24 (1.02) | 1.003 | 1.000 - 1.008 | 0.27 | 2 | same |
| dct | 16384 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.04 (1.03) | 0.04 (1.05) | 0.853 | 0.847 - 0.857 | 1.00 | 2 | faster |
| dct | 16384 | resident | PocketFFT | nocopy | 20/20 | 0.24 (1.02) | 0.24 (1.05) | 1.002 | 0.998 - 1.006 | 0.42 | 2 | same |
| dct | 32768 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.09 (1.07) | 0.09 (1.08) | 0.992 | 0.983 - 1.001 | 0.69 | 3 | same |
| dct | 32768 | fresh | PocketFFT | nocopy | 20/20 | 0.59 (1.02) | 0.59 (1.04) | 1.002 | 0.998 - 1.007 | 0.36 | 2 | same |
| dct | 32768 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.09 (1.07) | 0.09 (1.04) | 0.993 | 0.982 - 1.002 | 0.71 | 4 | same |
| dct | 32768 | resident | PocketFFT | nocopy | 20/20 | 0.58 (1.02) | 0.58 (1.04) | 1.001 | 0.998 - 1.007 | 0.36 | 2 | same |
| dct | 65536 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.26 (1.23) | 0.26 (1.15) | 0.991 | 0.956 - 1.017 | 0.61 | 32 | same |
| dct | 65536 | fresh | PocketFFT | nocopy | 20/20 | 1.17 (1.02) | 1.17 (1.04) | 1.001 | 0.997 - 1.005 | 0.44 | 2 | same |
| dct | 65536 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.25 (1.24) | 0.25 (1.17) | 0.989 | 0.941 - 1.014 | 0.66 | 46 | unclear |
| dct | 65536 | resident | PocketFFT | nocopy | 20/20 | 1.15 (1.02) | 1.15 (1.02) | 1.000 | 0.995 - 1.008 | 0.43 | 2 | same |
| real | 2 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.06) | 0.928 | 0.909 - 0.952 | 1.00 | 18 | faster |
| real | 2 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.07) | 0.00 (1.12) | 0.996 | 0.980 - 1.006 | 0.61 | 6 | same |
| real | 2 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.18) | 0.921 | 0.881 - 0.939 | 0.95 | 34 | faster |
| real | 2 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.11) | 0.997 | 0.987 - 1.007 | 0.53 | 4 | same |
| real | 4 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.08) | 0.00 (1.27) | 1.022 | 1.009 - 1.025 | 0.05 | 2 | same |
| real | 4 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.09) | 0.00 (1.08) | 1.034 | 1.002 - 1.053 | 0.31 | 20 | slower |
| real | 4 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.23) | 1.026 | 1.019 - 1.034 | 0.00 | 2 | unclear |
| real | 4 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.09) | 0.00 (1.11) | 0.974 | 0.940 - 1.007 | 0.64 | 39 | unclear |
| real | 8 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.08) | 1.118 | 1.112 - 1.124 | 0.00 | 2 | slower |
| real | 8 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.04) | 1.001 | 0.993 - 1.010 | 0.43 | 3 | same |
| real | 8 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.21) | 1.136 | 1.130 - 1.153 | 0.00 | 4 | slower |
| real | 8 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.05) | 1.002 | 0.993 - 1.012 | 0.42 | 3 | same |
| real | 16 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.09) | 0.00 (1.06) | 1.006 | 1.002 - 1.017 | 0.27 | 2 | same |
| real | 16 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 0.997 | 0.990 - 1.003 | 0.61 | 2 | same |
| real | 16 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.16) | 0.00 (1.10) | 1.010 | 1.000 - 1.015 | 0.27 | 2 | same |
| real | 16 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 0.998 | 0.989 - 1.005 | 0.55 | 3 | same |
| real | 32 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.10) | 0.916 | 0.911 - 0.922 | 0.95 | 2 | faster |
| real | 32 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.007 | 1.001 - 1.013 | 0.25 | 2 | same |
| real | 32 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.906 | 0.900 - 0.912 | 1.00 | 2 | faster |
| real | 32 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 1.002 | 0.998 - 1.007 | 0.40 | 2 | same |
| real | 64 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.06) | 1.002 | 0.995 - 1.006 | 0.46 | 2 | same |
| real | 64 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.001 | 0.996 - 1.009 | 0.39 | 2 | same |
| real | 64 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.07) | 1.016 | 1.008 - 1.022 | 0.12 | 2 | same |
| real | 64 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.003 | 0.998 - 1.009 | 0.40 | 2 | same |
| real | 128 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.829 | 0.827 - 0.840 | 1.00 | 2 | faster |
| real | 128 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.05) | 1.001 | 0.997 - 1.006 | 0.43 | 2 | same |
| real | 128 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 0.914 | 0.910 - 0.920 | 1.00 | 2 | faster |
| real | 128 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.04) | 1.001 | 0.994 - 1.008 | 0.47 | 2 | same |
| real | 256 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.888 | 0.885 - 0.893 | 1.00 | 2 | faster |
| real | 256 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.004 | 0.994 - 1.011 | 0.43 | 3 | same |
| real | 256 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.926 | 0.919 - 0.931 | 1.00 | 2 | faster |
| real | 256 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 1.003 | 0.993 - 1.010 | 0.43 | 3 | same |
| real | 480 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.957 | 0.954 - 0.961 | 1.00 | 2 | same |
| real | 480 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.001 | 0.996 - 1.008 | 0.37 | 2 | same |
| real | 480 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.953 | 0.951 - 0.959 | 1.00 | 2 | same |
| real | 480 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.003 | 0.998 - 1.009 | 0.35 | 2 | same |
| real | 512 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.940 | 0.934 - 0.946 | 1.00 | 2 | faster |
| real | 512 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 1.000 | 0.993 - 1.004 | 0.56 | 2 | same |
| real | 512 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.937 | 0.932 - 0.940 | 1.00 | 2 | faster |
| real | 512 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.997 | 0.991 - 1.004 | 0.56 | 2 | same |
| real | 1000 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.966 | 0.964 - 0.972 | 1.00 | 2 | same |
| real | 1000 | fresh | PocketFFT | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.05) | 1.001 | 0.997 - 1.008 | 0.43 | 2 | same |
| real | 1000 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.963 | 0.958 - 0.966 | 1.00 | 2 | same |
| real | 1000 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.06) | 0.999 | 0.995 - 1.005 | 0.51 | 2 | same |
| real | 1024 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.948 | 0.943 - 0.953 | 1.00 | 2 | faster |
| real | 1024 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.998 | 0.994 - 1.005 | 0.54 | 2 | same |
| real | 1024 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.948 | 0.944 - 0.955 | 1.00 | 2 | faster |
| real | 1024 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.003 | 0.994 - 1.008 | 0.43 | 2 | same |
| real | 2048 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.943 | 0.938 - 0.946 | 1.00 | 2 | faster |
| real | 2048 | fresh | PocketFFT | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.03) | 1.001 | 0.998 - 1.005 | 0.41 | 2 | same |
| real | 2048 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.938 | 0.936 - 0.943 | 1.00 | 2 | faster |
| real | 2048 | resident | PocketFFT | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.03) | 1.004 | 1.001 - 1.009 | 0.27 | 2 | same |
| real | 3000 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.02) | 0.00 (1.03) | 0.934 | 0.927 - 0.937 | 1.00 | 2 | faster |
| real | 3000 | fresh | PocketFFT | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.03) | 1.001 | 0.998 - 1.006 | 0.38 | 2 | same |
| real | 3000 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.940 | 0.936 - 0.944 | 1.00 | 2 | faster |
| real | 3000 | resident | PocketFFT | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.03) | 1.001 | 0.996 - 1.007 | 0.41 | 2 | same |
| real | 4096 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.02) | 0.00 (1.02) | 0.894 | 0.885 - 0.897 | 1.00 | 2 | faster |
| real | 4096 | fresh | PocketFFT | nocopy | 20/20 | 0.02 (1.02) | 0.02 (1.02) | 1.005 | 1.000 - 1.009 | 0.33 | 2 | same |
| real | 4096 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.02) | 0.00 (1.03) | 0.871 | 0.867 - 0.875 | 1.00 | 2 | faster |
| real | 4096 | resident | PocketFFT | nocopy | 20/20 | 0.02 (1.02) | 0.02 (1.02) | 1.004 | 0.998 - 1.008 | 0.39 | 2 | same |
| real | 8192 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.03) | 0.01 (1.02) | 1.006 | 1.001 - 1.011 | 0.26 | 2 | same |
| real | 8192 | fresh | PocketFFT | nocopy | 20/20 | 0.08 (1.04) | 0.08 (1.02) | 1.000 | 0.995 - 1.007 | 0.47 | 2 | same |
| real | 8192 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.007 | 1.001 - 1.011 | 0.26 | 2 | same |
| real | 8192 | resident | PocketFFT | nocopy | 20/20 | 0.07 (1.04) | 0.07 (1.02) | 1.000 | 0.996 - 1.003 | 0.54 | 2 | same |
| real | 10080 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.03) | 0.02 (1.02) | 0.935 | 0.931 - 0.943 | 1.00 | 2 | faster |
| real | 10080 | fresh | PocketFFT | nocopy | 20/20 | 0.08 (1.04) | 0.08 (1.04) | 0.998 | 0.994 - 1.005 | 0.50 | 2 | same |
| real | 10080 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.02) | 0.02 (1.02) | 0.934 | 0.930 - 0.941 | 1.00 | 2 | faster |
| real | 10080 | resident | PocketFFT | nocopy | 20/20 | 0.07 (1.04) | 0.07 (1.03) | 0.997 | 0.991 - 1.002 | 0.62 | 2 | same |
| real | 16384 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.03 (1.03) | 0.03 (1.02) | 0.894 | 0.888 - 0.898 | 1.00 | 2 | faster |
| real | 16384 | fresh | PocketFFT | nocopy | 20/20 | 0.20 (1.04) | 0.20 (1.03) | 1.005 | 1.001 - 1.008 | 0.28 | 2 | same |
| real | 16384 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.03 (1.05) | 0.02 (1.03) | 0.887 | 0.881 - 0.895 | 1.00 | 2 | faster |
| real | 16384 | resident | PocketFFT | nocopy | 20/20 | 0.20 (1.02) | 0.20 (1.02) | 0.999 | 0.995 - 1.004 | 0.52 | 2 | same |
| real | 32768 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.06 (1.06) | 0.06 (1.07) | 1.001 | 0.996 - 1.012 | 0.41 | 3 | same |
| real | 32768 | fresh | PocketFFT | nocopy | 20/20 | 0.51 (1.02) | 0.51 (1.02) | 1.000 | 0.995 - 1.003 | 0.53 | 2 | same |
| real | 32768 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.06 (1.04) | 0.06 (1.06) | 1.003 | 0.997 - 1.010 | 0.35 | 2 | same |
| real | 32768 | resident | PocketFFT | nocopy | 20/20 | 0.50 (1.02) | 0.50 (1.02) | 1.001 | 0.998 - 1.004 | 0.45 | 2 | same |
| real | 65536 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.18 (1.07) | 0.17 (1.07) | 0.995 | 0.973 - 1.009 | 0.56 | 12 | same |
| real | 65536 | fresh | PocketFFT | nocopy | 20/20 | 1.02 (1.02) | 1.02 (1.03) | 0.998 | 0.996 - 1.005 | 0.54 | 2 | same |
| real | 65536 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.17 (1.08) | 0.16 (1.08) | 0.993 | 0.969 - 1.010 | 0.58 | 15 | same |
| real | 65536 | resident | PocketFFT | nocopy | 20/20 | 1.00 (1.02) | 1.00 (1.02) | 1.001 | 0.995 - 1.004 | 0.50 | 2 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 1.003 | 0.997 - 1.010 | 0.34 | 2 | same |
| dct | 2 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.09) | 0.00 (1.08) | 1.001 | 0.987 - 1.014 | 0.51 | 6 | same |
| dct | 2 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.16) | 0.00 (1.03) | 1.082 | 1.048 - 1.092 | 0.21 | 14 | slower |
| dct | 2 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 0.992 | 0.981 - 1.000 | 0.69 | 4 | same |
| dct | 4 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.14) | 0.00 (1.02) | 0.982 | 0.978 - 0.988 | 0.97 | 2 | same |
| dct | 4 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 1.007 | 0.992 - 1.020 | 0.39 | 7 | same |
| dct | 4 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.15) | 0.00 (1.05) | 1.000 | 1.000 - 1.012 | 0.31 | 2 | same |
| dct | 4 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.995 | 0.987 - 1.003 | 0.59 | 3 | same |
| dct | 8 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.08) | 0.858 | 0.853 - 0.864 | 1.00 | 2 | faster |
| dct | 8 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.02) | 0.999 | 0.995 - 1.004 | 0.53 | 2 | same |
| dct | 8 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.09) | 0.00 (1.12) | 1.032 | 1.030 - 1.041 | 0.12 | 2 | slower |
| dct | 8 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.000 | 0.995 - 1.005 | 0.48 | 2 | same |
| dct | 16 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.021 | 1.019 - 1.026 | 0.03 | 2 | same |
| dct | 16 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.992 | 0.987 - 1.000 | 0.73 | 2 | same |
| dct | 16 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.01) | 1.209 | 1.205 - 1.217 | 0.00 | 2 | slower |
| dct | 16 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 1.002 | 0.996 - 1.006 | 0.45 | 2 | same |
| dct | 32 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.947 | 0.943 - 0.950 | 1.00 | 2 | faster |
| dct | 32 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.01) | 1.003 | 0.998 - 1.008 | 0.34 | 2 | same |
| dct | 32 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.04) | 0.941 | 0.935 - 0.943 | 1.00 | 2 | faster |
| dct | 32 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.000 | 0.996 - 1.005 | 0.50 | 2 | same |
| dct | 64 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 0.966 | 0.961 - 0.972 | 1.00 | 2 | same |
| dct | 64 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.004 | 0.997 - 1.008 | 0.42 | 2 | same |
| dct | 64 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.007 | 1.002 - 1.010 | 0.31 | 2 | same |
| dct | 64 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.001 | 0.995 - 1.007 | 0.52 | 2 | same |
| dct | 128 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.907 | 0.903 - 0.914 | 1.00 | 2 | faster |
| dct | 128 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.997 | 0.992 - 1.002 | 0.63 | 2 | same |
| dct | 128 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.940 | 0.937 - 0.945 | 1.00 | 2 | faster |
| dct | 128 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 0.997 | 0.991 - 1.003 | 0.62 | 2 | same |
| dct | 256 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.952 | 0.948 - 0.956 | 1.00 | 2 | unclear |
| dct | 256 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.997 | 0.993 - 1.002 | 0.62 | 2 | same |
| dct | 256 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 0.946 | 0.939 - 0.950 | 1.00 | 2 | faster |
| dct | 256 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.999 | 0.992 - 1.002 | 0.60 | 2 | same |
| dct | 480 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.01) | 0.00 (1.02) | 0.961 | 0.957 - 0.964 | 1.00 | 2 | same |
| dct | 480 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 0.999 | 0.994 - 1.003 | 0.55 | 2 | same |
| dct | 480 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.960 | 0.956 - 0.962 | 1.00 | 2 | same |
| dct | 480 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.03) | 0.999 | 0.994 - 1.004 | 0.56 | 2 | same |
| dct | 512 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.961 | 0.958 - 0.966 | 1.00 | 2 | same |
| dct | 512 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.998 | 0.993 - 1.003 | 0.62 | 2 | same |
| dct | 512 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.956 | 0.953 - 0.960 | 1.00 | 2 | same |
| dct | 512 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.995 | 0.990 - 1.001 | 0.67 | 2 | same |
| dct | 1000 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 0.967 | 0.963 - 0.971 | 1.00 | 2 | same |
| dct | 1000 | fresh | PocketFFT | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.000 | 0.996 - 1.005 | 0.55 | 2 | same |
| dct | 1000 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 0.967 | 0.965 - 0.970 | 1.00 | 2 | same |
| dct | 1000 | resident | PocketFFT | nocopy | 20/20 | 0.01 (1.03) | 0.01 (1.02) | 0.999 | 0.995 - 1.002 | 0.63 | 2 | same |
| dct | 1024 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.965 | 0.959 - 0.968 | 1.00 | 2 | same |
| dct | 1024 | fresh | PocketFFT | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.000 | 0.995 - 1.002 | 0.59 | 2 | same |
| dct | 1024 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.959 | 0.957 - 0.963 | 1.00 | 2 | same |
| dct | 1024 | resident | PocketFFT | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.000 | 0.994 - 1.005 | 0.54 | 2 | same |
| dct | 2048 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.979 | 0.975 - 0.985 | 1.00 | 2 | same |
| dct | 2048 | fresh | PocketFFT | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.01) | 0.998 | 0.993 - 1.002 | 0.64 | 2 | same |
| dct | 2048 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.976 | 0.972 - 0.982 | 1.00 | 2 | same |
| dct | 2048 | resident | PocketFFT | nocopy | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.999 | 0.995 - 1.003 | 0.56 | 2 | same |
| dct | 3000 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.03) | 0.01 (1.07) | 0.952 | 0.948 - 0.956 | 0.95 | 2 | unclear |
| dct | 3000 | fresh | PocketFFT | nocopy | 20/20 | 0.02 (1.06) | 0.02 (1.02) | 0.999 | 0.996 - 1.002 | 0.57 | 2 | same |
| dct | 3000 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.03) | 0.01 (1.02) | 0.950 | 0.947 - 0.954 | 1.00 | 2 | unclear |
| dct | 3000 | resident | PocketFFT | nocopy | 20/20 | 0.02 (1.07) | 0.02 (1.02) | 1.000 | 0.995 - 1.002 | 0.58 | 2 | same |
| dct | 4096 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.03) | 0.01 (1.03) | 0.942 | 0.938 - 0.946 | 1.00 | 2 | faster |
| dct | 4096 | fresh | PocketFFT | nocopy | 20/20 | 0.03 (1.02) | 0.03 (1.02) | 1.000 | 0.994 - 1.003 | 0.51 | 2 | same |
| dct | 4096 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.03) | 0.01 (1.04) | 0.941 | 0.936 - 0.943 | 1.00 | 2 | faster |
| dct | 4096 | resident | PocketFFT | nocopy | 20/20 | 0.03 (1.02) | 0.03 (1.02) | 0.998 | 0.993 - 1.003 | 0.59 | 2 | same |
| dct | 8192 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.04) | 0.02 (1.02) | 1.000 | 0.994 - 1.005 | 0.48 | 2 | same |
| dct | 8192 | fresh | PocketFFT | nocopy | 20/20 | 0.06 (1.05) | 0.06 (1.02) | 0.997 | 0.992 - 1.004 | 0.62 | 2 | same |
| dct | 8192 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.04) | 0.02 (1.03) | 0.998 | 0.994 - 1.005 | 0.53 | 2 | same |
| dct | 8192 | resident | PocketFFT | nocopy | 20/20 | 0.05 (1.05) | 0.05 (1.02) | 0.998 | 0.993 - 1.003 | 0.60 | 2 | same |
| dct | 10080 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.08) | 0.02 (1.04) | 0.950 | 0.944 - 0.952 | 1.00 | 2 | faster |
| dct | 10080 | fresh | PocketFFT | nocopy | 20/20 | 0.12 (1.06) | 0.12 (1.02) | 0.997 | 0.992 - 1.004 | 0.58 | 2 | same |
| dct | 10080 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.09) | 0.02 (1.03) | 0.947 | 0.943 - 0.952 | 1.00 | 2 | faster |
| dct | 10080 | resident | PocketFFT | nocopy | 20/20 | 0.12 (1.06) | 0.12 (1.02) | 1.001 | 0.996 - 1.006 | 0.46 | 2 | same |
| dct | 16384 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.04 (1.02) | 0.04 (1.07) | 0.855 | 0.849 - 0.860 | 1.00 | 2 | faster |
| dct | 16384 | fresh | PocketFFT | nocopy | 20/20 | 0.24 (1.03) | 0.24 (1.04) | 1.003 | 1.000 - 1.011 | 0.28 | 2 | same |
| dct | 16384 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.04 (1.05) | 0.04 (1.07) | 0.853 | 0.847 - 0.858 | 1.00 | 2 | faster |
| dct | 16384 | resident | PocketFFT | nocopy | 20/20 | 0.24 (1.02) | 0.24 (1.02) | 1.000 | 0.996 - 1.003 | 0.52 | 2 | same |
| dct | 32768 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.09 (1.06) | 0.09 (1.07) | 0.997 | 0.989 - 1.004 | 0.61 | 2 | same |
| dct | 32768 | fresh | PocketFFT | nocopy | 20/20 | 0.59 (1.03) | 0.59 (1.03) | 0.998 | 0.993 - 1.004 | 0.58 | 2 | same |
| dct | 32768 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.09 (1.08) | 0.09 (1.07) | 0.997 | 0.991 - 1.002 | 0.59 | 2 | same |
| dct | 32768 | resident | PocketFFT | nocopy | 20/20 | 0.58 (1.03) | 0.58 (1.01) | 1.000 | 0.996 - 1.002 | 0.57 | 2 | same |
| dct | 65536 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.19 (1.40) | 0.19 (1.39) | 0.971 | 0.857 - 1.029 | 0.58 | 276 | unclear |
| dct | 65536 | fresh | PocketFFT | nocopy | 20/20 | 1.17 (1.03) | 1.17 (1.02) | 0.998 | 0.993 - 1.004 | 0.58 | 2 | same |
| dct | 65536 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.19 (1.44) | 0.18 (1.42) | 0.965 | 0.845 - 1.029 | 0.56 | 318 | unclear |
| dct | 65536 | resident | PocketFFT | nocopy | 20/20 | 1.15 (1.02) | 1.15 (1.05) | 0.998 | 0.992 - 1.004 | 0.60 | 2 | same |
| real | 2 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.18) | 0.00 (1.10) | 0.938 | 0.904 - 0.952 | 0.95 | 23 | faster |
| real | 2 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.07) | 0.00 (1.09) | 0.993 | 0.980 - 1.007 | 0.61 | 7 | same |
| real | 2 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.12) | 0.00 (1.08) | 0.902 | 0.890 - 0.951 | 0.95 | 36 | faster |
| real | 2 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.997 | 0.990 - 1.007 | 0.57 | 3 | same |
| real | 4 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.06) | 1.019 | 1.012 - 1.025 | 0.01 | 2 | same |
| real | 4 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.09) | 1.017 | 0.979 - 1.038 | 0.43 | 28 | unclear |
| real | 4 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 1.037 | 1.026 - 1.037 | 0.00 | 2 | slower |
| real | 4 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.09) | 0.00 (1.09) | 1.031 | 0.995 - 1.041 | 0.31 | 17 | unclear |
| real | 8 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.15) | 0.00 (1.03) | 1.118 | 1.106 - 1.118 | 0.05 | 2 | slower |
| real | 8 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 1.004 | 0.996 - 1.013 | 0.36 | 3 | same |
| real | 8 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.24) | 0.00 (1.02) | 1.130 | 1.123 - 1.136 | 0.05 | 2 | slower |
| real | 8 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 0.999 | 0.992 - 1.007 | 0.47 | 2 | same |
| real | 16 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.08) | 0.00 (1.03) | 1.011 | 1.004 - 1.017 | 0.12 | 2 | same |
| real | 16 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 1.000 | 0.990 - 1.009 | 0.46 | 3 | same |
| real | 16 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.13) | 0.00 (1.02) | 1.005 | 1.002 - 1.017 | 0.16 | 2 | same |
| real | 16 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 1.005 | 0.995 - 1.013 | 0.36 | 3 | same |
| real | 32 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.12) | 0.00 (1.07) | 0.913 | 0.909 - 0.920 | 1.00 | 2 | faster |
| real | 32 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.05) | 1.005 | 0.998 - 1.009 | 0.36 | 2 | same |
| real | 32 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.18) | 0.00 (1.03) | 0.903 | 0.897 - 0.909 | 1.00 | 2 | faster |
| real | 32 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.04) | 1.001 | 0.997 - 1.007 | 0.39 | 2 | same |
| real | 64 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.001 | 0.995 - 1.006 | 0.50 | 2 | same |
| real | 64 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 1.004 | 0.998 - 1.009 | 0.40 | 2 | same |
| real | 64 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.03) | 1.008 | 0.998 - 1.016 | 0.33 | 3 | same |
| real | 64 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 1.001 | 0.992 - 1.007 | 0.48 | 2 | same |
| real | 128 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.05) | 0.835 | 0.833 - 0.838 | 1.00 | 2 | faster |
| real | 128 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 0.999 | 0.994 - 1.009 | 0.46 | 2 | same |
| real | 128 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.04) | 0.917 | 0.911 - 0.922 | 1.00 | 2 | faster |
| real | 128 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 1.007 | 0.998 - 1.012 | 0.34 | 2 | same |
| real | 256 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.888 | 0.885 - 0.895 | 1.00 | 2 | faster |
| real | 256 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.004 | 1.000 - 1.012 | 0.28 | 2 | same |
| real | 256 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.01) | 0.924 | 0.922 - 0.929 | 1.00 | 2 | faster |
| real | 256 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 1.004 | 0.999 - 1.010 | 0.32 | 2 | same |
| real | 480 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.960 | 0.956 - 0.963 | 1.00 | 2 | same |
| real | 480 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.18) | 0.999 | 0.991 - 1.006 | 0.51 | 2 | same |
| real | 480 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 0.954 | 0.950 - 0.959 | 1.00 | 2 | unclear |
| real | 480 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.16) | 1.000 | 0.992 - 1.006 | 0.51 | 2 | same |
| real | 512 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.941 | 0.938 - 0.948 | 1.00 | 2 | faster |
| real | 512 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 1.000 | 0.996 - 1.007 | 0.42 | 2 | same |
| real | 512 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.936 | 0.931 - 0.940 | 1.00 | 2 | faster |
| real | 512 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.002 | 0.997 - 1.007 | 0.45 | 2 | same |
| real | 1000 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.968 | 0.965 - 0.973 | 1.00 | 2 | same |
| real | 1000 | fresh | PocketFFT | nocopy | 20/20 | 0.01 (1.03) | 0.01 (1.03) | 1.000 | 0.997 - 1.004 | 0.50 | 2 | same |
| real | 1000 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.958 | 0.953 - 0.963 | 1.00 | 2 | same |
| real | 1000 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 1.002 | 0.998 - 1.004 | 0.48 | 2 | same |
| real | 1024 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.952 | 0.947 - 0.956 | 1.00 | 2 | unclear |
| real | 1024 | fresh | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.003 | 0.999 - 1.006 | 0.38 | 2 | same |
| real | 1024 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.952 | 0.948 - 0.955 | 1.00 | 2 | unclear |
| real | 1024 | resident | PocketFFT | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.003 | 0.995 - 1.008 | 0.42 | 2 | same |
| real | 2048 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.02) | 0.00 (1.01) | 0.939 | 0.935 - 0.946 | 1.00 | 2 | faster |
| real | 2048 | fresh | PocketFFT | nocopy | 20/20 | 0.01 (1.03) | 0.01 (1.03) | 1.000 | 0.997 - 1.006 | 0.40 | 2 | same |
| real | 2048 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.939 | 0.935 - 0.943 | 1.00 | 2 | faster |
| real | 2048 | resident | PocketFFT | nocopy | 20/20 | 0.01 (1.03) | 0.01 (1.01) | 1.003 | 0.998 - 1.007 | 0.42 | 2 | same |
| real | 3000 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.07) | 0.00 (1.03) | 0.925 | 0.923 - 0.933 | 1.00 | 2 | faster |
| real | 3000 | fresh | PocketFFT | nocopy | 20/20 | 0.01 (1.07) | 0.01 (1.02) | 0.998 | 0.996 - 1.004 | 0.47 | 2 | same |
| real | 3000 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.02) | 0.936 | 0.933 - 0.940 | 1.00 | 2 | faster |
| real | 3000 | resident | PocketFFT | nocopy | 20/20 | 0.01 (1.05) | 0.01 (1.02) | 0.998 | 0.994 - 1.001 | 0.60 | 2 | same |
| real | 4096 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.04) | 0.00 (1.03) | 0.891 | 0.887 - 0.896 | 1.00 | 2 | faster |
| real | 4096 | fresh | PocketFFT | nocopy | 20/20 | 0.02 (1.02) | 0.02 (1.02) | 1.003 | 0.998 - 1.007 | 0.38 | 2 | same |
| real | 4096 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.04) | 0.00 (1.02) | 0.870 | 0.864 - 0.875 | 1.00 | 2 | faster |
| real | 4096 | resident | PocketFFT | nocopy | 20/20 | 0.02 (1.02) | 0.02 (1.01) | 1.000 | 0.996 - 1.006 | 0.49 | 2 | same |
| real | 8192 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.06) | 0.01 (1.04) | 1.002 | 0.998 - 1.011 | 0.33 | 2 | same |
| real | 8192 | fresh | PocketFFT | nocopy | 20/20 | 0.08 (1.02) | 0.08 (1.02) | 1.001 | 0.997 - 1.005 | 0.46 | 2 | same |
| real | 8192 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.05) | 0.01 (1.04) | 1.000 | 0.996 - 1.006 | 0.43 | 2 | same |
| real | 8192 | resident | PocketFFT | nocopy | 20/20 | 0.07 (1.02) | 0.07 (1.02) | 1.000 | 0.998 - 1.004 | 0.44 | 2 | same |
| real | 10080 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.16) | 0.02 (1.03) | 0.937 | 0.931 - 0.940 | 1.00 | 2 | faster |
| real | 10080 | fresh | PocketFFT | nocopy | 20/20 | 0.08 (1.03) | 0.08 (1.03) | 1.003 | 0.996 - 1.005 | 0.45 | 2 | same |
| real | 10080 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.16) | 0.02 (1.03) | 0.933 | 0.928 - 0.937 | 1.00 | 2 | faster |
| real | 10080 | resident | PocketFFT | nocopy | 20/20 | 0.07 (1.03) | 0.07 (1.02) | 1.000 | 0.993 - 1.004 | 0.56 | 2 | same |
| real | 16384 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.03 (1.01) | 0.03 (1.06) | 0.897 | 0.893 - 0.903 | 1.00 | 2 | faster |
| real | 16384 | fresh | PocketFFT | nocopy | 20/20 | 0.20 (1.03) | 0.20 (1.02) | 1.003 | 1.000 - 1.007 | 0.29 | 2 | same |
| real | 16384 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.03 (1.05) | 0.02 (1.06) | 0.886 | 0.884 - 0.893 | 1.00 | 2 | faster |
| real | 16384 | resident | PocketFFT | nocopy | 20/20 | 0.20 (1.03) | 0.20 (1.05) | 1.000 | 0.997 - 1.003 | 0.53 | 2 | same |
| real | 32768 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.06 (1.14) | 0.06 (1.10) | 0.995 | 0.971 - 1.010 | 0.58 | 13 | same |
| real | 32768 | fresh | PocketFFT | nocopy | 20/20 | 0.52 (1.02) | 0.52 (1.02) | 1.000 | 0.995 - 1.004 | 0.49 | 2 | same |
| real | 32768 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.06 (1.15) | 0.06 (1.10) | 0.998 | 0.973 - 1.016 | 0.51 | 16 | same |
| real | 32768 | resident | PocketFFT | nocopy | 20/20 | 0.50 (1.01) | 0.50 (1.02) | 0.998 | 0.996 - 1.001 | 0.61 | 2 | same |
| real | 65536 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.13 (1.46) | 0.14 (1.40) | 1.052 | 0.979 - 1.328 | 0.39 | 763 | unclear |
| real | 65536 | fresh | PocketFFT | nocopy | 20/20 | 1.02 (1.03) | 1.02 (1.04) | 1.000 | 0.996 - 1.005 | 0.49 | 2 | same |
| real | 65536 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.12 (1.50) | 0.13 (1.43) | 1.047 | 0.984 - 1.355 | 0.36 | 841 | unclear |
| real | 65536 | resident | PocketFFT | nocopy | 20/20 | 1.00 (1.02) | 1.00 (1.03) | 1.002 | 0.999 - 1.005 | 0.40 | 2 | same |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | nocopy | 1.001 | scatter same, contiguous same |
| dct | 2 | fresh | PocketFFT | nocopy | 0.996 | scatter same, contiguous same |
| dct | 2 | resident | OTFFT-avx2 | nocopy | 1.083 | scatter slower, contiguous slower |
| dct | 2 | resident | PocketFFT | nocopy | 0.997 | scatter same, contiguous same |
| dct | 4 | fresh | OTFFT-avx2 | nocopy | 0.983 | scatter same, contiguous same |
| dct | 4 | fresh | PocketFFT | nocopy | 1.003 | scatter same, contiguous same |
| dct | 4 | resident | OTFFT-avx2 | nocopy | 1.003 | scatter same, contiguous same |
| dct | 4 | resident | PocketFFT | nocopy | 0.995 | scatter same, contiguous same |
| dct | 8 | fresh | OTFFT-avx2 | nocopy | 0.858 | scatter faster, contiguous faster |
| dct | 8 | fresh | PocketFFT | nocopy | 1.001 | scatter same, contiguous same |
| dct | 8 | resident | OTFFT-avx2 | nocopy | 1.036 | scatter slower, contiguous slower |
| dct | 8 | resident | PocketFFT | nocopy | 1.001 | scatter same, contiguous same |
| dct | 16 | fresh | OTFFT-avx2 | nocopy | 1.021 | scatter same, contiguous same |
| dct | 16 | fresh | PocketFFT | nocopy | 0.992 | scatter same, contiguous same |
| dct | 16 | resident | OTFFT-avx2 | nocopy | 1.211 | scatter slower, contiguous slower |
| dct | 16 | resident | PocketFFT | nocopy | 1.000 | scatter same, contiguous same |
| dct | 32 | fresh | OTFFT-avx2 | nocopy | 0.948 | scatter faster, contiguous faster |
| dct | 32 | fresh | PocketFFT | nocopy | 1.001 | scatter same, contiguous same |
| dct | 32 | resident | OTFFT-avx2 | nocopy | 0.939 | scatter faster, contiguous faster |
| dct | 32 | resident | PocketFFT | nocopy | 0.999 | scatter same, contiguous same |
| dct | 64 | fresh | OTFFT-avx2 | nocopy | 0.966 | scatter same, contiguous same |
| dct | 64 | fresh | PocketFFT | nocopy | 1.002 | scatter same, contiguous same |
| dct | 64 | resident | OTFFT-avx2 | nocopy | 1.003 | scatter same, contiguous same |
| dct | 64 | resident | PocketFFT | nocopy | 0.999 | scatter same, contiguous same |
| dct | 128 | fresh | OTFFT-avx2 | nocopy | 0.908 | scatter faster, contiguous faster |
| dct | 128 | fresh | PocketFFT | nocopy | 0.997 | scatter same, contiguous same |
| dct | 128 | resident | OTFFT-avx2 | nocopy | 0.942 | scatter faster, contiguous faster |
| dct | 128 | resident | PocketFFT | nocopy | 0.997 | scatter same, contiguous same |
| dct | 256 | fresh | OTFFT-avx2 | nocopy | 0.953 | scatter unclear, contiguous unclear |
| dct | 256 | fresh | PocketFFT | nocopy | 0.998 | scatter same, contiguous same |
| dct | 256 | resident | OTFFT-avx2 | nocopy | 0.945 | scatter faster, contiguous faster |
| dct | 256 | resident | PocketFFT | nocopy | 0.999 | scatter same, contiguous same |
| dct | 480 | fresh | OTFFT-avx2 | nocopy | 0.962 | scatter same, contiguous same |
| dct | 480 | fresh | PocketFFT | nocopy | 0.999 | scatter same, contiguous same |
| dct | 480 | resident | OTFFT-avx2 | nocopy | 0.963 | scatter same, contiguous same |
| dct | 480 | resident | PocketFFT | nocopy | 0.999 | scatter same, contiguous same |
| dct | 512 | fresh | OTFFT-avx2 | nocopy | 0.962 | scatter same, contiguous same |
| dct | 512 | fresh | PocketFFT | nocopy | 0.998 | scatter same, contiguous same |
| dct | 512 | resident | OTFFT-avx2 | nocopy | 0.958 | scatter same, contiguous same |
| dct | 512 | resident | PocketFFT | nocopy | 0.996 | scatter same, contiguous same |
| dct | 1000 | fresh | OTFFT-avx2 | nocopy | 0.968 | scatter same, contiguous same |
| dct | 1000 | fresh | PocketFFT | nocopy | 0.999 | scatter same, contiguous same |
| dct | 1000 | resident | OTFFT-avx2 | nocopy | 0.970 | scatter same, contiguous same |
| dct | 1000 | resident | PocketFFT | nocopy | 0.997 | scatter same, contiguous same |
| dct | 1024 | fresh | OTFFT-avx2 | nocopy | 0.965 | scatter same, contiguous same |
| dct | 1024 | fresh | PocketFFT | nocopy | 0.998 | scatter same, contiguous same |
| dct | 1024 | resident | OTFFT-avx2 | nocopy | 0.962 | scatter same, contiguous same |
| dct | 1024 | resident | PocketFFT | nocopy | 0.999 | scatter same, contiguous same |
| dct | 2048 | fresh | OTFFT-avx2 | nocopy | 0.979 | scatter same, contiguous same |
| dct | 2048 | fresh | PocketFFT | nocopy | 0.998 | scatter same, contiguous same |
| dct | 2048 | resident | OTFFT-avx2 | nocopy | 0.975 | scatter same, contiguous same |
| dct | 2048 | resident | PocketFFT | nocopy | 0.997 | scatter same, contiguous same |
| dct | 3000 | fresh | OTFFT-avx2 | nocopy | 0.951 | scatter faster, contiguous unclear |
| dct | 3000 | fresh | PocketFFT | nocopy | 1.001 | scatter same, contiguous same |
| dct | 3000 | resident | OTFFT-avx2 | nocopy | 0.950 | scatter faster, contiguous unclear |
| dct | 3000 | resident | PocketFFT | nocopy | 1.001 | scatter same, contiguous same |
| dct | 4096 | fresh | OTFFT-avx2 | nocopy | 0.942 | scatter faster, contiguous faster |
| dct | 4096 | fresh | PocketFFT | nocopy | 0.998 | scatter same, contiguous same |
| dct | 4096 | resident | OTFFT-avx2 | nocopy | 0.941 | scatter faster, contiguous faster |
| dct | 4096 | resident | PocketFFT | nocopy | 0.997 | scatter same, contiguous same |
| dct | 8192 | fresh | OTFFT-avx2 | nocopy | 0.998 | scatter same, contiguous same |
| dct | 8192 | fresh | PocketFFT | nocopy | 0.998 | scatter same, contiguous same |
| dct | 8192 | resident | OTFFT-avx2 | nocopy | 1.000 | scatter same, contiguous same |
| dct | 8192 | resident | PocketFFT | nocopy | 0.997 | scatter same, contiguous same |
| dct | 10080 | fresh | OTFFT-avx2 | nocopy | 0.949 | scatter faster, contiguous faster |
| dct | 10080 | fresh | PocketFFT | nocopy | 0.999 | scatter same, contiguous same |
| dct | 10080 | resident | OTFFT-avx2 | nocopy | 0.947 | scatter faster, contiguous faster |
| dct | 10080 | resident | PocketFFT | nocopy | 1.000 | scatter same, contiguous same |
| dct | 16384 | fresh | OTFFT-avx2 | nocopy | 0.855 | scatter faster, contiguous faster |
| dct | 16384 | fresh | PocketFFT | nocopy | 1.003 | scatter same, contiguous same |
| dct | 16384 | resident | OTFFT-avx2 | nocopy | 0.853 | scatter faster, contiguous faster |
| dct | 16384 | resident | PocketFFT | nocopy | 1.001 | scatter same, contiguous same |
| dct | 32768 | fresh | OTFFT-avx2 | nocopy | 0.995 | scatter same, contiguous same |
| dct | 32768 | fresh | PocketFFT | nocopy | 1.000 | scatter same, contiguous same |
| dct | 32768 | resident | OTFFT-avx2 | nocopy | 0.995 | scatter same, contiguous same |
| dct | 32768 | resident | PocketFFT | nocopy | 1.000 | scatter same, contiguous same |
| dct | 65536 | fresh | OTFFT-avx2 | nocopy | 0.981 | scatter same, contiguous unclear |
| dct | 65536 | fresh | PocketFFT | nocopy | 1.000 | scatter same, contiguous same |
| dct | 65536 | resident | OTFFT-avx2 | nocopy | 0.977 | scatter unclear, contiguous unclear |
| dct | 65536 | resident | PocketFFT | nocopy | 0.999 | scatter same, contiguous same |
| real | 2 | fresh | OTFFT-avx2 | nocopy | 0.933 | scatter faster, contiguous faster |
| real | 2 | fresh | PocketFFT | nocopy | 0.994 | scatter same, contiguous same |
| real | 2 | resident | OTFFT-avx2 | nocopy | 0.912 | scatter faster, contiguous faster |
| real | 2 | resident | PocketFFT | nocopy | 0.997 | scatter same, contiguous same |
| real | 4 | fresh | OTFFT-avx2 | nocopy | 1.020 | scatter same, contiguous same |
| real | 4 | fresh | PocketFFT | nocopy | 1.025 | scatter slower, contiguous unclear |
| real | 4 | resident | OTFFT-avx2 | nocopy | 1.032 | scatter unclear, contiguous slower |
| real | 4 | resident | PocketFFT | nocopy | 1.002 | scatter unclear, contiguous unclear |
| real | 8 | fresh | OTFFT-avx2 | nocopy | 1.118 | scatter slower, contiguous slower |
| real | 8 | fresh | PocketFFT | nocopy | 1.003 | scatter same, contiguous same |
| real | 8 | resident | OTFFT-avx2 | nocopy | 1.133 | scatter slower, contiguous slower |
| real | 8 | resident | PocketFFT | nocopy | 1.000 | scatter same, contiguous same |
| real | 16 | fresh | OTFFT-avx2 | nocopy | 1.008 | scatter same, contiguous same |
| real | 16 | fresh | PocketFFT | nocopy | 0.998 | scatter same, contiguous same |
| real | 16 | resident | OTFFT-avx2 | nocopy | 1.007 | scatter same, contiguous same |
| real | 16 | resident | PocketFFT | nocopy | 1.001 | scatter same, contiguous same |
| real | 32 | fresh | OTFFT-avx2 | nocopy | 0.914 | scatter faster, contiguous faster |
| real | 32 | fresh | PocketFFT | nocopy | 1.006 | scatter same, contiguous same |
| real | 32 | resident | OTFFT-avx2 | nocopy | 0.905 | scatter faster, contiguous faster |
| real | 32 | resident | PocketFFT | nocopy | 1.002 | scatter same, contiguous same |
| real | 64 | fresh | OTFFT-avx2 | nocopy | 1.002 | scatter same, contiguous same |
| real | 64 | fresh | PocketFFT | nocopy | 1.002 | scatter same, contiguous same |
| real | 64 | resident | OTFFT-avx2 | nocopy | 1.012 | scatter same, contiguous same |
| real | 64 | resident | PocketFFT | nocopy | 1.002 | scatter same, contiguous same |
| real | 128 | fresh | OTFFT-avx2 | nocopy | 0.832 | scatter faster, contiguous faster |
| real | 128 | fresh | PocketFFT | nocopy | 1.000 | scatter same, contiguous same |
| real | 128 | resident | OTFFT-avx2 | nocopy | 0.916 | scatter faster, contiguous faster |
| real | 128 | resident | PocketFFT | nocopy | 1.004 | scatter same, contiguous same |
| real | 256 | fresh | OTFFT-avx2 | nocopy | 0.888 | scatter faster, contiguous faster |
| real | 256 | fresh | PocketFFT | nocopy | 1.004 | scatter same, contiguous same |
| real | 256 | resident | OTFFT-avx2 | nocopy | 0.925 | scatter faster, contiguous faster |
| real | 256 | resident | PocketFFT | nocopy | 1.003 | scatter same, contiguous same |
| real | 480 | fresh | OTFFT-avx2 | nocopy | 0.959 | scatter same, contiguous same |
| real | 480 | fresh | PocketFFT | nocopy | 1.000 | scatter same, contiguous same |
| real | 480 | resident | OTFFT-avx2 | nocopy | 0.954 | scatter same, contiguous unclear |
| real | 480 | resident | PocketFFT | nocopy | 1.001 | scatter same, contiguous same |
| real | 512 | fresh | OTFFT-avx2 | nocopy | 0.940 | scatter faster, contiguous faster |
| real | 512 | fresh | PocketFFT | nocopy | 1.000 | scatter same, contiguous same |
| real | 512 | resident | OTFFT-avx2 | nocopy | 0.936 | scatter faster, contiguous faster |
| real | 512 | resident | PocketFFT | nocopy | 1.000 | scatter same, contiguous same |
| real | 1000 | fresh | OTFFT-avx2 | nocopy | 0.967 | scatter same, contiguous same |
| real | 1000 | fresh | PocketFFT | nocopy | 1.001 | scatter same, contiguous same |
| real | 1000 | resident | OTFFT-avx2 | nocopy | 0.960 | scatter same, contiguous same |
| real | 1000 | resident | PocketFFT | nocopy | 1.001 | scatter same, contiguous same |
| real | 1024 | fresh | OTFFT-avx2 | nocopy | 0.950 | scatter faster, contiguous unclear |
| real | 1024 | fresh | PocketFFT | nocopy | 1.000 | scatter same, contiguous same |
| real | 1024 | resident | OTFFT-avx2 | nocopy | 0.950 | scatter faster, contiguous unclear |
| real | 1024 | resident | PocketFFT | nocopy | 1.003 | scatter same, contiguous same |
| real | 2048 | fresh | OTFFT-avx2 | nocopy | 0.941 | scatter faster, contiguous faster |
| real | 2048 | fresh | PocketFFT | nocopy | 1.000 | scatter same, contiguous same |
| real | 2048 | resident | OTFFT-avx2 | nocopy | 0.939 | scatter faster, contiguous faster |
| real | 2048 | resident | PocketFFT | nocopy | 1.004 | scatter same, contiguous same |
| real | 3000 | fresh | OTFFT-avx2 | nocopy | 0.930 | scatter faster, contiguous faster |
| real | 3000 | fresh | PocketFFT | nocopy | 1.000 | scatter same, contiguous same |
| real | 3000 | resident | OTFFT-avx2 | nocopy | 0.938 | scatter faster, contiguous faster |
| real | 3000 | resident | PocketFFT | nocopy | 1.000 | scatter same, contiguous same |
| real | 4096 | fresh | OTFFT-avx2 | nocopy | 0.892 | scatter faster, contiguous faster |
| real | 4096 | fresh | PocketFFT | nocopy | 1.004 | scatter same, contiguous same |
| real | 4096 | resident | OTFFT-avx2 | nocopy | 0.870 | scatter faster, contiguous faster |
| real | 4096 | resident | PocketFFT | nocopy | 1.002 | scatter same, contiguous same |
| real | 8192 | fresh | OTFFT-avx2 | nocopy | 1.004 | scatter same, contiguous same |
| real | 8192 | fresh | PocketFFT | nocopy | 1.001 | scatter same, contiguous same |
| real | 8192 | resident | OTFFT-avx2 | nocopy | 1.004 | scatter same, contiguous same |
| real | 8192 | resident | PocketFFT | nocopy | 1.000 | scatter same, contiguous same |
| real | 10080 | fresh | OTFFT-avx2 | nocopy | 0.936 | scatter faster, contiguous faster |
| real | 10080 | fresh | PocketFFT | nocopy | 1.001 | scatter same, contiguous same |
| real | 10080 | resident | OTFFT-avx2 | nocopy | 0.933 | scatter faster, contiguous faster |
| real | 10080 | resident | PocketFFT | nocopy | 0.998 | scatter same, contiguous same |
| real | 16384 | fresh | OTFFT-avx2 | nocopy | 0.895 | scatter faster, contiguous faster |
| real | 16384 | fresh | PocketFFT | nocopy | 1.004 | scatter same, contiguous same |
| real | 16384 | resident | OTFFT-avx2 | nocopy | 0.887 | scatter faster, contiguous faster |
| real | 16384 | resident | PocketFFT | nocopy | 0.999 | scatter same, contiguous same |
| real | 32768 | fresh | OTFFT-avx2 | nocopy | 0.998 | scatter same, contiguous same |
| real | 32768 | fresh | PocketFFT | nocopy | 1.000 | scatter same, contiguous same |
| real | 32768 | resident | OTFFT-avx2 | nocopy | 1.000 | scatter same, contiguous same |
| real | 32768 | resident | PocketFFT | nocopy | 0.999 | scatter same, contiguous same |
| real | 65536 | fresh | OTFFT-avx2 | nocopy | 1.023 | scatter same, contiguous unclear |
| real | 65536 | fresh | PocketFFT | nocopy | 0.999 | scatter same, contiguous same |
| real | 65536 | resident | OTFFT-avx2 | nocopy | 1.020 | scatter same, contiguous unclear |
| real | 65536 | resident | PocketFFT | nocopy | 1.002 | scatter same, contiguous same |

