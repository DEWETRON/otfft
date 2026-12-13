Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.04) | 0.00 (1.11) | 0.977 | 0.961 - 0.984 | 0.94 | 5 | same |
| dct | 2 | fresh | PocketFFT | final | 20/20 | 0.00 (1.09) | 0.00 (1.03) | 1.021 | 1.010 - 1.037 | 0.15 | 6 | unclear |
| dct | 2 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.15) | 0.00 (1.12) | 1.133 | 1.070 - 1.143 | 0.04 | 36 | slower |
| dct | 2 | resident | PocketFFT | final | 20/20 | 0.00 (1.08) | 0.00 (1.05) | 1.030 | 1.012 - 1.041 | 0.09 | 7 | unclear |
| dct | 4 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.04) | 0.00 (1.15) | 0.976 | 0.966 - 0.982 | 0.95 | 3 | same |
| dct | 4 | fresh | PocketFFT | final | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 1.005 | 0.993 - 1.013 | 0.46 | 4 | same |
| dct | 4 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 0.971 | 0.965 - 0.975 | 0.99 | 2 | same |
| dct | 4 | resident | PocketFFT | final | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 0.999 | 0.991 - 1.007 | 0.51 | 3 | same |
| dct | 8 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.04) | 0.00 (1.12) | 0.807 | 0.802 - 0.815 | 1.00 | 3 | faster |
| dct | 8 | fresh | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.001 | 0.998 - 1.007 | 0.42 | 2 | same |
| dct | 8 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.14) | 0.00 (1.06) | 1.004 | 1.000 - 1.011 | 0.31 | 2 | same |
| dct | 8 | resident | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.04) | 0.999 | 0.995 - 1.003 | 0.54 | 2 | same |
| dct | 16 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.08) | 0.814 | 0.812 - 0.819 | 1.00 | 2 | faster |
| dct | 16 | fresh | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.001 | 0.993 - 1.006 | 0.51 | 2 | same |
| dct | 16 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.09) | 0.00 (1.08) | 0.994 | 0.991 - 1.000 | 0.74 | 2 | same |
| dct | 16 | resident | PocketFFT | final | 20/20 | 0.00 (1.06) | 0.00 (1.02) | 0.999 | 0.993 - 1.006 | 0.54 | 2 | same |
| dct | 32 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.861 | 0.858 - 0.864 | 1.00 | 2 | faster |
| dct | 32 | fresh | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.000 | 0.996 - 1.005 | 0.46 | 2 | same |
| dct | 32 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.02) | 0.944 | 0.942 - 0.947 | 1.00 | 2 | faster |
| dct | 32 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.001 | 0.995 - 1.005 | 0.47 | 2 | same |
| dct | 64 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.05) | 0.971 | 0.964 - 0.976 | 0.97 | 2 | same |
| dct | 64 | fresh | PocketFFT | final | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 1.004 | 1.000 - 1.008 | 0.36 | 2 | same |
| dct | 64 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 1.002 | 0.996 - 1.006 | 0.41 | 2 | same |
| dct | 64 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.005 | 0.998 - 1.012 | 0.31 | 2 | same |
| dct | 128 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.864 | 0.860 - 0.867 | 1.00 | 2 | faster |
| dct | 128 | fresh | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.004 | 0.999 - 1.008 | 0.29 | 2 | same |
| dct | 128 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.947 | 0.943 - 0.952 | 1.00 | 2 | faster |
| dct | 128 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.007 | 0.999 - 1.014 | 0.28 | 2 | same |
| dct | 256 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.924 | 0.920 - 0.925 | 1.00 | 2 | faster |
| dct | 256 | fresh | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.006 | 1.004 - 1.010 | 0.12 | 2 | same |
| dct | 256 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.949 | 0.944 - 0.953 | 1.00 | 2 | faster |
| dct | 256 | resident | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.04) | 1.006 | 1.001 - 1.008 | 0.26 | 2 | same |
| dct | 480 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.01) | 0.00 (1.03) | 0.962 | 0.959 - 0.968 | 1.00 | 2 | same |
| dct | 480 | fresh | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.009 | 1.004 - 1.013 | 0.23 | 2 | same |
| dct | 480 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.01) | 0.00 (1.02) | 0.951 | 0.948 - 0.954 | 1.00 | 2 | unclear |
| dct | 480 | resident | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.010 | 1.005 - 1.014 | 0.14 | 2 | same |
| dct | 512 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.957 | 0.954 - 0.961 | 1.00 | 2 | same |
| dct | 512 | fresh | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.003 | 0.999 - 1.006 | 0.38 | 2 | same |
| dct | 512 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.01) | 0.960 | 0.958 - 0.963 | 1.00 | 2 | same |
| dct | 512 | resident | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.000 | 0.996 - 1.004 | 0.52 | 2 | same |
| dct | 1000 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.963 | 0.961 - 0.966 | 1.00 | 2 | same |
| dct | 1000 | fresh | PocketFFT | final | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.004 | 1.001 - 1.006 | 0.23 | 2 | same |
| dct | 1000 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.968 | 0.965 - 0.970 | 1.00 | 2 | same |
| dct | 1000 | resident | PocketFFT | final | 20/20 | 0.01 (1.02) | 0.01 (1.03) | 1.003 | 1.000 - 1.005 | 0.32 | 2 | same |
| dct | 1024 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.964 | 0.960 - 0.972 | 1.00 | 2 | same |
| dct | 1024 | fresh | PocketFFT | final | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.005 | 1.002 - 1.008 | 0.26 | 2 | same |
| dct | 1024 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.961 | 0.958 - 0.964 | 1.00 | 2 | same |
| dct | 1024 | resident | PocketFFT | final | 20/20 | 0.01 (1.03) | 0.01 (1.02) | 1.004 | 0.999 - 1.007 | 0.41 | 2 | same |
| dct | 2048 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.985 | 0.980 - 0.989 | 1.00 | 2 | same |
| dct | 2048 | fresh | PocketFFT | final | 20/20 | 0.01 (1.02) | 0.01 (1.01) | 0.999 | 0.996 - 1.003 | 0.58 | 2 | same |
| dct | 2048 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.978 | 0.975 - 0.982 | 1.00 | 2 | same |
| dct | 2048 | resident | PocketFFT | final | 20/20 | 0.01 (1.03) | 0.01 (1.02) | 0.996 | 0.993 - 1.004 | 0.61 | 2 | same |
| dct | 3000 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.01) | 0.01 (1.02) | 0.954 | 0.952 - 0.956 | 1.00 | 2 | same |
| dct | 3000 | fresh | PocketFFT | final | 20/20 | 0.02 (1.02) | 0.02 (1.01) | 1.002 | 0.999 - 1.005 | 0.38 | 2 | same |
| dct | 3000 | resident | OTFFT-avx2 | final | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.951 | 0.948 - 0.955 | 1.00 | 2 | unclear |
| dct | 3000 | resident | PocketFFT | final | 20/20 | 0.02 (1.02) | 0.02 (1.01) | 1.000 | 0.998 - 1.003 | 0.47 | 2 | same |
| dct | 4096 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.942 | 0.938 - 0.946 | 1.00 | 2 | faster |
| dct | 4096 | fresh | PocketFFT | final | 20/20 | 0.03 (1.02) | 0.03 (1.02) | 0.999 | 0.997 - 1.001 | 0.59 | 2 | same |
| dct | 4096 | resident | OTFFT-avx2 | final | 20/20 | 0.01 (1.02) | 0.01 (1.01) | 0.939 | 0.936 - 0.942 | 1.00 | 2 | faster |
| dct | 4096 | resident | PocketFFT | final | 20/20 | 0.03 (1.02) | 0.03 (1.02) | 1.001 | 0.998 - 1.003 | 0.46 | 2 | same |
| dct | 8192 | fresh | OTFFT-avx2 | final | 20/20 | 0.02 (1.01) | 0.02 (1.03) | 0.999 | 0.994 - 1.002 | 0.58 | 2 | same |
| dct | 8192 | fresh | PocketFFT | final | 20/20 | 0.06 (1.01) | 0.06 (1.02) | 1.000 | 0.998 - 1.002 | 0.51 | 2 | same |
| dct | 8192 | resident | OTFFT-avx2 | final | 20/20 | 0.02 (1.02) | 0.02 (1.03) | 1.000 | 0.997 - 1.005 | 0.44 | 2 | same |
| dct | 8192 | resident | PocketFFT | final | 20/20 | 0.05 (1.02) | 0.05 (1.01) | 1.000 | 0.997 - 1.002 | 0.56 | 2 | same |
| dct | 10080 | fresh | OTFFT-avx2 | final | 20/20 | 0.02 (1.02) | 0.02 (1.05) | 0.951 | 0.948 - 0.954 | 1.00 | 2 | unclear |
| dct | 10080 | fresh | PocketFFT | final | 20/20 | 0.12 (1.02) | 0.12 (1.02) | 1.001 | 0.997 - 1.003 | 0.49 | 2 | same |
| dct | 10080 | resident | OTFFT-avx2 | final | 20/20 | 0.02 (1.05) | 0.02 (1.04) | 0.951 | 0.949 - 0.954 | 1.00 | 2 | unclear |
| dct | 10080 | resident | PocketFFT | final | 20/20 | 0.12 (1.01) | 0.12 (1.01) | 1.000 | 0.997 - 1.002 | 0.58 | 2 | same |
| dct | 16384 | fresh | OTFFT-avx2 | final | 20/20 | 0.04 (1.02) | 0.04 (1.04) | 0.854 | 0.852 - 0.858 | 1.00 | 2 | faster |
| dct | 16384 | fresh | PocketFFT | final | 20/20 | 0.24 (1.02) | 0.24 (1.04) | 1.006 | 1.002 - 1.009 | 0.20 | 2 | same |
| dct | 16384 | resident | OTFFT-avx2 | final | 20/20 | 0.04 (1.05) | 0.04 (1.06) | 0.852 | 0.847 - 0.854 | 1.00 | 2 | faster |
| dct | 16384 | resident | PocketFFT | final | 20/20 | 0.24 (1.01) | 0.24 (1.02) | 1.000 | 0.998 - 1.003 | 0.50 | 2 | same |
| dct | 32768 | fresh | OTFFT-avx2 | final | 20/20 | 0.09 (1.06) | 0.09 (1.08) | 1.004 | 0.995 - 1.009 | 0.43 | 2 | same |
| dct | 32768 | fresh | PocketFFT | final | 20/20 | 0.59 (1.01) | 0.59 (1.02) | 1.000 | 0.996 - 1.002 | 0.59 | 2 | same |
| dct | 32768 | resident | OTFFT-avx2 | final | 20/20 | 0.09 (1.07) | 0.09 (1.08) | 1.003 | 0.996 - 1.015 | 0.41 | 3 | same |
| dct | 32768 | resident | PocketFFT | final | 20/20 | 0.58 (1.01) | 0.58 (1.03) | 0.999 | 0.996 - 1.002 | 0.59 | 2 | same |
| dct | 65536 | fresh | OTFFT-avx2 | final | 20/20 | 0.26 (1.18) | 0.26 (1.21) | 0.998 | 0.972 - 1.028 | 0.49 | 26 | same |
| dct | 65536 | fresh | PocketFFT | final | 20/20 | 1.16 (1.04) | 1.16 (1.04) | 1.001 | 0.997 - 1.005 | 0.48 | 2 | same |
| dct | 65536 | resident | OTFFT-avx2 | final | 20/20 | 0.25 (1.19) | 0.25 (1.22) | 0.989 | 0.960 - 1.025 | 0.53 | 35 | same |
| dct | 65536 | resident | PocketFFT | final | 20/20 | 1.15 (1.02) | 1.15 (1.03) | 1.002 | 0.997 - 1.006 | 0.46 | 2 | same |
| real | 2 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.28) | 0.00 (1.29) | 0.846 | 0.823 - 0.856 | 0.91 | 13 | faster |
| real | 2 | fresh | PocketFFT | final | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 1.000 | 0.986 - 1.009 | 0.57 | 5 | same |
| real | 2 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.24) | 0.00 (1.35) | 0.884 | 0.842 - 0.933 | 0.86 | 86 | faster |
| real | 2 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 1.006 | 0.995 - 1.018 | 0.38 | 5 | same |
| real | 4 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 1.019 | 1.012 - 1.025 | 0.03 | 2 | same |
| real | 4 | fresh | PocketFFT | final | 20/20 | 0.00 (1.08) | 0.00 (1.09) | 0.988 | 0.958 - 1.013 | 0.65 | 26 | same |
| real | 4 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.030 | 1.022 - 1.037 | 0.00 | 2 | unclear |
| real | 4 | resident | PocketFFT | final | 20/20 | 0.00 (1.09) | 0.00 (1.10) | 0.976 | 0.960 - 1.028 | 0.55 | 38 | same |
| real | 8 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 1.022 | 1.022 - 1.034 | 0.00 | 2 | unclear |
| real | 8 | fresh | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 0.999 | 0.993 - 1.006 | 0.52 | 2 | same |
| real | 8 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.04) | 0.00 (1.12) | 1.026 | 1.019 - 1.036 | 0.00 | 3 | unclear |
| real | 8 | resident | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.006 | 1.000 - 1.008 | 0.32 | 2 | same |
| real | 16 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.09) | 0.00 (1.08) | 1.008 | 1.004 - 1.017 | 0.17 | 2 | same |
| real | 16 | fresh | PocketFFT | final | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 1.001 | 0.991 - 1.011 | 0.48 | 4 | same |
| real | 16 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.15) | 0.00 (1.17) | 1.000 | 0.995 - 1.007 | 0.46 | 2 | same |
| real | 16 | resident | PocketFFT | final | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 0.995 | 0.985 - 1.007 | 0.56 | 5 | same |
| real | 32 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.15) | 0.00 (1.10) | 0.920 | 0.893 - 0.926 | 0.98 | 11 | faster |
| real | 32 | fresh | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.003 | 0.998 - 1.009 | 0.35 | 2 | same |
| real | 32 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.18) | 0.00 (1.04) | 0.907 | 0.904 - 0.913 | 1.00 | 2 | faster |
| real | 32 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.001 | 0.996 - 1.005 | 0.46 | 2 | same |
| real | 64 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.04) | 1.005 | 0.995 - 1.009 | 0.41 | 2 | same |
| real | 64 | fresh | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.05) | 0.999 | 0.992 - 1.005 | 0.54 | 2 | same |
| real | 64 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.08) | 0.00 (1.03) | 1.015 | 1.000 - 1.023 | 0.27 | 5 | same |
| real | 64 | resident | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.001 | 0.994 - 1.005 | 0.51 | 2 | same |
| real | 128 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.834 | 0.829 - 0.841 | 1.00 | 2 | faster |
| real | 128 | fresh | PocketFFT | final | 20/20 | 0.00 (1.05) | 0.00 (1.03) | 0.995 | 0.989 - 1.002 | 0.64 | 2 | same |
| real | 128 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.04) | 0.916 | 0.910 - 0.920 | 1.00 | 2 | faster |
| real | 128 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.000 | 0.995 - 1.006 | 0.51 | 2 | same |
| real | 256 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.04) | 0.890 | 0.886 - 0.893 | 1.00 | 2 | faster |
| real | 256 | fresh | PocketFFT | final | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 0.999 | 0.994 - 1.005 | 0.50 | 2 | same |
| real | 256 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.925 | 0.919 - 0.928 | 1.00 | 2 | faster |
| real | 256 | resident | PocketFFT | final | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 1.000 | 0.986 - 1.004 | 0.62 | 3 | same |
| real | 480 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.05) | 0.964 | 0.959 - 0.969 | 1.00 | 2 | same |
| real | 480 | fresh | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 1.008 | 1.003 - 1.014 | 0.20 | 2 | same |
| real | 480 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.05) | 0.941 | 0.934 - 0.944 | 1.00 | 2 | faster |
| real | 480 | resident | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.009 | 1.005 - 1.012 | 0.11 | 2 | same |
| real | 512 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.941 | 0.937 - 0.946 | 1.00 | 2 | faster |
| real | 512 | fresh | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.003 | 0.998 - 1.009 | 0.35 | 2 | same |
| real | 512 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.934 | 0.929 - 0.937 | 1.00 | 2 | faster |
| real | 512 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.001 | 0.997 - 1.006 | 0.39 | 2 | same |
| real | 1000 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.962 | 0.959 - 0.967 | 1.00 | 2 | same |
| real | 1000 | fresh | PocketFFT | final | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.003 | 0.999 - 1.006 | 0.34 | 2 | same |
| real | 1000 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.01) | 0.00 (1.02) | 0.957 | 0.951 - 0.961 | 1.00 | 2 | same |
| real | 1000 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.17) | 1.001 | 0.999 - 1.005 | 0.35 | 2 | same |
| real | 1024 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.950 | 0.946 - 0.955 | 1.00 | 2 | faster |
| real | 1024 | fresh | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.000 | 0.995 - 1.004 | 0.49 | 2 | same |
| real | 1024 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.949 | 0.944 - 0.955 | 1.00 | 2 | faster |
| real | 1024 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.002 | 0.996 - 1.005 | 0.45 | 2 | same |
| real | 2048 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.01) | 0.939 | 0.935 - 0.945 | 1.00 | 2 | faster |
| real | 2048 | fresh | PocketFFT | final | 20/20 | 0.01 (1.03) | 0.01 (1.20) | 1.003 | 0.995 - 1.006 | 0.46 | 2 | same |
| real | 2048 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.934 | 0.931 - 0.939 | 1.00 | 2 | faster |
| real | 2048 | resident | PocketFFT | final | 20/20 | 0.01 (1.03) | 0.01 (1.22) | 1.000 | 0.995 - 1.005 | 0.52 | 2 | same |
| real | 3000 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.02) | 0.00 (1.02) | 0.932 | 0.930 - 0.936 | 1.00 | 2 | faster |
| real | 3000 | fresh | PocketFFT | final | 20/20 | 0.01 (1.02) | 0.01 (1.03) | 1.003 | 1.000 - 1.005 | 0.29 | 2 | same |
| real | 3000 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.01) | 0.00 (1.02) | 0.937 | 0.935 - 0.941 | 1.00 | 2 | faster |
| real | 3000 | resident | PocketFFT | final | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.001 | 0.998 - 1.005 | 0.36 | 2 | same |
| real | 4096 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.02) | 0.00 (1.02) | 0.891 | 0.887 - 0.894 | 1.00 | 2 | faster |
| real | 4096 | fresh | PocketFFT | final | 20/20 | 0.02 (1.02) | 0.02 (1.01) | 1.002 | 0.999 - 1.005 | 0.41 | 2 | same |
| real | 4096 | resident | OTFFT-avx2 | final | 20/20 | 0.01 (1.02) | 0.00 (1.02) | 0.871 | 0.867 - 0.874 | 1.00 | 2 | faster |
| real | 4096 | resident | PocketFFT | final | 20/20 | 0.02 (1.03) | 0.02 (1.01) | 0.998 | 0.994 - 1.000 | 0.64 | 2 | same |
| real | 8192 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.02) | 0.01 (1.03) | 0.998 | 0.995 - 1.004 | 0.55 | 2 | same |
| real | 8192 | fresh | PocketFFT | final | 20/20 | 0.08 (1.04) | 0.08 (1.02) | 0.997 | 0.989 - 1.001 | 0.69 | 2 | same |
| real | 8192 | resident | OTFFT-avx2 | final | 20/20 | 0.01 (1.01) | 0.01 (1.02) | 1.001 | 0.995 - 1.004 | 0.52 | 2 | same |
| real | 8192 | resident | PocketFFT | final | 20/20 | 0.07 (1.04) | 0.07 (1.03) | 0.997 | 0.994 - 0.999 | 0.70 | 2 | same |
| real | 10080 | fresh | OTFFT-avx2 | final | 20/20 | 0.02 (1.03) | 0.02 (1.02) | 0.938 | 0.934 - 0.941 | 1.00 | 2 | faster |
| real | 10080 | fresh | PocketFFT | final | 20/20 | 0.08 (1.03) | 0.08 (1.03) | 1.002 | 0.998 - 1.005 | 0.41 | 2 | same |
| real | 10080 | resident | OTFFT-avx2 | final | 20/20 | 0.02 (1.02) | 0.02 (1.02) | 0.934 | 0.931 - 0.938 | 1.00 | 2 | faster |
| real | 10080 | resident | PocketFFT | final | 20/20 | 0.07 (1.03) | 0.07 (1.04) | 1.000 | 0.994 - 1.006 | 0.51 | 2 | same |
| real | 16384 | fresh | OTFFT-avx2 | final | 20/20 | 0.03 (1.03) | 0.03 (1.02) | 0.893 | 0.888 - 0.898 | 1.00 | 2 | faster |
| real | 16384 | fresh | PocketFFT | final | 20/20 | 0.20 (1.03) | 0.20 (1.02) | 1.002 | 0.999 - 1.007 | 0.35 | 2 | same |
| real | 16384 | resident | OTFFT-avx2 | final | 20/20 | 0.03 (1.02) | 0.02 (1.02) | 0.888 | 0.883 - 0.891 | 1.00 | 2 | faster |
| real | 16384 | resident | PocketFFT | final | 20/20 | 0.19 (1.04) | 0.19 (1.01) | 0.999 | 0.995 - 1.002 | 0.60 | 2 | same |
| real | 32768 | fresh | OTFFT-avx2 | final | 20/20 | 0.06 (1.03) | 0.06 (1.06) | 0.996 | 0.992 - 0.999 | 0.71 | 2 | same |
| real | 32768 | fresh | PocketFFT | final | 20/20 | 0.51 (1.05) | 0.51 (1.02) | 0.997 | 0.993 - 1.002 | 0.60 | 2 | same |
| real | 32768 | resident | OTFFT-avx2 | final | 20/20 | 0.06 (1.07) | 0.06 (1.03) | 0.996 | 0.991 - 1.001 | 0.66 | 2 | same |
| real | 32768 | resident | PocketFFT | final | 20/20 | 0.50 (1.02) | 0.50 (1.01) | 0.998 | 0.995 - 1.002 | 0.63 | 2 | same |
| real | 65536 | fresh | OTFFT-avx2 | final | 20/20 | 0.17 (1.06) | 0.17 (1.04) | 0.992 | 0.983 - 1.005 | 0.59 | 4 | same |
| real | 65536 | fresh | PocketFFT | final | 20/20 | 1.01 (1.02) | 1.01 (1.04) | 0.999 | 0.996 - 1.002 | 0.53 | 2 | same |
| real | 65536 | resident | OTFFT-avx2 | final | 20/20 | 0.17 (1.08) | 0.16 (1.07) | 0.997 | 0.981 - 1.010 | 0.59 | 7 | same |
| real | 65536 | resident | PocketFFT | final | 20/20 | 1.00 (1.02) | 1.00 (1.03) | 1.000 | 0.998 - 1.002 | 0.47 | 2 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.07) | 0.00 (1.18) | 0.979 | 0.972 - 0.990 | 0.79 | 3 | same |
| dct | 2 | fresh | PocketFFT | final | 20/20 | 0.00 (1.09) | 0.00 (1.05) | 1.025 | 1.002 - 1.041 | 0.23 | 13 | unclear |
| dct | 2 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.15) | 0.00 (1.02) | 1.139 | 1.130 - 1.143 | 0.03 | 2 | slower |
| dct | 2 | resident | PocketFFT | final | 20/20 | 0.00 (1.06) | 0.00 (1.04) | 1.035 | 1.021 - 1.045 | 0.06 | 5 | slower |
| dct | 4 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.12) | 0.968 | 0.964 - 0.978 | 0.94 | 2 | same |
| dct | 4 | fresh | PocketFFT | final | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.998 | 0.993 - 1.006 | 0.51 | 2 | same |
| dct | 4 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.15) | 0.969 | 0.960 - 0.975 | 0.95 | 2 | same |
| dct | 4 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 0.998 | 0.990 - 1.005 | 0.61 | 2 | same |
| dct | 8 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.04) | 0.00 (1.15) | 0.804 | 0.800 - 0.811 | 1.00 | 2 | faster |
| dct | 8 | fresh | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.000 | 0.996 - 1.004 | 0.46 | 2 | same |
| dct | 8 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.09) | 0.00 (1.13) | 1.004 | 1.000 - 1.008 | 0.34 | 2 | same |
| dct | 8 | resident | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.001 | 0.997 - 1.005 | 0.48 | 2 | same |
| dct | 16 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.01) | 0.00 (1.01) | 0.814 | 0.810 - 0.815 | 1.00 | 2 | faster |
| dct | 16 | fresh | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.04) | 0.999 | 0.992 - 1.006 | 0.50 | 2 | same |
| dct | 16 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.996 | 0.991 - 0.999 | 0.75 | 2 | same |
| dct | 16 | resident | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.997 | 0.994 - 1.001 | 0.62 | 2 | same |
| dct | 32 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 0.861 | 0.858 - 0.866 | 1.00 | 2 | faster |
| dct | 32 | fresh | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.001 | 0.997 - 1.007 | 0.42 | 2 | same |
| dct | 32 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.07) | 0.00 (1.03) | 0.942 | 0.939 - 0.949 | 1.00 | 2 | faster |
| dct | 32 | resident | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.999 | 0.995 - 1.005 | 0.54 | 2 | same |
| dct | 64 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 0.960 | 0.955 - 0.963 | 0.99 | 2 | same |
| dct | 64 | fresh | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.000 | 0.992 - 1.005 | 0.61 | 2 | same |
| dct | 64 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.04) | 1.004 | 0.995 - 1.010 | 0.40 | 2 | same |
| dct | 64 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.999 | 0.994 - 1.006 | 0.52 | 2 | same |
| dct | 128 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.859 | 0.856 - 0.861 | 1.00 | 2 | faster |
| dct | 128 | fresh | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.009 | 1.004 - 1.013 | 0.17 | 2 | same |
| dct | 128 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.947 | 0.944 - 0.951 | 1.00 | 2 | faster |
| dct | 128 | resident | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.007 | 1.000 - 1.011 | 0.25 | 2 | same |
| dct | 256 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.01) | 0.918 | 0.917 - 0.922 | 1.00 | 2 | faster |
| dct | 256 | fresh | PocketFFT | final | 20/20 | 0.00 (1.55) | 0.00 (1.02) | 1.003 | 0.998 - 1.006 | 0.38 | 2 | same |
| dct | 256 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.43) | 0.00 (1.02) | 0.946 | 0.944 - 0.950 | 1.00 | 2 | faster |
| dct | 256 | resident | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.004 | 1.000 - 1.008 | 0.32 | 2 | same |
| dct | 480 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.961 | 0.959 - 0.967 | 1.00 | 2 | same |
| dct | 480 | fresh | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.006 | 1.001 - 1.010 | 0.23 | 2 | same |
| dct | 480 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.950 | 0.947 - 0.957 | 1.00 | 2 | unclear |
| dct | 480 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.007 | 1.003 - 1.015 | 0.18 | 2 | same |
| dct | 512 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.958 | 0.955 - 0.963 | 1.00 | 2 | same |
| dct | 512 | fresh | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.004 | 0.999 - 1.009 | 0.31 | 2 | same |
| dct | 512 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.01) | 0.00 (1.02) | 0.961 | 0.956 - 0.964 | 1.00 | 2 | same |
| dct | 512 | resident | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.004 | 1.000 - 1.008 | 0.33 | 2 | same |
| dct | 1000 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.01) | 0.964 | 0.960 - 0.967 | 1.00 | 2 | same |
| dct | 1000 | fresh | PocketFFT | final | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.002 | 0.998 - 1.005 | 0.38 | 2 | same |
| dct | 1000 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.969 | 0.964 - 0.971 | 1.00 | 2 | same |
| dct | 1000 | resident | PocketFFT | final | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.004 | 0.999 - 1.008 | 0.32 | 2 | same |
| dct | 1024 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.964 | 0.960 - 0.971 | 1.00 | 2 | same |
| dct | 1024 | fresh | PocketFFT | final | 20/20 | 0.01 (1.02) | 0.01 (1.01) | 1.002 | 0.995 - 1.006 | 0.45 | 2 | same |
| dct | 1024 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.961 | 0.956 - 0.965 | 1.00 | 2 | same |
| dct | 1024 | resident | PocketFFT | final | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.003 | 0.998 - 1.009 | 0.38 | 2 | same |
| dct | 2048 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.981 | 0.978 - 0.986 | 0.99 | 2 | same |
| dct | 2048 | fresh | PocketFFT | final | 20/20 | 0.01 (1.03) | 0.01 (1.02) | 0.997 | 0.993 - 1.000 | 0.67 | 2 | same |
| dct | 2048 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.976 | 0.973 - 0.980 | 1.00 | 2 | same |
| dct | 2048 | resident | PocketFFT | final | 20/20 | 0.01 (1.02) | 0.01 (1.01) | 0.996 | 0.992 - 1.003 | 0.65 | 2 | same |
| dct | 3000 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.01) | 0.01 (1.02) | 0.952 | 0.948 - 0.956 | 1.00 | 2 | unclear |
| dct | 3000 | fresh | PocketFFT | final | 20/20 | 0.02 (1.02) | 0.02 (1.01) | 1.004 | 1.000 - 1.006 | 0.34 | 2 | same |
| dct | 3000 | resident | OTFFT-avx2 | final | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.952 | 0.950 - 0.956 | 1.00 | 2 | unclear |
| dct | 3000 | resident | PocketFFT | final | 20/20 | 0.02 (1.02) | 0.02 (1.02) | 1.004 | 0.999 - 1.007 | 0.33 | 2 | same |
| dct | 4096 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.03) | 0.01 (1.02) | 0.943 | 0.937 - 0.947 | 1.00 | 2 | faster |
| dct | 4096 | fresh | PocketFFT | final | 20/20 | 0.03 (1.02) | 0.03 (1.01) | 0.999 | 0.996 - 1.003 | 0.53 | 2 | same |
| dct | 4096 | resident | OTFFT-avx2 | final | 20/20 | 0.01 (1.03) | 0.01 (1.01) | 0.940 | 0.934 - 0.941 | 1.00 | 2 | faster |
| dct | 4096 | resident | PocketFFT | final | 20/20 | 0.03 (1.02) | 0.03 (1.01) | 0.998 | 0.996 - 1.002 | 0.58 | 2 | same |
| dct | 8192 | fresh | OTFFT-avx2 | final | 20/20 | 0.02 (1.03) | 0.02 (1.02) | 0.998 | 0.993 - 1.004 | 0.57 | 2 | same |
| dct | 8192 | fresh | PocketFFT | final | 20/20 | 0.06 (1.03) | 0.06 (1.02) | 0.999 | 0.996 - 1.004 | 0.52 | 2 | same |
| dct | 8192 | resident | OTFFT-avx2 | final | 20/20 | 0.02 (1.04) | 0.02 (1.02) | 0.997 | 0.993 - 1.001 | 0.61 | 2 | same |
| dct | 8192 | resident | PocketFFT | final | 20/20 | 0.05 (1.03) | 0.05 (1.02) | 1.003 | 0.997 - 1.006 | 0.43 | 2 | same |
| dct | 10080 | fresh | OTFFT-avx2 | final | 20/20 | 0.02 (1.03) | 0.02 (1.03) | 0.954 | 0.948 - 0.958 | 1.00 | 2 | unclear |
| dct | 10080 | fresh | PocketFFT | final | 20/20 | 0.12 (1.03) | 0.12 (1.03) | 1.003 | 0.999 - 1.007 | 0.33 | 2 | same |
| dct | 10080 | resident | OTFFT-avx2 | final | 20/20 | 0.02 (1.04) | 0.02 (1.02) | 0.952 | 0.948 - 0.958 | 1.00 | 2 | unclear |
| dct | 10080 | resident | PocketFFT | final | 20/20 | 0.12 (1.03) | 0.12 (1.02) | 1.001 | 0.996 - 1.005 | 0.45 | 2 | same |
| dct | 16384 | fresh | OTFFT-avx2 | final | 20/20 | 0.04 (1.04) | 0.04 (1.06) | 0.857 | 0.853 - 0.862 | 1.00 | 2 | faster |
| dct | 16384 | fresh | PocketFFT | final | 20/20 | 0.24 (1.02) | 0.24 (1.02) | 1.007 | 1.002 - 1.012 | 0.20 | 2 | same |
| dct | 16384 | resident | OTFFT-avx2 | final | 20/20 | 0.04 (1.04) | 0.04 (1.06) | 0.853 | 0.848 - 0.858 | 1.00 | 2 | faster |
| dct | 16384 | resident | PocketFFT | final | 20/20 | 0.24 (1.01) | 0.24 (1.02) | 1.000 | 0.998 - 1.003 | 0.49 | 2 | same |
| dct | 32768 | fresh | OTFFT-avx2 | final | 20/20 | 0.09 (1.03) | 0.09 (1.03) | 0.996 | 0.994 - 1.002 | 0.60 | 2 | same |
| dct | 32768 | fresh | PocketFFT | final | 20/20 | 0.58 (1.03) | 0.59 (1.02) | 1.003 | 1.000 - 1.005 | 0.32 | 2 | same |
| dct | 32768 | resident | OTFFT-avx2 | final | 20/20 | 0.09 (1.05) | 0.09 (1.05) | 0.999 | 0.993 - 1.006 | 0.49 | 2 | same |
| dct | 32768 | resident | PocketFFT | final | 20/20 | 0.57 (1.02) | 0.57 (1.02) | 1.001 | 0.998 - 1.003 | 0.41 | 2 | same |
| dct | 65536 | fresh | OTFFT-avx2 | final | 20/20 | 0.19 (1.07) | 0.19 (1.40) | 1.015 | 1.003 - 1.199 | 0.23 | 262 | unclear |
| dct | 65536 | fresh | PocketFFT | final | 20/20 | 1.16 (1.05) | 1.16 (1.02) | 1.000 | 0.997 - 1.004 | 0.44 | 2 | same |
| dct | 65536 | resident | OTFFT-avx2 | final | 20/20 | 0.18 (1.06) | 0.18 (1.42) | 1.011 | 1.000 - 1.200 | 0.27 | 273 | unclear |
| dct | 65536 | resident | PocketFFT | final | 20/20 | 1.15 (1.03) | 1.15 (1.02) | 0.997 | 0.991 - 1.000 | 0.64 | 2 | same |
| real | 2 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.14) | 0.00 (1.28) | 0.825 | 0.810 - 0.838 | 0.94 | 10 | faster |
| real | 2 | fresh | PocketFFT | final | 20/20 | 0.00 (1.05) | 0.00 (1.08) | 1.005 | 0.992 - 1.016 | 0.46 | 5 | same |
| real | 2 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.04) | 0.00 (1.29) | 0.873 | 0.832 - 0.897 | 0.85 | 46 | faster |
| real | 2 | resident | PocketFFT | final | 20/20 | 0.00 (1.04) | 0.00 (1.05) | 1.006 | 0.992 - 1.018 | 0.47 | 6 | same |
| real | 4 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.08) | 0.00 (1.04) | 1.012 | 1.003 - 1.019 | 0.15 | 2 | same |
| real | 4 | fresh | PocketFFT | final | 20/20 | 0.00 (1.08) | 0.00 (1.08) | 0.991 | 0.973 - 1.020 | 0.52 | 18 | same |
| real | 4 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.17) | 0.00 (1.03) | 1.030 | 1.022 - 1.037 | 0.05 | 2 | unclear |
| real | 4 | resident | PocketFFT | final | 20/20 | 0.00 (1.08) | 0.00 (1.09) | 1.008 | 0.978 - 1.030 | 0.46 | 22 | same |
| real | 8 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.15) | 0.00 (1.07) | 1.022 | 1.017 - 1.028 | 0.10 | 2 | same |
| real | 8 | fresh | PocketFFT | final | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 0.995 | 0.989 - 1.004 | 0.61 | 2 | same |
| real | 8 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.24) | 0.00 (1.13) | 1.019 | 1.013 - 1.032 | 0.14 | 4 | unclear |
| real | 8 | resident | PocketFFT | final | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 0.991 | 0.987 - 0.999 | 0.74 | 2 | same |
| real | 16 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.08) | 0.00 (1.02) | 1.004 | 1.000 - 1.013 | 0.28 | 2 | same |
| real | 16 | fresh | PocketFFT | final | 20/20 | 0.00 (1.07) | 0.00 (1.05) | 1.002 | 0.992 - 1.014 | 0.50 | 5 | same |
| real | 16 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.12) | 0.00 (1.02) | 0.993 | 0.990 - 1.002 | 0.63 | 2 | same |
| real | 16 | resident | PocketFFT | final | 20/20 | 0.00 (1.05) | 0.00 (1.03) | 1.005 | 0.996 - 1.016 | 0.35 | 4 | same |
| real | 32 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.12) | 0.00 (1.13) | 0.917 | 0.907 - 0.921 | 0.96 | 2 | faster |
| real | 32 | fresh | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.002 | 0.997 - 1.011 | 0.37 | 2 | same |
| real | 32 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.15) | 0.00 (1.04) | 0.911 | 0.901 - 0.916 | 1.00 | 3 | faster |
| real | 32 | resident | PocketFFT | final | 20/20 | 0.00 (1.01) | 0.00 (1.02) | 0.998 | 0.994 - 1.002 | 0.59 | 2 | same |
| real | 64 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 1.002 | 0.998 - 1.008 | 0.39 | 2 | same |
| real | 64 | fresh | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.003 | 0.993 - 1.008 | 0.48 | 2 | same |
| real | 64 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.012 | 1.007 - 1.017 | 0.19 | 2 | same |
| real | 64 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.995 | 0.987 - 1.004 | 0.61 | 3 | same |
| real | 128 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.04) | 0.831 | 0.828 - 0.835 | 1.00 | 2 | faster |
| real | 128 | fresh | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.004 | 0.997 - 1.009 | 0.36 | 2 | same |
| real | 128 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.03) | 0.919 | 0.913 - 0.924 | 1.00 | 2 | faster |
| real | 128 | resident | PocketFFT | final | 20/20 | 0.00 (1.02) | 0.00 (1.05) | 1.002 | 0.997 - 1.012 | 0.36 | 2 | same |
| real | 256 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.889 | 0.886 - 0.893 | 1.00 | 2 | faster |
| real | 256 | fresh | PocketFFT | final | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 1.006 | 0.994 - 1.010 | 0.44 | 3 | same |
| real | 256 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.928 | 0.921 - 0.930 | 1.00 | 2 | faster |
| real | 256 | resident | PocketFFT | final | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 1.000 | 0.992 - 1.008 | 0.46 | 3 | same |
| real | 480 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.07) | 0.963 | 0.958 - 0.966 | 0.95 | 2 | same |
| real | 480 | fresh | PocketFFT | final | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 1.009 | 1.005 - 1.013 | 0.17 | 2 | same |
| real | 480 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.938 | 0.934 - 0.940 | 1.00 | 2 | faster |
| real | 480 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.007 | 1.003 - 1.011 | 0.19 | 2 | same |
| real | 512 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.940 | 0.935 - 0.943 | 1.00 | 2 | faster |
| real | 512 | fresh | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.002 | 1.000 - 1.009 | 0.32 | 2 | same |
| real | 512 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.937 | 0.932 - 0.940 | 1.00 | 2 | faster |
| real | 512 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.003 | 1.000 - 1.010 | 0.28 | 2 | same |
| real | 1000 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.963 | 0.960 - 0.969 | 1.00 | 2 | same |
| real | 1000 | fresh | PocketFFT | final | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.005 | 1.001 - 1.009 | 0.28 | 2 | same |
| real | 1000 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.959 | 0.953 - 0.964 | 1.00 | 2 | same |
| real | 1000 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 1.004 | 1.001 - 1.011 | 0.27 | 2 | same |
| real | 1024 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.949 | 0.946 - 0.953 | 1.00 | 2 | faster |
| real | 1024 | fresh | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.003 | 0.997 - 1.008 | 0.36 | 2 | same |
| real | 1024 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.947 | 0.941 - 0.951 | 1.00 | 2 | faster |
| real | 1024 | resident | PocketFFT | final | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.999 | 0.993 - 1.004 | 0.53 | 2 | same |
| real | 2048 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.937 | 0.936 - 0.943 | 1.00 | 2 | faster |
| real | 2048 | fresh | PocketFFT | final | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.999 | 0.994 - 1.003 | 0.55 | 2 | same |
| real | 2048 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.01) | 0.00 (1.02) | 0.938 | 0.933 - 0.940 | 1.00 | 2 | faster |
| real | 2048 | resident | PocketFFT | final | 20/20 | 0.01 (1.03) | 0.01 (1.02) | 0.999 | 0.994 - 1.001 | 0.61 | 2 | same |
| real | 3000 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.02) | 0.00 (1.02) | 0.933 | 0.929 - 0.935 | 1.00 | 2 | faster |
| real | 3000 | fresh | PocketFFT | final | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.004 | 1.001 - 1.009 | 0.24 | 2 | same |
| real | 3000 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.941 | 0.935 - 0.943 | 1.00 | 2 | faster |
| real | 3000 | resident | PocketFFT | final | 20/20 | 0.01 (1.02) | 0.01 (1.01) | 1.005 | 1.000 - 1.009 | 0.27 | 2 | same |
| real | 4096 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.02) | 0.00 (1.03) | 0.890 | 0.885 - 0.896 | 1.00 | 2 | faster |
| real | 4096 | fresh | PocketFFT | final | 20/20 | 0.02 (1.03) | 0.02 (1.02) | 1.002 | 0.998 - 1.005 | 0.42 | 2 | same |
| real | 4096 | resident | OTFFT-avx2 | final | 20/20 | 0.01 (1.03) | 0.00 (1.03) | 0.870 | 0.864 - 0.874 | 1.00 | 2 | faster |
| real | 4096 | resident | PocketFFT | final | 20/20 | 0.02 (1.03) | 0.02 (1.02) | 0.999 | 0.996 - 1.006 | 0.45 | 2 | same |
| real | 8192 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.04) | 0.01 (1.02) | 1.001 | 0.995 - 1.007 | 0.44 | 2 | same |
| real | 8192 | fresh | PocketFFT | final | 20/20 | 0.08 (1.03) | 0.08 (1.03) | 1.000 | 0.997 - 1.005 | 0.48 | 2 | same |
| real | 8192 | resident | OTFFT-avx2 | final | 20/20 | 0.01 (1.04) | 0.01 (1.01) | 0.999 | 0.997 - 1.005 | 0.48 | 2 | same |
| real | 8192 | resident | PocketFFT | final | 20/20 | 0.07 (1.05) | 0.07 (1.02) | 1.000 | 0.997 - 1.003 | 0.49 | 2 | same |
| real | 10080 | fresh | OTFFT-avx2 | final | 20/20 | 0.02 (1.05) | 0.02 (1.02) | 0.934 | 0.925 - 0.938 | 1.00 | 2 | faster |
| real | 10080 | fresh | PocketFFT | final | 20/20 | 0.08 (1.02) | 0.08 (1.02) | 1.001 | 0.993 - 1.006 | 0.49 | 2 | same |
| real | 10080 | resident | OTFFT-avx2 | final | 20/20 | 0.02 (1.04) | 0.02 (1.03) | 0.930 | 0.925 - 0.938 | 1.00 | 2 | faster |
| real | 10080 | resident | PocketFFT | final | 20/20 | 0.07 (1.02) | 0.07 (1.02) | 1.000 | 0.995 - 1.004 | 0.53 | 2 | same |
| real | 16384 | fresh | OTFFT-avx2 | final | 20/20 | 0.03 (1.05) | 0.03 (1.05) | 0.895 | 0.888 - 0.902 | 1.00 | 2 | faster |
| real | 16384 | fresh | PocketFFT | final | 20/20 | 0.20 (1.02) | 0.20 (1.02) | 1.002 | 0.997 - 1.006 | 0.42 | 2 | same |
| real | 16384 | resident | OTFFT-avx2 | final | 20/20 | 0.03 (1.04) | 0.02 (1.05) | 0.885 | 0.880 - 0.891 | 1.00 | 2 | faster |
| real | 16384 | resident | PocketFFT | final | 20/20 | 0.19 (1.02) | 0.19 (1.02) | 0.999 | 0.995 - 1.004 | 0.57 | 2 | same |
| real | 32768 | fresh | OTFFT-avx2 | final | 20/20 | 0.06 (1.05) | 0.06 (1.04) | 0.992 | 0.980 - 1.002 | 0.66 | 4 | same |
| real | 32768 | fresh | PocketFFT | final | 20/20 | 0.51 (1.02) | 0.51 (1.02) | 1.001 | 0.997 - 1.005 | 0.43 | 2 | same |
| real | 32768 | resident | OTFFT-avx2 | final | 20/20 | 0.06 (1.07) | 0.06 (1.03) | 0.995 | 0.978 - 0.999 | 0.71 | 4 | same |
| real | 32768 | resident | PocketFFT | final | 20/20 | 0.50 (1.02) | 0.50 (1.01) | 1.003 | 0.997 - 1.005 | 0.43 | 2 | same |
| real | 65536 | fresh | OTFFT-avx2 | final | 20/20 | 0.13 (1.05) | 0.13 (1.46) | 1.034 | 0.990 - 1.361 | 0.39 | 831 | unclear |
| real | 65536 | fresh | PocketFFT | final | 20/20 | 1.02 (1.03) | 1.02 (1.04) | 0.997 | 0.994 - 1.003 | 0.61 | 2 | same |
| real | 65536 | resident | OTFFT-avx2 | final | 20/20 | 0.12 (1.06) | 0.12 (1.49) | 1.032 | 0.992 - 1.394 | 0.38 | 950 | unclear |
| real | 65536 | resident | PocketFFT | final | 20/20 | 1.00 (1.03) | 1.00 (1.06) | 1.000 | 0.997 - 1.003 | 0.50 | 2 | same |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | final | 0.978 | scatter same, contiguous same |
| dct | 2 | fresh | PocketFFT | final | 1.023 | scatter unclear, contiguous unclear |
| dct | 2 | resident | OTFFT-avx2 | final | 1.136 | scatter slower, contiguous slower |
| dct | 2 | resident | PocketFFT | final | 1.032 | scatter unclear, contiguous slower |
| dct | 4 | fresh | OTFFT-avx2 | final | 0.972 | scatter same, contiguous same |
| dct | 4 | fresh | PocketFFT | final | 1.001 | scatter same, contiguous same |
| dct | 4 | resident | OTFFT-avx2 | final | 0.970 | scatter same, contiguous same |
| dct | 4 | resident | PocketFFT | final | 0.998 | scatter same, contiguous same |
| dct | 8 | fresh | OTFFT-avx2 | final | 0.806 | scatter faster, contiguous faster |
| dct | 8 | fresh | PocketFFT | final | 1.001 | scatter same, contiguous same |
| dct | 8 | resident | OTFFT-avx2 | final | 1.004 | scatter same, contiguous same |
| dct | 8 | resident | PocketFFT | final | 1.000 | scatter same, contiguous same |
| dct | 16 | fresh | OTFFT-avx2 | final | 0.814 | scatter faster, contiguous faster |
| dct | 16 | fresh | PocketFFT | final | 1.000 | scatter same, contiguous same |
| dct | 16 | resident | OTFFT-avx2 | final | 0.995 | scatter same, contiguous same |
| dct | 16 | resident | PocketFFT | final | 0.998 | scatter same, contiguous same |
| dct | 32 | fresh | OTFFT-avx2 | final | 0.861 | scatter faster, contiguous faster |
| dct | 32 | fresh | PocketFFT | final | 1.001 | scatter same, contiguous same |
| dct | 32 | resident | OTFFT-avx2 | final | 0.943 | scatter faster, contiguous faster |
| dct | 32 | resident | PocketFFT | final | 1.000 | scatter same, contiguous same |
| dct | 64 | fresh | OTFFT-avx2 | final | 0.965 | scatter same, contiguous same |
| dct | 64 | fresh | PocketFFT | final | 1.002 | scatter same, contiguous same |
| dct | 64 | resident | OTFFT-avx2 | final | 1.003 | scatter same, contiguous same |
| dct | 64 | resident | PocketFFT | final | 1.002 | scatter same, contiguous same |
| dct | 128 | fresh | OTFFT-avx2 | final | 0.862 | scatter faster, contiguous faster |
| dct | 128 | fresh | PocketFFT | final | 1.007 | scatter same, contiguous same |
| dct | 128 | resident | OTFFT-avx2 | final | 0.947 | scatter faster, contiguous faster |
| dct | 128 | resident | PocketFFT | final | 1.007 | scatter same, contiguous same |
| dct | 256 | fresh | OTFFT-avx2 | final | 0.921 | scatter faster, contiguous faster |
| dct | 256 | fresh | PocketFFT | final | 1.005 | scatter same, contiguous same |
| dct | 256 | resident | OTFFT-avx2 | final | 0.947 | scatter faster, contiguous faster |
| dct | 256 | resident | PocketFFT | final | 1.005 | scatter same, contiguous same |
| dct | 480 | fresh | OTFFT-avx2 | final | 0.962 | scatter same, contiguous same |
| dct | 480 | fresh | PocketFFT | final | 1.007 | scatter same, contiguous same |
| dct | 480 | resident | OTFFT-avx2 | final | 0.951 | scatter unclear, contiguous unclear |
| dct | 480 | resident | PocketFFT | final | 1.008 | scatter same, contiguous same |
| dct | 512 | fresh | OTFFT-avx2 | final | 0.958 | scatter same, contiguous same |
| dct | 512 | fresh | PocketFFT | final | 1.003 | scatter same, contiguous same |
| dct | 512 | resident | OTFFT-avx2 | final | 0.960 | scatter same, contiguous same |
| dct | 512 | resident | PocketFFT | final | 1.002 | scatter same, contiguous same |
| dct | 1000 | fresh | OTFFT-avx2 | final | 0.963 | scatter same, contiguous same |
| dct | 1000 | fresh | PocketFFT | final | 1.003 | scatter same, contiguous same |
| dct | 1000 | resident | OTFFT-avx2 | final | 0.968 | scatter same, contiguous same |
| dct | 1000 | resident | PocketFFT | final | 1.003 | scatter same, contiguous same |
| dct | 1024 | fresh | OTFFT-avx2 | final | 0.964 | scatter same, contiguous same |
| dct | 1024 | fresh | PocketFFT | final | 1.004 | scatter same, contiguous same |
| dct | 1024 | resident | OTFFT-avx2 | final | 0.961 | scatter same, contiguous same |
| dct | 1024 | resident | PocketFFT | final | 1.003 | scatter same, contiguous same |
| dct | 2048 | fresh | OTFFT-avx2 | final | 0.983 | scatter same, contiguous same |
| dct | 2048 | fresh | PocketFFT | final | 0.998 | scatter same, contiguous same |
| dct | 2048 | resident | OTFFT-avx2 | final | 0.977 | scatter same, contiguous same |
| dct | 2048 | resident | PocketFFT | final | 0.996 | scatter same, contiguous same |
| dct | 3000 | fresh | OTFFT-avx2 | final | 0.953 | scatter same, contiguous unclear |
| dct | 3000 | fresh | PocketFFT | final | 1.003 | scatter same, contiguous same |
| dct | 3000 | resident | OTFFT-avx2 | final | 0.952 | scatter unclear, contiguous unclear |
| dct | 3000 | resident | PocketFFT | final | 1.002 | scatter same, contiguous same |
| dct | 4096 | fresh | OTFFT-avx2 | final | 0.942 | scatter faster, contiguous faster |
| dct | 4096 | fresh | PocketFFT | final | 0.999 | scatter same, contiguous same |
| dct | 4096 | resident | OTFFT-avx2 | final | 0.939 | scatter faster, contiguous faster |
| dct | 4096 | resident | PocketFFT | final | 1.000 | scatter same, contiguous same |
| dct | 8192 | fresh | OTFFT-avx2 | final | 0.998 | scatter same, contiguous same |
| dct | 8192 | fresh | PocketFFT | final | 0.999 | scatter same, contiguous same |
| dct | 8192 | resident | OTFFT-avx2 | final | 0.998 | scatter same, contiguous same |
| dct | 8192 | resident | PocketFFT | final | 1.001 | scatter same, contiguous same |
| dct | 10080 | fresh | OTFFT-avx2 | final | 0.952 | scatter unclear, contiguous unclear |
| dct | 10080 | fresh | PocketFFT | final | 1.002 | scatter same, contiguous same |
| dct | 10080 | resident | OTFFT-avx2 | final | 0.952 | scatter unclear, contiguous unclear |
| dct | 10080 | resident | PocketFFT | final | 1.000 | scatter same, contiguous same |
| dct | 16384 | fresh | OTFFT-avx2 | final | 0.856 | scatter faster, contiguous faster |
| dct | 16384 | fresh | PocketFFT | final | 1.007 | scatter same, contiguous same |
| dct | 16384 | resident | OTFFT-avx2 | final | 0.852 | scatter faster, contiguous faster |
| dct | 16384 | resident | PocketFFT | final | 1.000 | scatter same, contiguous same |
| dct | 32768 | fresh | OTFFT-avx2 | final | 1.000 | scatter same, contiguous same |
| dct | 32768 | fresh | PocketFFT | final | 1.001 | scatter same, contiguous same |
| dct | 32768 | resident | OTFFT-avx2 | final | 1.001 | scatter same, contiguous same |
| dct | 32768 | resident | PocketFFT | final | 1.000 | scatter same, contiguous same |
| dct | 65536 | fresh | OTFFT-avx2 | final | 1.007 | scatter same, contiguous unclear |
| dct | 65536 | fresh | PocketFFT | final | 1.001 | scatter same, contiguous same |
| dct | 65536 | resident | OTFFT-avx2 | final | 1.000 | scatter same, contiguous unclear |
| dct | 65536 | resident | PocketFFT | final | 0.999 | scatter same, contiguous same |
| real | 2 | fresh | OTFFT-avx2 | final | 0.835 | scatter faster, contiguous faster |
| real | 2 | fresh | PocketFFT | final | 1.002 | scatter same, contiguous same |
| real | 2 | resident | OTFFT-avx2 | final | 0.879 | scatter faster, contiguous faster |
| real | 2 | resident | PocketFFT | final | 1.006 | scatter same, contiguous same |
| real | 4 | fresh | OTFFT-avx2 | final | 1.016 | scatter same, contiguous same |
| real | 4 | fresh | PocketFFT | final | 0.989 | scatter same, contiguous same |
| real | 4 | resident | OTFFT-avx2 | final | 1.030 | scatter unclear, contiguous unclear |
| real | 4 | resident | PocketFFT | final | 0.992 | scatter same, contiguous same |
| real | 8 | fresh | OTFFT-avx2 | final | 1.022 | scatter unclear, contiguous same |
| real | 8 | fresh | PocketFFT | final | 0.997 | scatter same, contiguous same |
| real | 8 | resident | OTFFT-avx2 | final | 1.023 | scatter unclear, contiguous unclear |
| real | 8 | resident | PocketFFT | final | 0.998 | scatter same, contiguous same |
| real | 16 | fresh | OTFFT-avx2 | final | 1.006 | scatter same, contiguous same |
| real | 16 | fresh | PocketFFT | final | 1.002 | scatter same, contiguous same |
| real | 16 | resident | OTFFT-avx2 | final | 0.996 | scatter same, contiguous same |
| real | 16 | resident | PocketFFT | final | 1.000 | scatter same, contiguous same |
| real | 32 | fresh | OTFFT-avx2 | final | 0.919 | scatter faster, contiguous faster |
| real | 32 | fresh | PocketFFT | final | 1.003 | scatter same, contiguous same |
| real | 32 | resident | OTFFT-avx2 | final | 0.909 | scatter faster, contiguous faster |
| real | 32 | resident | PocketFFT | final | 0.999 | scatter same, contiguous same |
| real | 64 | fresh | OTFFT-avx2 | final | 1.004 | scatter same, contiguous same |
| real | 64 | fresh | PocketFFT | final | 1.001 | scatter same, contiguous same |
| real | 64 | resident | OTFFT-avx2 | final | 1.013 | scatter same, contiguous same |
| real | 64 | resident | PocketFFT | final | 0.998 | scatter same, contiguous same |
| real | 128 | fresh | OTFFT-avx2 | final | 0.832 | scatter faster, contiguous faster |
| real | 128 | fresh | PocketFFT | final | 1.000 | scatter same, contiguous same |
| real | 128 | resident | OTFFT-avx2 | final | 0.917 | scatter faster, contiguous faster |
| real | 128 | resident | PocketFFT | final | 1.001 | scatter same, contiguous same |
| real | 256 | fresh | OTFFT-avx2 | final | 0.889 | scatter faster, contiguous faster |
| real | 256 | fresh | PocketFFT | final | 1.003 | scatter same, contiguous same |
| real | 256 | resident | OTFFT-avx2 | final | 0.926 | scatter faster, contiguous faster |
| real | 256 | resident | PocketFFT | final | 1.000 | scatter same, contiguous same |
| real | 480 | fresh | OTFFT-avx2 | final | 0.964 | scatter same, contiguous same |
| real | 480 | fresh | PocketFFT | final | 1.009 | scatter same, contiguous same |
| real | 480 | resident | OTFFT-avx2 | final | 0.939 | scatter faster, contiguous faster |
| real | 480 | resident | PocketFFT | final | 1.008 | scatter same, contiguous same |
| real | 512 | fresh | OTFFT-avx2 | final | 0.940 | scatter faster, contiguous faster |
| real | 512 | fresh | PocketFFT | final | 1.003 | scatter same, contiguous same |
| real | 512 | resident | OTFFT-avx2 | final | 0.935 | scatter faster, contiguous faster |
| real | 512 | resident | PocketFFT | final | 1.002 | scatter same, contiguous same |
| real | 1000 | fresh | OTFFT-avx2 | final | 0.963 | scatter same, contiguous same |
| real | 1000 | fresh | PocketFFT | final | 1.004 | scatter same, contiguous same |
| real | 1000 | resident | OTFFT-avx2 | final | 0.958 | scatter same, contiguous same |
| real | 1000 | resident | PocketFFT | final | 1.003 | scatter same, contiguous same |
| real | 1024 | fresh | OTFFT-avx2 | final | 0.950 | scatter faster, contiguous faster |
| real | 1024 | fresh | PocketFFT | final | 1.002 | scatter same, contiguous same |
| real | 1024 | resident | OTFFT-avx2 | final | 0.948 | scatter faster, contiguous faster |
| real | 1024 | resident | PocketFFT | final | 1.000 | scatter same, contiguous same |
| real | 2048 | fresh | OTFFT-avx2 | final | 0.938 | scatter faster, contiguous faster |
| real | 2048 | fresh | PocketFFT | final | 1.001 | scatter same, contiguous same |
| real | 2048 | resident | OTFFT-avx2 | final | 0.936 | scatter faster, contiguous faster |
| real | 2048 | resident | PocketFFT | final | 1.000 | scatter same, contiguous same |
| real | 3000 | fresh | OTFFT-avx2 | final | 0.932 | scatter faster, contiguous faster |
| real | 3000 | fresh | PocketFFT | final | 1.003 | scatter same, contiguous same |
| real | 3000 | resident | OTFFT-avx2 | final | 0.939 | scatter faster, contiguous faster |
| real | 3000 | resident | PocketFFT | final | 1.003 | scatter same, contiguous same |
| real | 4096 | fresh | OTFFT-avx2 | final | 0.891 | scatter faster, contiguous faster |
| real | 4096 | fresh | PocketFFT | final | 1.002 | scatter same, contiguous same |
| real | 4096 | resident | OTFFT-avx2 | final | 0.870 | scatter faster, contiguous faster |
| real | 4096 | resident | PocketFFT | final | 0.999 | scatter same, contiguous same |
| real | 8192 | fresh | OTFFT-avx2 | final | 0.999 | scatter same, contiguous same |
| real | 8192 | fresh | PocketFFT | final | 0.998 | scatter same, contiguous same |
| real | 8192 | resident | OTFFT-avx2 | final | 1.000 | scatter same, contiguous same |
| real | 8192 | resident | PocketFFT | final | 0.998 | scatter same, contiguous same |
| real | 10080 | fresh | OTFFT-avx2 | final | 0.936 | scatter faster, contiguous faster |
| real | 10080 | fresh | PocketFFT | final | 1.001 | scatter same, contiguous same |
| real | 10080 | resident | OTFFT-avx2 | final | 0.932 | scatter faster, contiguous faster |
| real | 10080 | resident | PocketFFT | final | 1.000 | scatter same, contiguous same |
| real | 16384 | fresh | OTFFT-avx2 | final | 0.894 | scatter faster, contiguous faster |
| real | 16384 | fresh | PocketFFT | final | 1.002 | scatter same, contiguous same |
| real | 16384 | resident | OTFFT-avx2 | final | 0.887 | scatter faster, contiguous faster |
| real | 16384 | resident | PocketFFT | final | 0.999 | scatter same, contiguous same |
| real | 32768 | fresh | OTFFT-avx2 | final | 0.994 | scatter same, contiguous same |
| real | 32768 | fresh | PocketFFT | final | 0.999 | scatter same, contiguous same |
| real | 32768 | resident | OTFFT-avx2 | final | 0.996 | scatter same, contiguous same |
| real | 32768 | resident | PocketFFT | final | 1.000 | scatter same, contiguous same |
| real | 65536 | fresh | OTFFT-avx2 | final | 1.013 | scatter same, contiguous unclear |
| real | 65536 | fresh | PocketFFT | final | 0.998 | scatter same, contiguous same |
| real | 65536 | resident | OTFFT-avx2 | final | 1.015 | scatter same, contiguous unclear |
| real | 65536 | resident | PocketFFT | final | 1.000 | scatter same, contiguous same |

