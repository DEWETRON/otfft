Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.962 | 0.957 - 0.965 | 1.00 | 2 | same |
| complex | 480 | fresh | PocketFFT | tw | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.997 | 0.992 - 1.004 | 0.55 | 2 | same |
| complex | 480 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.01) | 0.00 (1.02) | 0.958 | 0.956 - 0.961 | 1.00 | 2 | same |
| complex | 480 | resident | PocketFFT | tw | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.997 | 0.994 - 1.003 | 0.53 | 2 | same |
| complex | 1000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.940 | 0.937 - 0.946 | 1.00 | 2 | faster |
| complex | 1000 | fresh | PocketFFT | tw | 20/20 | 0.01 (1.02) | 0.01 (1.14) | 1.002 | 0.997 - 1.005 | 0.48 | 2 | same |
| complex | 1000 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 0.936 | 0.930 - 0.942 | 1.00 | 2 | faster |
| complex | 1000 | resident | PocketFFT | tw | 20/20 | 0.01 (1.03) | 0.01 (1.03) | 1.000 | 0.996 - 1.006 | 0.47 | 2 | same |
| complex | 3000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.01 (1.02) | 0.01 (1.01) | 0.928 | 0.922 - 0.933 | 1.00 | 2 | faster |
| complex | 3000 | fresh | PocketFFT | tw | 20/20 | 0.02 (1.03) | 0.02 (1.10) | 1.000 | 0.997 - 1.003 | 0.47 | 2 | same |
| complex | 3000 | resident | OTFFT-avx2 | tw | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.915 | 0.913 - 0.921 | 1.00 | 2 | faster |
| complex | 3000 | resident | PocketFFT | tw | 20/20 | 0.02 (1.12) | 0.02 (1.12) | 1.002 | 0.996 - 1.007 | 0.43 | 2 | same |
| complex | 10080 | fresh | OTFFT-avx2 | tw | 20/20 | 0.03 (1.02) | 0.03 (1.02) | 0.937 | 0.933 - 0.943 | 1.00 | 2 | faster |
| complex | 10080 | fresh | PocketFFT | tw | 20/20 | 0.24 (1.02) | 0.24 (1.03) | 1.000 | 0.996 - 1.004 | 0.49 | 2 | same |
| complex | 10080 | resident | OTFFT-avx2 | tw | 20/20 | 0.03 (1.06) | 0.02 (1.06) | 0.928 | 0.923 - 0.936 | 1.00 | 2 | faster |
| complex | 10080 | resident | PocketFFT | tw | 20/20 | 0.23 (1.05) | 0.23 (1.03) | 1.000 | 0.995 - 1.008 | 0.46 | 2 | same |
| complex | 100000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.37 (1.04) | 0.34 (1.06) | 0.920 | 0.916 - 0.928 | 1.00 | 2 | faster |
| complex | 100000 | fresh | PocketFFT | tw | 20/20 | 2.42 (1.02) | 2.43 (1.04) | 1.004 | 0.998 - 1.009 | 0.36 | 2 | same |
| complex | 100000 | resident | OTFFT-avx2 | tw | 20/20 | 0.34 (1.05) | 0.31 (1.07) | 0.915 | 0.912 - 0.920 | 1.00 | 2 | faster |
| complex | 100000 | resident | PocketFFT | tw | 20/20 | 2.37 (1.03) | 2.37 (1.03) | 1.001 | 0.997 - 1.007 | 0.37 | 2 | same |
| complex | 1000000 | fresh | OTFFT-avx2 | tw | 20/20 | 11.67 (1.32) | 11.40 (1.05) | 0.976 | 0.969 - 0.986 | 0.99 | 3 | same |
| complex | 1000000 | fresh | PocketFFT | tw | 20/20 | 39.12 (1.01) | 39.09 (1.01) | 0.999 | 0.997 - 1.000 | 0.61 | 2 | same |
| complex | 1000000 | resident | OTFFT-avx2 | tw | 20/20 | 10.85 (1.03) | 10.59 (1.03) | 0.976 | 0.967 - 0.983 | 0.98 | 3 | same |
| complex | 1000000 | resident | PocketFFT | tw | 20/20 | 37.48 (1.01) | 37.43 (1.01) | 0.999 | 0.997 - 1.001 | 0.58 | 2 | same |
| dct | 480 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.965 | 0.961 - 0.969 | 1.00 | 2 | same |
| dct | 480 | fresh | PocketFFT | tw | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.002 | 0.996 - 1.006 | 0.45 | 2 | same |
| dct | 480 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.985 | 0.975 - 0.987 | 0.99 | 2 | same |
| dct | 480 | resident | PocketFFT | tw | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 1.001 | 0.996 - 1.003 | 0.49 | 2 | same |
| dct | 1000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.971 | 0.966 - 0.979 | 1.00 | 2 | same |
| dct | 1000 | fresh | PocketFFT | tw | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.000 | 0.996 - 1.006 | 0.46 | 2 | same |
| dct | 1000 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.968 | 0.965 - 0.975 | 1.00 | 2 | same |
| dct | 1000 | resident | PocketFFT | tw | 20/20 | 0.01 (1.02) | 0.01 (1.13) | 1.000 | 0.994 - 1.004 | 0.52 | 2 | same |
| dct | 3000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.959 | 0.953 - 0.964 | 1.00 | 2 | same |
| dct | 3000 | fresh | PocketFFT | tw | 20/20 | 0.02 (1.02) | 0.02 (1.02) | 1.001 | 0.996 - 1.003 | 0.48 | 2 | same |
| dct | 3000 | resident | OTFFT-avx2 | tw | 20/20 | 0.01 (1.01) | 0.01 (1.02) | 0.958 | 0.952 - 0.961 | 1.00 | 2 | same |
| dct | 3000 | resident | PocketFFT | tw | 20/20 | 0.02 (1.13) | 0.02 (1.03) | 1.001 | 0.994 - 1.005 | 0.49 | 2 | same |
| dct | 10080 | fresh | OTFFT-avx2 | tw | 20/20 | 0.02 (1.02) | 0.02 (1.05) | 0.963 | 0.957 - 0.969 | 0.98 | 2 | same |
| dct | 10080 | fresh | PocketFFT | tw | 20/20 | 0.14 (1.02) | 0.14 (1.03) | 1.001 | 0.997 - 1.006 | 0.47 | 2 | same |
| dct | 10080 | resident | OTFFT-avx2 | tw | 20/20 | 0.02 (1.04) | 0.02 (1.05) | 0.956 | 0.953 - 0.963 | 0.99 | 2 | same |
| dct | 10080 | resident | PocketFFT | tw | 20/20 | 0.14 (1.03) | 0.14 (1.05) | 1.000 | 0.996 - 1.005 | 0.48 | 2 | same |
| dct | 100000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.29 (1.05) | 0.27 (1.05) | 0.951 | 0.946 - 0.959 | 0.99 | 2 | unclear |
| dct | 100000 | fresh | PocketFFT | tw | 20/20 | 1.78 (1.02) | 1.78 (1.04) | 1.000 | 0.997 - 1.008 | 0.42 | 2 | same |
| dct | 100000 | resident | OTFFT-avx2 | tw | 20/20 | 0.28 (1.06) | 0.26 (1.07) | 0.947 | 0.941 - 0.956 | 0.97 | 2 | faster |
| dct | 100000 | resident | PocketFFT | tw | 20/20 | 1.75 (1.02) | 1.75 (1.02) | 1.002 | 0.999 - 1.007 | 0.33 | 2 | same |
| dct | 1000000 | fresh | OTFFT-avx2 | tw | 20/20 | 9.09 (1.05) | 8.89 (1.05) | 0.979 | 0.970 - 0.984 | 0.95 | 2 | same |
| dct | 1000000 | fresh | PocketFFT | tw | 20/20 | 24.46 (1.01) | 24.48 (1.02) | 1.001 | 0.997 - 1.004 | 0.48 | 2 | same |
| dct | 1000000 | resident | OTFFT-avx2 | tw | 20/20 | 8.40 (1.05) | 8.17 (1.05) | 0.972 | 0.964 - 0.983 | 0.85 | 4 | same |
| dct | 1000000 | resident | PocketFFT | tw | 20/20 | 23.25 (1.02) | 23.28 (1.02) | 1.001 | 0.997 - 1.005 | 0.45 | 2 | same |
| real | 480 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.04) | 0.00 (1.04) | 0.943 | 0.938 - 0.950 | 1.00 | 2 | faster |
| real | 480 | fresh | PocketFFT | tw | 20/20 | 0.00 (1.03) | 0.00 (1.04) | 1.002 | 0.995 - 1.007 | 0.50 | 2 | same |
| real | 480 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.968 | 0.961 - 0.973 | 1.00 | 2 | same |
| real | 480 | resident | PocketFFT | tw | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.998 | 0.993 - 1.002 | 0.62 | 2 | same |
| real | 1000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.956 | 0.950 - 0.960 | 1.00 | 2 | same |
| real | 1000 | fresh | PocketFFT | tw | 20/20 | 0.01 (1.02) | 0.01 (1.03) | 0.997 | 0.992 - 1.003 | 0.62 | 2 | same |
| real | 1000 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.953 | 0.948 - 0.958 | 1.00 | 2 | unclear |
| real | 1000 | resident | PocketFFT | tw | 20/20 | 0.00 (1.02) | 0.00 (1.04) | 1.000 | 0.994 - 1.006 | 0.48 | 2 | same |
| real | 3000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.01) | 0.00 (1.02) | 0.943 | 0.937 - 0.948 | 1.00 | 2 | faster |
| real | 3000 | fresh | PocketFFT | tw | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.999 | 0.997 - 1.004 | 0.49 | 2 | same |
| real | 3000 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.939 | 0.934 - 0.943 | 1.00 | 2 | faster |
| real | 3000 | resident | PocketFFT | tw | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.002 | 0.995 - 1.006 | 0.44 | 2 | same |
| real | 10080 | fresh | OTFFT-avx2 | tw | 20/20 | 0.02 (1.15) | 0.02 (1.03) | 0.948 | 0.944 - 0.956 | 1.00 | 2 | faster |
| real | 10080 | fresh | PocketFFT | tw | 20/20 | 0.11 (1.03) | 0.11 (1.02) | 0.996 | 0.992 - 1.000 | 0.64 | 2 | same |
| real | 10080 | resident | OTFFT-avx2 | tw | 20/20 | 0.02 (1.17) | 0.01 (1.03) | 0.944 | 0.935 - 0.951 | 1.00 | 3 | faster |
| real | 10080 | resident | PocketFFT | tw | 20/20 | 0.11 (1.04) | 0.11 (1.02) | 0.997 | 0.995 - 1.003 | 0.58 | 2 | same |
| real | 100000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.23 (1.05) | 0.22 (1.06) | 0.940 | 0.935 - 0.944 | 1.00 | 2 | faster |
| real | 100000 | fresh | PocketFFT | tw | 20/20 | 1.65 (1.03) | 1.64 (1.02) | 0.997 | 0.993 - 1.001 | 0.66 | 2 | same |
| real | 100000 | resident | OTFFT-avx2 | tw | 20/20 | 0.22 (1.06) | 0.20 (1.06) | 0.937 | 0.932 - 0.941 | 1.00 | 2 | faster |
| real | 100000 | resident | PocketFFT | tw | 20/20 | 1.61 (1.02) | 1.61 (1.02) | 0.998 | 0.995 - 1.002 | 0.61 | 2 | same |
| real | 1000000 | fresh | OTFFT-avx2 | tw | 20/20 | 6.66 (1.08) | 6.52 (1.06) | 0.978 | 0.971 - 0.986 | 0.89 | 2 | same |
| real | 1000000 | fresh | PocketFFT | tw | 20/20 | 23.14 (1.01) | 23.13 (1.02) | 1.000 | 0.996 - 1.002 | 0.56 | 2 | same |
| real | 1000000 | resident | OTFFT-avx2 | tw | 20/20 | 5.33 (1.10) | 5.18 (1.08) | 0.971 | 0.943 - 0.982 | 0.85 | 14 | unclear |
| real | 1000000 | resident | PocketFFT | tw | 20/20 | 21.82 (1.01) | 21.80 (1.02) | 0.999 | 0.997 - 1.002 | 0.57 | 2 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.959 | 0.953 - 0.963 | 1.00 | 2 | same |
| complex | 480 | fresh | PocketFFT | tw | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.003 | 0.997 - 1.006 | 0.41 | 2 | same |
| complex | 480 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.958 | 0.953 - 0.962 | 1.00 | 2 | same |
| complex | 480 | resident | PocketFFT | tw | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 1.000 | 0.993 - 1.006 | 0.45 | 2 | same |
| complex | 1000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.944 | 0.937 - 0.948 | 1.00 | 2 | faster |
| complex | 1000 | fresh | PocketFFT | tw | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.002 | 0.998 - 1.006 | 0.39 | 2 | same |
| complex | 1000 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.03) | 0.00 (1.03) | 0.932 | 0.928 - 0.940 | 1.00 | 2 | faster |
| complex | 1000 | resident | PocketFFT | tw | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.005 | 1.000 - 1.011 | 0.30 | 2 | same |
| complex | 3000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.930 | 0.924 - 0.933 | 1.00 | 2 | faster |
| complex | 3000 | fresh | PocketFFT | tw | 20/20 | 0.02 (1.03) | 0.02 (1.11) | 1.001 | 0.997 - 1.004 | 0.49 | 2 | same |
| complex | 3000 | resident | OTFFT-avx2 | tw | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.916 | 0.912 - 0.922 | 1.00 | 2 | faster |
| complex | 3000 | resident | PocketFFT | tw | 20/20 | 0.02 (1.03) | 0.02 (1.12) | 1.004 | 0.995 - 1.007 | 0.47 | 2 | same |
| complex | 10080 | fresh | OTFFT-avx2 | tw | 20/20 | 0.03 (1.05) | 0.03 (1.03) | 0.938 | 0.934 - 0.945 | 1.00 | 2 | faster |
| complex | 10080 | fresh | PocketFFT | tw | 20/20 | 0.24 (1.10) | 0.24 (1.10) | 0.995 | 0.985 - 1.000 | 0.68 | 2 | same |
| complex | 10080 | resident | OTFFT-avx2 | tw | 20/20 | 0.03 (1.03) | 0.02 (1.02) | 0.928 | 0.924 - 0.936 | 1.00 | 2 | faster |
| complex | 10080 | resident | PocketFFT | tw | 20/20 | 0.23 (1.11) | 0.23 (1.11) | 1.000 | 0.992 - 1.004 | 0.54 | 2 | same |
| complex | 100000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.37 (1.06) | 0.34 (1.02) | 0.923 | 0.916 - 0.927 | 1.00 | 2 | faster |
| complex | 100000 | fresh | PocketFFT | tw | 20/20 | 2.43 (1.10) | 2.42 (1.10) | 0.999 | 0.929 - 1.004 | 0.54 | 50 | unclear |
| complex | 100000 | resident | OTFFT-avx2 | tw | 20/20 | 0.34 (1.07) | 0.31 (1.05) | 0.919 | 0.910 - 0.924 | 1.00 | 2 | faster |
| complex | 100000 | resident | PocketFFT | tw | 20/20 | 2.37 (1.10) | 2.37 (1.09) | 1.000 | 0.929 - 1.005 | 0.52 | 51 | unclear |
| complex | 1000000 | fresh | OTFFT-avx2 | tw | 20/20 | 11.20 (1.09) | 11.09 (1.04) | 0.990 | 0.975 - 0.998 | 0.74 | 5 | same |
| complex | 1000000 | fresh | PocketFFT | tw | 20/20 | 39.90 (1.05) | 40.00 (1.06) | 1.003 | 0.966 - 1.036 | 0.44 | 41 | unclear |
| complex | 1000000 | resident | OTFFT-avx2 | tw | 20/20 | 10.32 (1.10) | 10.21 (1.06) | 0.989 | 0.974 - 1.006 | 0.66 | 9 | same |
| complex | 1000000 | resident | PocketFFT | tw | 20/20 | 38.18 (1.05) | 38.40 (1.06) | 1.006 | 0.969 - 1.037 | 0.40 | 38 | unclear |
| dct | 480 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.968 | 0.963 - 0.974 | 1.00 | 2 | same |
| dct | 480 | fresh | PocketFFT | tw | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.998 | 0.993 - 1.003 | 0.59 | 2 | same |
| dct | 480 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.977 | 0.975 - 0.981 | 0.99 | 2 | same |
| dct | 480 | resident | PocketFFT | tw | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.998 | 0.995 - 1.002 | 0.60 | 2 | same |
| dct | 1000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.970 | 0.962 - 0.974 | 1.00 | 2 | same |
| dct | 1000 | fresh | PocketFFT | tw | 20/20 | 0.01 (1.01) | 0.01 (1.02) | 0.999 | 0.996 - 1.004 | 0.46 | 2 | same |
| dct | 1000 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.966 | 0.961 - 0.971 | 1.00 | 2 | same |
| dct | 1000 | resident | PocketFFT | tw | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.997 | 0.994 - 1.002 | 0.65 | 2 | same |
| dct | 3000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.01 (1.01) | 0.01 (1.02) | 0.960 | 0.957 - 0.964 | 1.00 | 2 | same |
| dct | 3000 | fresh | PocketFFT | tw | 20/20 | 0.02 (1.01) | 0.02 (1.02) | 1.000 | 0.997 - 1.002 | 0.55 | 2 | same |
| dct | 3000 | resident | OTFFT-avx2 | tw | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.958 | 0.955 - 0.961 | 1.00 | 2 | same |
| dct | 3000 | resident | PocketFFT | tw | 20/20 | 0.02 (1.01) | 0.02 (1.01) | 1.001 | 0.998 - 1.005 | 0.43 | 2 | same |
| dct | 10080 | fresh | OTFFT-avx2 | tw | 20/20 | 0.02 (1.04) | 0.02 (1.04) | 0.964 | 0.959 - 0.968 | 0.98 | 2 | same |
| dct | 10080 | fresh | PocketFFT | tw | 20/20 | 0.14 (1.02) | 0.14 (1.03) | 1.000 | 0.994 - 1.004 | 0.50 | 2 | same |
| dct | 10080 | resident | OTFFT-avx2 | tw | 20/20 | 0.02 (1.01) | 0.02 (1.04) | 0.960 | 0.958 - 0.965 | 1.00 | 2 | same |
| dct | 10080 | resident | PocketFFT | tw | 20/20 | 0.14 (1.02) | 0.14 (1.02) | 1.002 | 0.997 - 1.005 | 0.44 | 2 | same |
| dct | 100000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.29 (1.02) | 0.27 (1.06) | 0.950 | 0.946 - 0.954 | 0.96 | 2 | unclear |
| dct | 100000 | fresh | PocketFFT | tw | 20/20 | 1.77 (1.09) | 1.78 (1.10) | 1.001 | 0.997 - 1.003 | 0.48 | 2 | same |
| dct | 100000 | resident | OTFFT-avx2 | tw | 20/20 | 0.28 (1.06) | 0.26 (1.07) | 0.945 | 0.942 - 0.953 | 0.97 | 2 | faster |
| dct | 100000 | resident | PocketFFT | tw | 20/20 | 1.75 (1.09) | 1.75 (1.10) | 0.999 | 0.994 - 1.002 | 0.59 | 2 | same |
| dct | 1000000 | fresh | OTFFT-avx2 | tw | 20/20 | 8.92 (1.14) | 8.92 (1.21) | 1.000 | 0.982 - 1.024 | 0.56 | 15 | same |
| dct | 1000000 | fresh | PocketFFT | tw | 20/20 | 24.35 (1.07) | 24.34 (1.08) | 1.000 | 0.966 - 1.028 | 0.52 | 33 | same |
| dct | 1000000 | resident | OTFFT-avx2 | tw | 20/20 | 8.18 (1.15) | 8.20 (1.20) | 1.002 | 0.977 - 1.023 | 0.55 | 18 | same |
| dct | 1000000 | resident | PocketFFT | tw | 20/20 | 23.25 (1.08) | 23.19 (1.08) | 0.997 | 0.961 - 1.030 | 0.55 | 40 | unclear |
| real | 480 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.05) | 0.00 (1.02) | 0.947 | 0.941 - 0.949 | 1.00 | 2 | faster |
| real | 480 | fresh | PocketFFT | tw | 20/20 | 0.00 (1.04) | 0.00 (1.03) | 1.000 | 0.996 - 1.004 | 0.48 | 2 | same |
| real | 480 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 0.968 | 0.962 - 0.972 | 1.00 | 2 | same |
| real | 480 | resident | PocketFFT | tw | 20/20 | 0.00 (1.04) | 0.00 (1.02) | 0.999 | 0.995 - 1.007 | 0.48 | 2 | same |
| real | 1000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.960 | 0.954 - 0.962 | 1.00 | 2 | same |
| real | 1000 | fresh | PocketFFT | tw | 20/20 | 0.01 (1.02) | 0.01 (1.01) | 0.999 | 0.996 - 1.002 | 0.60 | 2 | same |
| real | 1000 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.953 | 0.949 - 0.955 | 1.00 | 2 | unclear |
| real | 1000 | resident | PocketFFT | tw | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 1.001 | 0.995 - 1.005 | 0.50 | 2 | same |
| real | 3000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.00 (1.01) | 0.00 (1.02) | 0.947 | 0.940 - 0.949 | 1.00 | 2 | faster |
| real | 3000 | fresh | PocketFFT | tw | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 1.000 | 0.996 - 1.003 | 0.55 | 2 | same |
| real | 3000 | resident | OTFFT-avx2 | tw | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.940 | 0.935 - 0.944 | 1.00 | 2 | faster |
| real | 3000 | resident | PocketFFT | tw | 20/20 | 0.01 (1.03) | 0.01 (1.02) | 1.000 | 0.995 - 1.003 | 0.56 | 2 | same |
| real | 10080 | fresh | OTFFT-avx2 | tw | 20/20 | 0.02 (1.08) | 0.02 (1.12) | 0.965 | 0.942 - 0.990 | 0.82 | 21 | unclear |
| real | 10080 | fresh | PocketFFT | tw | 20/20 | 0.11 (1.03) | 0.11 (1.03) | 0.999 | 0.995 - 1.003 | 0.56 | 2 | same |
| real | 10080 | resident | OTFFT-avx2 | tw | 20/20 | 0.02 (1.07) | 0.01 (1.07) | 0.953 | 0.940 - 0.970 | 0.93 | 9 | unclear |
| real | 10080 | resident | PocketFFT | tw | 20/20 | 0.11 (1.03) | 0.11 (1.07) | 1.000 | 0.997 - 1.005 | 0.43 | 2 | same |
| real | 100000 | fresh | OTFFT-avx2 | tw | 20/20 | 0.23 (1.06) | 0.22 (1.05) | 0.940 | 0.936 - 0.945 | 1.00 | 2 | faster |
| real | 100000 | fresh | PocketFFT | tw | 20/20 | 1.64 (1.11) | 1.64 (1.10) | 0.999 | 0.995 - 1.002 | 0.60 | 2 | same |
| real | 100000 | resident | OTFFT-avx2 | tw | 20/20 | 0.22 (1.06) | 0.20 (1.06) | 0.937 | 0.931 - 0.941 | 1.00 | 2 | faster |
| real | 100000 | resident | PocketFFT | tw | 20/20 | 1.61 (1.12) | 1.61 (1.10) | 1.000 | 0.997 - 1.004 | 0.49 | 2 | same |
| real | 1000000 | fresh | OTFFT-avx2 | tw | 20/20 | 6.34 (1.22) | 6.20 (1.18) | 0.978 | 0.916 - 1.023 | 0.70 | 101 | unclear |
| real | 1000000 | fresh | PocketFFT | tw | 20/20 | 22.20 (1.12) | 22.54 (1.11) | 1.015 | 0.927 - 1.094 | 0.43 | 224 | unclear |
| real | 1000000 | resident | OTFFT-avx2 | tw | 20/20 | 5.02 (1.33) | 4.94 (1.28) | 0.986 | 0.885 - 1.053 | 0.66 | 248 | unclear |
| real | 1000000 | resident | PocketFFT | tw | 20/20 | 21.15 (1.12) | 21.29 (1.12) | 1.006 | 0.926 - 1.095 | 0.43 | 231 | unclear |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | tw | 0.961 | scatter same, contiguous same |
| complex | 480 | fresh | PocketFFT | tw | 1.000 | scatter same, contiguous same |
| complex | 480 | resident | OTFFT-avx2 | tw | 0.958 | scatter same, contiguous same |
| complex | 480 | resident | PocketFFT | tw | 0.998 | scatter same, contiguous same |
| complex | 1000 | fresh | OTFFT-avx2 | tw | 0.942 | scatter faster, contiguous faster |
| complex | 1000 | fresh | PocketFFT | tw | 1.002 | scatter same, contiguous same |
| complex | 1000 | resident | OTFFT-avx2 | tw | 0.934 | scatter faster, contiguous faster |
| complex | 1000 | resident | PocketFFT | tw | 1.003 | scatter same, contiguous same |
| complex | 3000 | fresh | OTFFT-avx2 | tw | 0.929 | scatter faster, contiguous faster |
| complex | 3000 | fresh | PocketFFT | tw | 1.000 | scatter same, contiguous same |
| complex | 3000 | resident | OTFFT-avx2 | tw | 0.916 | scatter faster, contiguous faster |
| complex | 3000 | resident | PocketFFT | tw | 1.003 | scatter same, contiguous same |
| complex | 10080 | fresh | OTFFT-avx2 | tw | 0.938 | scatter faster, contiguous faster |
| complex | 10080 | fresh | PocketFFT | tw | 0.997 | scatter same, contiguous same |
| complex | 10080 | resident | OTFFT-avx2 | tw | 0.928 | scatter faster, contiguous faster |
| complex | 10080 | resident | PocketFFT | tw | 1.000 | scatter same, contiguous same |
| complex | 100000 | fresh | OTFFT-avx2 | tw | 0.922 | scatter faster, contiguous faster |
| complex | 100000 | fresh | PocketFFT | tw | 1.001 | scatter same, contiguous unclear |
| complex | 100000 | resident | OTFFT-avx2 | tw | 0.917 | scatter faster, contiguous faster |
| complex | 100000 | resident | PocketFFT | tw | 1.001 | scatter same, contiguous unclear |
| complex | 1000000 | fresh | OTFFT-avx2 | tw | 0.983 | scatter same, contiguous same |
| complex | 1000000 | fresh | PocketFFT | tw | 1.001 | scatter same, contiguous unclear |
| complex | 1000000 | resident | OTFFT-avx2 | tw | 0.982 | scatter same, contiguous same |
| complex | 1000000 | resident | PocketFFT | tw | 1.002 | scatter same, contiguous unclear |
| dct | 480 | fresh | OTFFT-avx2 | tw | 0.967 | scatter same, contiguous same |
| dct | 480 | fresh | PocketFFT | tw | 1.000 | scatter same, contiguous same |
| dct | 480 | resident | OTFFT-avx2 | tw | 0.981 | scatter same, contiguous same |
| dct | 480 | resident | PocketFFT | tw | 0.999 | scatter same, contiguous same |
| dct | 1000 | fresh | OTFFT-avx2 | tw | 0.970 | scatter same, contiguous same |
| dct | 1000 | fresh | PocketFFT | tw | 1.000 | scatter same, contiguous same |
| dct | 1000 | resident | OTFFT-avx2 | tw | 0.967 | scatter same, contiguous same |
| dct | 1000 | resident | PocketFFT | tw | 0.999 | scatter same, contiguous same |
| dct | 3000 | fresh | OTFFT-avx2 | tw | 0.960 | scatter same, contiguous same |
| dct | 3000 | fresh | PocketFFT | tw | 1.000 | scatter same, contiguous same |
| dct | 3000 | resident | OTFFT-avx2 | tw | 0.958 | scatter same, contiguous same |
| dct | 3000 | resident | PocketFFT | tw | 1.001 | scatter same, contiguous same |
| dct | 10080 | fresh | OTFFT-avx2 | tw | 0.963 | scatter same, contiguous same |
| dct | 10080 | fresh | PocketFFT | tw | 1.000 | scatter same, contiguous same |
| dct | 10080 | resident | OTFFT-avx2 | tw | 0.958 | scatter same, contiguous same |
| dct | 10080 | resident | PocketFFT | tw | 1.001 | scatter same, contiguous same |
| dct | 100000 | fresh | OTFFT-avx2 | tw | 0.951 | scatter unclear, contiguous unclear |
| dct | 100000 | fresh | PocketFFT | tw | 1.001 | scatter same, contiguous same |
| dct | 100000 | resident | OTFFT-avx2 | tw | 0.946 | scatter faster, contiguous faster |
| dct | 100000 | resident | PocketFFT | tw | 1.000 | scatter same, contiguous same |
| dct | 1000000 | fresh | OTFFT-avx2 | tw | 0.989 | scatter same, contiguous same |
| dct | 1000000 | fresh | PocketFFT | tw | 1.000 | scatter same, contiguous same |
| dct | 1000000 | resident | OTFFT-avx2 | tw | 0.987 | scatter same, contiguous same |
| dct | 1000000 | resident | PocketFFT | tw | 0.999 | scatter same, contiguous unclear |
| real | 480 | fresh | OTFFT-avx2 | tw | 0.945 | scatter faster, contiguous faster |
| real | 480 | fresh | PocketFFT | tw | 1.001 | scatter same, contiguous same |
| real | 480 | resident | OTFFT-avx2 | tw | 0.968 | scatter same, contiguous same |
| real | 480 | resident | PocketFFT | tw | 0.999 | scatter same, contiguous same |
| real | 1000 | fresh | OTFFT-avx2 | tw | 0.958 | scatter same, contiguous same |
| real | 1000 | fresh | PocketFFT | tw | 0.998 | scatter same, contiguous same |
| real | 1000 | resident | OTFFT-avx2 | tw | 0.953 | scatter unclear, contiguous unclear |
| real | 1000 | resident | PocketFFT | tw | 1.000 | scatter same, contiguous same |
| real | 3000 | fresh | OTFFT-avx2 | tw | 0.945 | scatter faster, contiguous faster |
| real | 3000 | fresh | PocketFFT | tw | 0.999 | scatter same, contiguous same |
| real | 3000 | resident | OTFFT-avx2 | tw | 0.939 | scatter faster, contiguous faster |
| real | 3000 | resident | PocketFFT | tw | 1.001 | scatter same, contiguous same |
| real | 10080 | fresh | OTFFT-avx2 | tw | 0.957 | scatter faster, contiguous unclear |
| real | 10080 | fresh | PocketFFT | tw | 0.998 | scatter same, contiguous same |
| real | 10080 | resident | OTFFT-avx2 | tw | 0.948 | scatter faster, contiguous unclear |
| real | 10080 | resident | PocketFFT | tw | 0.999 | scatter same, contiguous same |
| real | 100000 | fresh | OTFFT-avx2 | tw | 0.940 | scatter faster, contiguous faster |
| real | 100000 | fresh | PocketFFT | tw | 0.998 | scatter same, contiguous same |
| real | 100000 | resident | OTFFT-avx2 | tw | 0.937 | scatter faster, contiguous faster |
| real | 100000 | resident | PocketFFT | tw | 0.999 | scatter same, contiguous same |
| real | 1000000 | fresh | OTFFT-avx2 | tw | 0.978 | scatter same, contiguous unclear |
| real | 1000000 | fresh | PocketFFT | tw | 1.007 | scatter same, contiguous unclear |
| real | 1000000 | resident | OTFFT-avx2 | tw | 0.978 | scatter unclear, contiguous unclear |
| real | 1000000 | resident | PocketFFT | tw | 1.003 | scatter same, contiguous unclear |

