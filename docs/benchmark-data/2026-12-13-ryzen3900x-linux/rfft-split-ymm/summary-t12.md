Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 1.042 | 1.026 - 1.065 | 0.01 | 8 | slower |
| dct | 2 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.07) | 0.00 (1.13) | 0.944 | 0.921 - 0.967 | 0.84 | 12 | faster |
| dct | 4 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.05) | 1.024 | 1.002 - 1.046 | 0.17 | 10 | unclear |
| dct | 4 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 1.002 | 0.988 - 1.029 | 0.41 | 9 | same |
| dct | 8 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.04) | 1.013 | 0.998 - 1.035 | 0.24 | 7 | unclear |
| dct | 8 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 1.000 | 0.977 - 1.022 | 0.56 | 11 | same |
| dct | 16 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.09) | 1.007 | 0.984 - 1.026 | 0.45 | 9 | same |
| dct | 16 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.04) | 1.025 | 0.999 - 1.047 | 0.18 | 12 | unclear |
| dct | 32 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.04) | 0.00 (1.06) | 0.997 | 0.975 - 1.024 | 0.61 | 12 | same |
| dct | 32 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.04) | 0.00 (1.05) | 0.997 | 0.980 - 1.018 | 0.59 | 8 | same |
| dct | 64 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.06) | 0.968 | 0.950 - 0.989 | 0.90 | 8 | same |
| dct | 64 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.07) | 0.967 | 0.947 - 0.986 | 0.91 | 8 | unclear |
| dct | 128 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.07) | 0.00 (1.05) | 0.965 | 0.934 - 0.984 | 1.00 | 14 | unclear |
| dct | 128 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.07) | 0.00 (1.05) | 0.964 | 0.936 - 0.980 | 0.98 | 11 | unclear |
| dct | 256 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.04) | 0.928 | 0.909 - 0.946 | 1.00 | 8 | faster |
| dct | 256 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.17) | 0.00 (1.17) | 0.944 | 0.911 - 0.957 | 0.92 | 12 | faster |
| dct | 480 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.04) | 0.00 (1.05) | 0.949 | 0.926 - 0.967 | 1.00 | 10 | faster |
| dct | 480 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 0.951 | 0.926 - 0.965 | 1.00 | 9 | unclear |
| dct | 512 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.04) | 0.954 | 0.930 - 0.963 | 1.00 | 6 | unclear |
| dct | 512 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.04) | 0.958 | 0.931 - 0.972 | 1.00 | 9 | unclear |
| dct | 1000 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.04) | 0.00 (1.04) | 0.963 | 0.938 - 0.979 | 1.00 | 9 | unclear |
| dct | 1000 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 0.964 | 0.940 - 0.979 | 0.97 | 9 | unclear |
| dct | 1024 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.11) | 0.974 | 0.951 - 0.987 | 0.90 | 7 | same |
| dct | 1024 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 0.958 | 0.941 - 0.977 | 0.99 | 7 | unclear |
| dct | 2048 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 0.963 | 0.945 - 0.976 | 1.00 | 5 | unclear |
| dct | 2048 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 0.959 | 0.942 - 0.977 | 1.00 | 7 | unclear |
| dct | 3000 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.04) | 0.01 (1.04) | 0.981 | 0.959 - 0.994 | 0.92 | 7 | same |
| dct | 3000 | resident | OTFFT-avx2 | split | 12/12 | 0.01 (1.04) | 0.01 (1.04) | 0.969 | 0.953 - 0.991 | 0.97 | 8 | same |
| dct | 4096 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.06) | 0.01 (1.04) | 0.971 | 0.938 - 0.999 | 0.85 | 20 | unclear |
| dct | 4096 | resident | OTFFT-avx2 | split | 12/12 | 0.01 (1.05) | 0.01 (1.04) | 0.974 | 0.952 - 0.997 | 0.88 | 11 | same |
| dct | 8192 | fresh | OTFFT-avx2 | split | 12/12 | 0.02 (1.07) | 0.02 (1.04) | 0.976 | 0.958 - 0.999 | 0.82 | 9 | same |
| dct | 8192 | resident | OTFFT-avx2 | split | 12/12 | 0.02 (1.05) | 0.02 (1.04) | 0.976 | 0.959 - 0.997 | 0.84 | 8 | same |
| dct | 10080 | fresh | OTFFT-avx2 | split | 12/12 | 0.03 (1.06) | 0.02 (1.08) | 0.979 | 0.956 - 0.991 | 0.82 | 7 | same |
| dct | 10080 | resident | OTFFT-avx2 | split | 12/12 | 0.02 (1.05) | 0.02 (1.08) | 0.972 | 0.950 - 0.990 | 0.86 | 9 | same |
| dct | 16384 | fresh | OTFFT-avx2 | split | 12/12 | 0.05 (1.06) | 0.05 (1.06) | 0.978 | 0.970 - 1.004 | 0.74 | 6 | same |
| dct | 16384 | resident | OTFFT-avx2 | split | 12/12 | 0.04 (1.06) | 0.04 (1.05) | 0.977 | 0.966 - 1.008 | 0.72 | 9 | same |
| dct | 32768 | fresh | OTFFT-avx2 | split | 12/12 | 0.09 (1.04) | 0.09 (1.20) | 0.986 | 0.970 - 1.001 | 0.76 | 5 | same |
| dct | 32768 | resident | OTFFT-avx2 | split | 12/12 | 0.09 (1.03) | 0.09 (1.21) | 0.993 | 0.974 - 1.004 | 0.67 | 5 | same |
| dct | 65536 | fresh | OTFFT-avx2 | split | 12/12 | 0.19 (1.08) | 0.19 (1.09) | 0.993 | 0.981 - 1.010 | 0.62 | 5 | same |
| dct | 65536 | resident | OTFFT-avx2 | split | 12/12 | 0.18 (1.09) | 0.18 (1.11) | 1.001 | 0.982 - 1.017 | 0.53 | 7 | same |
| dct | 100000 | fresh | OTFFT-avx2 | split | 12/12 | 0.30 (1.05) | 0.30 (1.05) | 0.982 | 0.965 - 1.005 | 0.78 | 9 | same |
| dct | 100000 | resident | OTFFT-avx2 | split | 12/12 | 0.29 (1.05) | 0.29 (1.07) | 0.986 | 0.957 - 1.002 | 0.76 | 11 | same |
| dct | 131072 | fresh | OTFFT-avx2 | split | 12/12 | 0.37 (1.09) | 0.36 (1.04) | 0.987 | 0.968 - 1.001 | 0.78 | 6 | same |
| dct | 131072 | resident | OTFFT-avx2 | split | 12/12 | 0.34 (1.10) | 0.34 (1.10) | 0.995 | 0.974 - 1.012 | 0.63 | 8 | same |
| dct | 262144 | fresh | OTFFT-avx2 | split | 12/12 | 1.12 (1.08) | 1.10 (1.10) | 0.989 | 0.970 - 1.004 | 0.73 | 6 | same |
| dct | 262144 | resident | OTFFT-avx2 | split | 12/12 | 0.94 (1.05) | 0.93 (1.11) | 0.988 | 0.964 - 1.007 | 0.71 | 10 | same |
| dct | 524288 | fresh | OTFFT-avx2 | split | 12/12 | 2.96 (1.05) | 2.97 (1.05) | 1.003 | 0.989 - 1.021 | 0.42 | 5 | same |
| dct | 524288 | resident | OTFFT-avx2 | split | 12/12 | 2.47 (1.05) | 2.47 (1.06) | 0.998 | 0.980 - 1.029 | 0.47 | 12 | same |
| dct | 1000000 | fresh | OTFFT-avx2 | split | 12/12 | 6.26 (1.14) | 6.27 (1.13) | 1.001 | 0.946 - 1.048 | 0.49 | 52 | unclear |
| dct | 1000000 | resident | OTFFT-avx2 | split | 12/12 | 5.50 (1.13) | 5.50 (1.13) | 0.999 | 0.945 - 1.033 | 0.58 | 40 | unclear |
| dct | 1048576 | fresh | OTFFT-avx2 | split | 12/12 | 4.76 (1.22) | 4.73 (1.10) | 0.993 | 0.973 - 1.019 | 0.58 | 11 | same |
| dct | 1048576 | resident | OTFFT-avx2 | split | 12/12 | 3.48 (1.32) | 3.54 (1.12) | 1.018 | 0.961 - 1.047 | 0.50 | 37 | unclear |
| dct | 2097152 | fresh | OTFFT-avx2 | split | 12/12 | 11.51 (1.17) | 11.48 (1.05) | 0.997 | 0.979 - 1.015 | 0.55 | 7 | same |
| dct | 2097152 | resident | OTFFT-avx2 | split | 12/12 | 10.08 (1.18) | 10.09 (1.08) | 1.001 | 0.986 - 1.020 | 0.49 | 6 | same |
| dct | 4194304 | fresh | OTFFT-avx2 | split | 12/12 | 26.34 (1.09) | 26.06 (1.03) | 0.990 | 0.975 - 1.012 | 0.64 | 7 | same |
| dct | 4194304 | resident | OTFFT-avx2 | split | 12/12 | 24.04 (1.11) | 23.76 (1.03) | 0.988 | 0.974 - 1.007 | 0.67 | 6 | same |
| dct | 8388608 | fresh | OTFFT-avx2 | split | 12/12 | 58.95 (1.13) | 58.17 (1.08) | 0.987 | 0.969 - 1.010 | 0.60 | 9 | same |
| dct | 8388608 | resident | OTFFT-avx2 | split | 12/12 | 53.86 (1.13) | 53.59 (1.08) | 0.995 | 0.969 - 1.021 | 0.53 | 14 | same |
| dct | 16777216 | fresh | OTFFT-avx2 | split | 12/12 | 128.07 (1.11) | 125.49 (1.08) | 0.980 | 0.949 - 1.001 | 0.70 | 15 | unclear |
| dct | 16777216 | resident | OTFFT-avx2 | split | 12/12 | 118.33 (1.11) | 115.84 (1.09) | 0.979 | 0.938 - 1.001 | 0.71 | 21 | unclear |
| real | 2 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.08) | 0.00 (1.14) | 1.024 | 0.981 - 1.044 | 0.37 | 19 | unclear |
| real | 2 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.16) | 1.024 | 0.976 - 1.043 | 0.43 | 22 | unclear |
| real | 4 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.04) | 0.00 (1.15) | 1.041 | 1.013 - 1.057 | 0.14 | 10 | slower |
| real | 4 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 1.022 | 0.993 - 1.030 | 0.33 | 7 | same |
| real | 8 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 1.034 | 1.003 - 1.046 | 0.17 | 9 | slower |
| real | 8 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.22) | 1.030 | 1.003 - 1.053 | 0.20 | 12 | unclear |
| real | 16 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.14) | 1.013 | 0.985 - 1.041 | 0.34 | 15 | unclear |
| real | 16 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.19) | 1.024 | 0.998 - 1.054 | 0.23 | 15 | unclear |
| real | 32 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.08) | 0.00 (1.07) | 0.999 | 0.964 - 1.017 | 0.61 | 15 | same |
| real | 32 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.09) | 0.00 (1.10) | 1.003 | 0.963 - 1.022 | 0.59 | 18 | same |
| real | 64 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.08) | 0.944 | 0.928 - 0.969 | 1.00 | 9 | faster |
| real | 64 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.10) | 0.955 | 0.925 - 0.974 | 0.94 | 14 | unclear |
| real | 128 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.04) | 0.00 (1.06) | 0.944 | 0.921 - 0.960 | 1.00 | 9 | faster |
| real | 128 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.09) | 0.925 | 0.892 - 0.948 | 1.00 | 18 | faster |
| real | 256 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.07) | 0.875 | 0.850 - 0.897 | 1.00 | 15 | faster |
| real | 256 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.06) | 0.914 | 0.891 - 0.937 | 1.00 | 13 | faster |
| real | 480 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.05) | 0.916 | 0.901 - 0.934 | 1.00 | 7 | faster |
| real | 480 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.04) | 0.927 | 0.907 - 0.945 | 1.00 | 9 | faster |
| real | 512 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.07) | 0.912 | 0.887 - 0.935 | 1.00 | 14 | faster |
| real | 512 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.06) | 0.922 | 0.897 - 0.947 | 1.00 | 15 | faster |
| real | 1000 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 0.936 | 0.919 - 0.954 | 1.00 | 7 | faster |
| real | 1000 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 0.932 | 0.915 - 0.948 | 1.00 | 7 | faster |
| real | 1024 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.06) | 0.936 | 0.907 - 0.956 | 1.00 | 14 | faster |
| real | 1024 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.06) | 0.924 | 0.897 - 0.946 | 1.00 | 14 | faster |
| real | 2048 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.09) | 0.954 | 0.918 - 0.968 | 0.94 | 14 | unclear |
| real | 2048 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.06) | 0.937 | 0.905 - 0.961 | 1.00 | 18 | faster |
| real | 3000 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.05) | 0.01 (1.05) | 0.952 | 0.933 - 0.974 | 1.00 | 10 | unclear |
| real | 3000 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 0.947 | 0.929 - 0.968 | 1.00 | 9 | faster |
| real | 4096 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.06) | 0.01 (1.06) | 0.952 | 0.926 - 0.979 | 0.99 | 15 | unclear |
| real | 4096 | resident | OTFFT-avx2 | split | 12/12 | 0.01 (1.06) | 0.01 (1.05) | 0.951 | 0.922 - 0.970 | 1.00 | 13 | unclear |
| real | 8192 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.06) | 0.01 (1.05) | 0.964 | 0.942 - 0.982 | 0.94 | 9 | unclear |
| real | 8192 | resident | OTFFT-avx2 | split | 12/12 | 0.01 (1.05) | 0.01 (1.05) | 0.957 | 0.942 - 0.977 | 0.97 | 7 | unclear |
| real | 10080 | fresh | OTFFT-avx2 | split | 12/12 | 0.02 (1.04) | 0.02 (1.06) | 0.966 | 0.944 - 0.986 | 0.94 | 10 | unclear |
| real | 10080 | resident | OTFFT-avx2 | split | 12/12 | 0.02 (1.05) | 0.02 (1.05) | 0.962 | 0.940 - 0.980 | 0.98 | 9 | unclear |
| real | 16384 | fresh | OTFFT-avx2 | split | 12/12 | 0.03 (1.04) | 0.03 (1.08) | 0.953 | 0.934 - 0.975 | 0.97 | 9 | unclear |
| real | 16384 | resident | OTFFT-avx2 | split | 12/12 | 0.03 (1.05) | 0.03 (1.08) | 0.953 | 0.931 - 0.982 | 0.96 | 14 | unclear |
| real | 32768 | fresh | OTFFT-avx2 | split | 12/12 | 0.06 (1.07) | 0.06 (1.07) | 0.962 | 0.947 - 0.987 | 0.90 | 9 | unclear |
| real | 32768 | resident | OTFFT-avx2 | split | 12/12 | 0.06 (1.07) | 0.06 (1.08) | 0.964 | 0.938 - 0.984 | 0.88 | 12 | unclear |
| real | 65536 | fresh | OTFFT-avx2 | split | 12/12 | 0.22 (1.10) | 0.21 (1.07) | 0.982 | 0.949 - 1.007 | 0.74 | 18 | unclear |
| real | 65536 | resident | OTFFT-avx2 | split | 12/12 | 0.20 (1.10) | 0.20 (1.08) | 0.980 | 0.946 - 0.999 | 0.78 | 15 | unclear |
| real | 100000 | fresh | OTFFT-avx2 | split | 12/12 | 0.24 (1.09) | 0.23 (1.04) | 0.967 | 0.955 - 0.998 | 0.86 | 10 | same |
| real | 100000 | resident | OTFFT-avx2 | split | 12/12 | 0.23 (1.09) | 0.22 (1.08) | 0.964 | 0.949 - 0.998 | 0.81 | 13 | unclear |
| real | 131072 | fresh | OTFFT-avx2 | split | 12/12 | 0.29 (1.07) | 0.28 (1.05) | 0.980 | 0.951 - 0.996 | 0.85 | 11 | same |
| real | 131072 | resident | OTFFT-avx2 | split | 12/12 | 0.27 (1.11) | 0.26 (1.06) | 0.971 | 0.941 - 0.994 | 0.90 | 15 | unclear |
| real | 262144 | fresh | OTFFT-avx2 | split | 12/12 | 0.67 (1.10) | 0.65 (1.09) | 0.966 | 0.939 - 0.999 | 0.80 | 20 | unclear |
| real | 262144 | resident | OTFFT-avx2 | split | 12/12 | 0.59 (1.09) | 0.57 (1.11) | 0.972 | 0.947 - 1.005 | 0.72 | 18 | unclear |
| real | 524288 | fresh | OTFFT-avx2 | split | 12/12 | 1.35 (1.16) | 1.36 (1.08) | 1.003 | 0.995 - 1.027 | 0.38 | 6 | same |
| real | 524288 | resident | OTFFT-avx2 | split | 12/12 | 1.17 (1.18) | 1.16 (1.02) | 0.993 | 0.948 - 1.015 | 0.58 | 24 | unclear |
| real | 1000000 | fresh | OTFFT-avx2 | split | 12/12 | 3.02 (1.17) | 3.04 (1.19) | 1.004 | 0.964 - 1.032 | 0.52 | 23 | unclear |
| real | 1000000 | resident | OTFFT-avx2 | split | 12/12 | 1.76 (1.22) | 1.75 (1.24) | 0.990 | 0.918 - 1.017 | 0.65 | 52 | unclear |
| real | 1048576 | fresh | OTFFT-avx2 | split | 12/12 | 2.97 (1.15) | 2.96 (1.08) | 0.997 | 0.953 - 1.011 | 0.56 | 17 | same |
| real | 1048576 | resident | OTFFT-avx2 | split | 12/12 | 1.66 (1.24) | 1.62 (1.13) | 0.978 | 0.904 - 1.003 | 0.76 | 54 | unclear |
| real | 2097152 | fresh | OTFFT-avx2 | split | 12/12 | 5.60 (1.20) | 5.43 (1.14) | 0.970 | 0.884 - 1.000 | 0.68 | 75 | unclear |
| real | 2097152 | resident | OTFFT-avx2 | split | 12/12 | 3.75 (1.48) | 3.49 (1.20) | 0.929 | 0.837 - 0.982 | 0.82 | 126 | faster |
| real | 4194304 | fresh | OTFFT-avx2 | split | 12/12 | 12.94 (1.11) | 12.81 (1.06) | 0.990 | 0.975 - 1.025 | 0.63 | 13 | same |
| real | 4194304 | resident | OTFFT-avx2 | split | 12/12 | 10.06 (1.15) | 9.85 (1.09) | 0.980 | 0.952 - 1.044 | 0.66 | 42 | unclear |
| real | 8388608 | fresh | OTFFT-avx2 | split | 12/12 | 28.03 (1.06) | 28.13 (1.06) | 1.003 | 0.963 - 1.043 | 0.42 | 32 | unclear |
| real | 8388608 | resident | OTFFT-avx2 | split | 12/12 | 22.82 (1.08) | 23.08 (1.07) | 1.011 | 0.974 - 1.058 | 0.33 | 34 | unclear |
| real | 16777216 | fresh | OTFFT-avx2 | split | 12/12 | 58.31 (1.08) | 58.49 (1.08) | 1.003 | 0.995 - 1.023 | 0.40 | 4 | same |
| real | 16777216 | resident | OTFFT-avx2 | split | 12/12 | 47.61 (1.10) | 48.33 (1.09) | 1.015 | 0.999 - 1.024 | 0.28 | 3 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.07) | 1.057 | 1.036 - 1.068 | 0.04 | 5 | slower |
| dct | 2 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.10) | 0.00 (1.15) | 0.957 | 0.927 - 0.968 | 0.87 | 9 | unclear |
| dct | 4 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.04) | 1.039 | 1.021 - 1.050 | 0.05 | 4 | slower |
| dct | 4 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.05) | 1.020 | 0.990 - 1.031 | 0.41 | 8 | unclear |
| dct | 8 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.13) | 1.027 | 1.000 - 1.042 | 0.20 | 9 | unclear |
| dct | 8 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.16) | 1.011 | 0.989 - 1.024 | 0.39 | 6 | same |
| dct | 16 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.20) | 0.00 (1.10) | 1.008 | 0.986 - 1.015 | 0.48 | 5 | same |
| dct | 16 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.13) | 1.029 | 1.004 - 1.041 | 0.18 | 7 | unclear |
| dct | 32 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.09) | 0.00 (1.11) | 1.016 | 0.979 - 1.023 | 0.48 | 10 | same |
| dct | 32 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.08) | 0.00 (1.10) | 1.017 | 0.989 - 1.025 | 0.42 | 7 | same |
| dct | 64 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.07) | 0.984 | 0.964 - 1.001 | 0.77 | 7 | same |
| dct | 64 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.06) | 0.982 | 0.960 - 0.993 | 0.90 | 6 | same |
| dct | 128 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.05) | 0.978 | 0.953 - 0.993 | 0.94 | 9 | same |
| dct | 128 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.09) | 0.00 (1.04) | 0.978 | 0.955 - 0.990 | 0.95 | 7 | same |
| dct | 256 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 0.940 | 0.918 - 0.949 | 1.00 | 6 | faster |
| dct | 256 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.04) | 0.00 (1.05) | 0.951 | 0.933 - 0.966 | 1.00 | 6 | unclear |
| dct | 480 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.04) | 0.936 | 0.919 - 0.953 | 1.00 | 7 | faster |
| dct | 480 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.04) | 0.942 | 0.920 - 0.955 | 1.00 | 7 | faster |
| dct | 512 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.04) | 0.00 (1.05) | 0.964 | 0.945 - 0.976 | 1.00 | 6 | unclear |
| dct | 512 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.04) | 0.00 (1.05) | 0.962 | 0.947 - 0.977 | 1.00 | 5 | unclear |
| dct | 1000 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.14) | 0.00 (1.05) | 0.948 | 0.926 - 0.975 | 0.99 | 14 | faster |
| dct | 1000 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.05) | 0.954 | 0.928 - 0.976 | 0.98 | 13 | unclear |
| dct | 1024 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.04) | 0.00 (1.04) | 0.974 | 0.957 - 0.984 | 0.99 | 4 | same |
| dct | 1024 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.04) | 0.00 (1.04) | 0.968 | 0.952 - 0.977 | 1.00 | 4 | same |
| dct | 2048 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.04) | 0.00 (1.07) | 0.969 | 0.955 - 0.984 | 0.94 | 5 | same |
| dct | 2048 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.04) | 0.00 (1.14) | 0.963 | 0.947 - 0.982 | 0.85 | 7 | unclear |
| dct | 3000 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.04) | 0.01 (1.06) | 0.959 | 0.945 - 0.981 | 0.94 | 7 | unclear |
| dct | 3000 | resident | OTFFT-avx2 | split | 12/12 | 0.01 (1.04) | 0.01 (1.06) | 0.957 | 0.944 - 0.979 | 0.94 | 7 | unclear |
| dct | 4096 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.26) | 0.01 (1.06) | 0.975 | 0.908 - 0.988 | 0.90 | 36 | unclear |
| dct | 4096 | resident | OTFFT-avx2 | split | 12/12 | 0.01 (1.27) | 0.01 (1.06) | 0.976 | 0.913 - 0.991 | 0.91 | 33 | unclear |
| dct | 8192 | fresh | OTFFT-avx2 | split | 12/12 | 0.02 (1.08) | 0.02 (2.64) | 0.984 | 0.965 - 0.998 | 0.75 | 6 | same |
| dct | 8192 | resident | OTFFT-avx2 | split | 12/12 | 0.02 (1.07) | 0.02 (2.72) | 0.983 | 0.962 - 1.009 | 0.73 | 11 | same |
| dct | 10080 | fresh | OTFFT-avx2 | split | 12/12 | 0.03 (1.07) | 0.03 (1.10) | 0.968 | 0.943 - 0.988 | 0.81 | 11 | unclear |
| dct | 10080 | resident | OTFFT-avx2 | split | 12/12 | 0.02 (1.08) | 0.02 (1.12) | 0.966 | 0.940 - 0.991 | 0.80 | 14 | unclear |
| dct | 16384 | fresh | OTFFT-avx2 | split | 12/12 | 0.05 (4.09) | 0.05 (1.06) | 0.984 | 0.970 - 0.994 | 0.85 | 3 | same |
| dct | 16384 | resident | OTFFT-avx2 | split | 12/12 | 0.04 (4.21) | 0.04 (1.06) | 0.983 | 0.967 - 0.999 | 0.76 | 6 | same |
| dct | 32768 | fresh | OTFFT-avx2 | split | 12/12 | 0.10 (1.11) | 0.09 (1.06) | 0.984 | 0.963 - 1.004 | 0.74 | 9 | same |
| dct | 32768 | resident | OTFFT-avx2 | split | 12/12 | 0.09 (1.08) | 0.09 (1.09) | 0.986 | 0.975 - 1.007 | 0.65 | 6 | same |
| dct | 65536 | fresh | OTFFT-avx2 | split | 12/12 | 0.20 (1.11) | 0.20 (1.09) | 1.000 | 0.963 - 1.013 | 0.57 | 13 | same |
| dct | 65536 | resident | OTFFT-avx2 | split | 12/12 | 0.19 (1.13) | 0.19 (1.11) | 0.997 | 0.958 - 1.026 | 0.54 | 24 | same |
| dct | 100000 | fresh | OTFFT-avx2 | split | 12/12 | 0.31 (1.09) | 0.30 (1.06) | 0.965 | 0.944 - 0.984 | 0.90 | 9 | unclear |
| dct | 100000 | resident | OTFFT-avx2 | split | 12/12 | 0.30 (1.08) | 0.28 (1.06) | 0.959 | 0.943 - 0.976 | 0.91 | 6 | unclear |
| dct | 131072 | fresh | OTFFT-avx2 | split | 12/12 | 0.37 (1.09) | 0.37 (1.12) | 0.988 | 0.957 - 1.010 | 0.61 | 15 | same |
| dct | 131072 | resident | OTFFT-avx2 | split | 12/12 | 0.35 (1.13) | 0.35 (1.11) | 0.995 | 0.969 - 1.029 | 0.54 | 18 | same |
| dct | 262144 | fresh | OTFFT-avx2 | split | 12/12 | 1.11 (1.11) | 1.12 (1.10) | 1.009 | 0.978 - 1.028 | 0.50 | 13 | same |
| dct | 262144 | resident | OTFFT-avx2 | split | 12/12 | 0.94 (1.11) | 0.94 (1.12) | 1.000 | 0.963 - 1.038 | 0.53 | 28 | unclear |
| dct | 524288 | fresh | OTFFT-avx2 | split | 12/12 | 3.00 (1.22) | 3.07 (1.09) | 1.025 | 0.969 - 1.051 | 0.47 | 33 | unclear |
| dct | 524288 | resident | OTFFT-avx2 | split | 12/12 | 2.49 (1.31) | 2.52 (1.09) | 1.014 | 0.971 - 1.029 | 0.42 | 17 | same |
| dct | 1000000 | fresh | OTFFT-avx2 | split | 12/12 | 6.22 (1.07) | 6.20 (1.12) | 0.996 | 0.939 - 1.008 | 0.67 | 25 | unclear |
| dct | 1000000 | resident | OTFFT-avx2 | split | 12/12 | 5.44 (1.08) | 5.41 (1.12) | 0.994 | 0.925 - 1.006 | 0.68 | 35 | unclear |
| dct | 1048576 | fresh | OTFFT-avx2 | split | 12/12 | 4.80 (1.14) | 4.68 (1.06) | 0.975 | 0.941 - 1.007 | 0.72 | 24 | unclear |
| dct | 1048576 | resident | OTFFT-avx2 | split | 12/12 | 3.56 (1.22) | 3.53 (1.09) | 0.991 | 0.930 - 1.021 | 0.67 | 44 | unclear |
| dct | 2097152 | fresh | OTFFT-avx2 | split | 12/12 | 11.46 (1.12) | 11.40 (1.08) | 0.995 | 0.972 - 1.022 | 0.49 | 13 | same |
| dct | 2097152 | resident | OTFFT-avx2 | split | 12/12 | 10.00 (1.13) | 10.04 (1.09) | 1.004 | 0.984 - 1.026 | 0.42 | 9 | same |
| dct | 4194304 | fresh | OTFFT-avx2 | split | 12/12 | 26.72 (1.05) | 26.71 (1.07) | 1.000 | 0.976 - 1.021 | 0.53 | 10 | same |
| dct | 4194304 | resident | OTFFT-avx2 | split | 12/12 | 24.51 (1.05) | 24.50 (1.07) | 1.000 | 0.976 - 1.024 | 0.55 | 12 | same |
| dct | 8388608 | fresh | OTFFT-avx2 | split | 12/12 | 60.14 (1.07) | 59.36 (1.06) | 0.987 | 0.970 - 1.011 | 0.65 | 9 | same |
| dct | 8388608 | resident | OTFFT-avx2 | split | 12/12 | 55.52 (1.07) | 54.86 (1.07) | 0.988 | 0.966 - 1.013 | 0.65 | 11 | same |
| dct | 16777216 | fresh | OTFFT-avx2 | split | 12/12 | 127.25 (1.07) | 127.95 (1.19) | 1.006 | 0.981 - 1.021 | 0.44 | 8 | same |
| dct | 16777216 | resident | OTFFT-avx2 | split | 12/12 | 118.06 (1.06) | 118.62 (1.20) | 1.005 | 0.980 - 1.020 | 0.51 | 8 | same |
| real | 2 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.22) | 0.00 (1.06) | 0.972 | 0.955 - 0.995 | 0.82 | 9 | same |
| real | 2 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.19) | 0.00 (1.05) | 0.982 | 0.953 - 1.000 | 0.76 | 12 | same |
| real | 4 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.18) | 0.00 (1.06) | 1.009 | 0.994 - 1.022 | 0.37 | 4 | same |
| real | 4 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.13) | 0.00 (1.07) | 0.982 | 0.971 - 1.000 | 0.72 | 5 | same |
| real | 8 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.24) | 0.00 (1.20) | 1.000 | 0.967 - 1.019 | 0.54 | 14 | same |
| real | 8 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.43) | 0.00 (1.05) | 0.987 | 0.909 - 1.000 | 0.68 | 45 | unclear |
| real | 16 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.13) | 0.00 (1.09) | 0.983 | 0.959 - 1.000 | 0.74 | 9 | same |
| real | 16 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.19) | 0.00 (1.14) | 0.995 | 0.979 - 1.010 | 0.58 | 5 | same |
| real | 32 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.07) | 0.960 | 0.950 - 0.990 | 0.81 | 9 | unclear |
| real | 32 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.06) | 0.954 | 0.947 - 0.972 | 0.89 | 4 | unclear |
| real | 64 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.08) | 0.00 (1.04) | 0.912 | 0.903 - 0.929 | 1.00 | 4 | faster |
| real | 64 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.09) | 0.00 (1.15) | 0.918 | 0.906 - 0.943 | 0.93 | 9 | faster |
| real | 128 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.08) | 0.00 (1.10) | 0.902 | 0.892 - 0.922 | 0.99 | 6 | faster |
| real | 128 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.07) | 0.00 (1.12) | 0.894 | 0.881 - 0.911 | 0.98 | 6 | faster |
| real | 256 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.06) | 0.851 | 0.842 - 0.871 | 1.00 | 6 | faster |
| real | 256 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.06) | 0.885 | 0.874 - 0.910 | 1.00 | 8 | faster |
| real | 480 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.05) | 0.922 | 0.908 - 0.940 | 1.00 | 6 | faster |
| real | 480 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.05) | 0.934 | 0.913 - 0.945 | 1.00 | 6 | faster |
| real | 512 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.06) | 0.882 | 0.874 - 0.904 | 1.00 | 6 | faster |
| real | 512 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.06) | 0.898 | 0.886 - 0.920 | 1.00 | 7 | faster |
| real | 1000 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 0.949 | 0.927 - 0.955 | 1.00 | 5 | faster |
| real | 1000 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 0.944 | 0.923 - 0.953 | 1.00 | 5 | faster |
| real | 1024 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.18) | 0.00 (1.05) | 0.909 | 0.898 - 0.934 | 1.00 | 8 | faster |
| real | 1024 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.06) | 0.895 | 0.887 - 0.923 | 1.00 | 8 | faster |
| real | 2048 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 0.911 | 0.903 - 0.939 | 1.00 | 8 | faster |
| real | 2048 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.04) | 0.00 (1.05) | 0.911 | 0.899 - 0.933 | 1.00 | 7 | faster |
| real | 3000 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.05) | 0.01 (1.04) | 0.964 | 0.941 - 0.976 | 0.99 | 7 | unclear |
| real | 3000 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.05) | 0.959 | 0.937 - 0.975 | 1.00 | 8 | unclear |
| real | 4096 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.14) | 0.01 (1.05) | 0.927 | 0.918 - 0.946 | 1.00 | 5 | faster |
| real | 4096 | resident | OTFFT-avx2 | split | 12/12 | 0.01 (1.14) | 0.01 (1.04) | 0.923 | 0.912 - 0.939 | 1.00 | 5 | faster |
| real | 8192 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.09) | 0.01 (1.07) | 0.945 | 0.932 - 0.962 | 0.97 | 6 | faster |
| real | 8192 | resident | OTFFT-avx2 | split | 12/12 | 0.01 (1.05) | 0.01 (1.05) | 0.940 | 0.926 - 0.958 | 0.99 | 6 | faster |
| real | 10080 | fresh | OTFFT-avx2 | split | 12/12 | 0.02 (1.11) | 0.02 (1.11) | 0.976 | 0.948 - 0.993 | 0.79 | 11 | unclear |
| real | 10080 | resident | OTFFT-avx2 | split | 12/12 | 0.02 (1.12) | 0.02 (1.12) | 0.964 | 0.942 - 0.984 | 0.81 | 10 | unclear |
| real | 16384 | fresh | OTFFT-avx2 | split | 12/12 | 0.03 (1.11) | 0.03 (1.05) | 0.941 | 0.922 - 0.963 | 0.97 | 10 | faster |
| real | 16384 | resident | OTFFT-avx2 | split | 12/12 | 0.03 (1.10) | 0.03 (1.06) | 0.941 | 0.911 - 0.958 | 0.98 | 13 | faster |
| real | 32768 | fresh | OTFFT-avx2 | split | 12/12 | 0.07 (1.09) | 0.06 (1.08) | 0.951 | 0.932 - 0.967 | 0.94 | 7 | unclear |
| real | 32768 | resident | OTFFT-avx2 | split | 12/12 | 0.06 (1.11) | 0.06 (1.06) | 0.948 | 0.930 - 0.976 | 0.91 | 12 | faster |
| real | 65536 | fresh | OTFFT-avx2 | split | 12/12 | 0.22 (1.07) | 0.21 (1.10) | 0.964 | 0.947 - 0.981 | 0.83 | 7 | unclear |
| real | 65536 | resident | OTFFT-avx2 | split | 12/12 | 0.20 (1.09) | 0.20 (1.11) | 0.972 | 0.947 - 0.984 | 0.82 | 7 | unclear |
| real | 100000 | fresh | OTFFT-avx2 | split | 12/12 | 0.24 (1.08) | 0.24 (1.07) | 0.980 | 0.953 - 1.000 | 0.78 | 12 | same |
| real | 100000 | resident | OTFFT-avx2 | split | 12/12 | 0.23 (1.09) | 0.22 (1.08) | 0.978 | 0.953 - 1.001 | 0.75 | 13 | same |
| real | 131072 | fresh | OTFFT-avx2 | split | 12/12 | 0.30 (1.06) | 0.28 (1.07) | 0.958 | 0.943 - 0.973 | 0.94 | 5 | unclear |
| real | 131072 | resident | OTFFT-avx2 | split | 12/12 | 0.28 (1.06) | 0.26 (1.10) | 0.953 | 0.935 - 0.975 | 0.87 | 9 | unclear |
| real | 262144 | fresh | OTFFT-avx2 | split | 12/12 | 0.67 (1.16) | 0.63 (1.08) | 0.946 | 0.918 - 0.975 | 0.92 | 19 | faster |
| real | 262144 | resident | OTFFT-avx2 | split | 12/12 | 0.59 (1.12) | 0.56 (1.13) | 0.949 | 0.930 - 0.985 | 0.82 | 17 | faster |
| real | 524288 | fresh | OTFFT-avx2 | split | 12/12 | 1.34 (1.10) | 1.33 (1.06) | 0.996 | 0.969 - 1.017 | 0.61 | 12 | same |
| real | 524288 | resident | OTFFT-avx2 | split | 12/12 | 1.17 (1.02) | 1.16 (1.02) | 0.998 | 0.990 - 1.007 | 0.59 | 2 | same |
| real | 1000000 | fresh | OTFFT-avx2 | split | 12/12 | 3.06 (1.20) | 3.04 (1.16) | 0.994 | 0.922 - 1.079 | 0.53 | 122 | unclear |
| real | 1000000 | resident | OTFFT-avx2 | split | 12/12 | 1.75 (1.23) | 1.76 (1.20) | 1.005 | 0.926 - 1.163 | 0.49 | 256 | unclear |
| real | 1048576 | fresh | OTFFT-avx2 | split | 12/12 | 2.98 (1.18) | 2.95 (1.06) | 0.990 | 0.980 - 0.998 | 0.78 | 2 | same |
| real | 1048576 | resident | OTFFT-avx2 | split | 12/12 | 1.64 (1.24) | 1.66 (1.15) | 1.013 | 0.996 - 1.020 | 0.32 | 3 | same |
| real | 2097152 | fresh | OTFFT-avx2 | split | 12/12 | 5.70 (1.21) | 5.74 (1.10) | 1.006 | 0.950 - 1.042 | 0.49 | 43 | unclear |
| real | 2097152 | resident | OTFFT-avx2 | split | 12/12 | 4.03 (1.39) | 4.15 (1.17) | 1.028 | 0.955 - 1.082 | 0.43 | 77 | unclear |
| real | 4194304 | fresh | OTFFT-avx2 | split | 12/12 | 13.12 (1.07) | 13.11 (1.04) | 0.999 | 0.968 - 1.011 | 0.65 | 10 | same |
| real | 4194304 | resident | OTFFT-avx2 | split | 12/12 | 10.28 (1.07) | 10.21 (1.07) | 0.994 | 0.966 - 1.027 | 0.55 | 19 | same |
| real | 8388608 | fresh | OTFFT-avx2 | split | 12/12 | 28.46 (1.05) | 28.28 (1.05) | 0.993 | 0.971 - 1.012 | 0.65 | 9 | same |
| real | 8388608 | resident | OTFFT-avx2 | split | 12/12 | 23.01 (1.06) | 23.08 (1.06) | 1.003 | 0.973 - 1.018 | 0.56 | 11 | same |
| real | 16777216 | fresh | OTFFT-avx2 | split | 12/12 | 65.31 (1.22) | 63.38 (1.10) | 0.970 | 0.947 - 1.008 | 0.64 | 20 | unclear |
| real | 16777216 | resident | OTFFT-avx2 | split | 12/12 | 55.02 (1.25) | 53.76 (1.11) | 0.977 | 0.953 - 1.017 | 0.60 | 22 | same |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | split | 1.049 | scatter slower, contiguous slower |
| dct | 2 | resident | OTFFT-avx2 | split | 0.951 | scatter faster, contiguous unclear |
| dct | 4 | fresh | OTFFT-avx2 | split | 1.032 | scatter unclear, contiguous slower |
| dct | 4 | resident | OTFFT-avx2 | split | 1.011 | scatter same, contiguous unclear |
| dct | 8 | fresh | OTFFT-avx2 | split | 1.020 | scatter unclear, contiguous unclear |
| dct | 8 | resident | OTFFT-avx2 | split | 1.005 | scatter same, contiguous same |
| dct | 16 | fresh | OTFFT-avx2 | split | 1.008 | scatter same, contiguous same |
| dct | 16 | resident | OTFFT-avx2 | split | 1.027 | scatter unclear, contiguous unclear |
| dct | 32 | fresh | OTFFT-avx2 | split | 1.007 | scatter same, contiguous same |
| dct | 32 | resident | OTFFT-avx2 | split | 1.007 | scatter same, contiguous same |
| dct | 64 | fresh | OTFFT-avx2 | split | 0.976 | scatter same, contiguous same |
| dct | 64 | resident | OTFFT-avx2 | split | 0.975 | scatter unclear, contiguous same |
| dct | 128 | fresh | OTFFT-avx2 | split | 0.971 | scatter unclear, contiguous same |
| dct | 128 | resident | OTFFT-avx2 | split | 0.971 | scatter unclear, contiguous same |
| dct | 256 | fresh | OTFFT-avx2 | split | 0.934 | scatter faster, contiguous faster |
| dct | 256 | resident | OTFFT-avx2 | split | 0.948 | scatter faster, contiguous unclear |
| dct | 480 | fresh | OTFFT-avx2 | split | 0.942 | scatter faster, contiguous faster |
| dct | 480 | resident | OTFFT-avx2 | split | 0.947 | scatter unclear, contiguous faster |
| dct | 512 | fresh | OTFFT-avx2 | split | 0.959 | scatter unclear, contiguous unclear |
| dct | 512 | resident | OTFFT-avx2 | split | 0.960 | scatter unclear, contiguous unclear |
| dct | 1000 | fresh | OTFFT-avx2 | split | 0.956 | scatter unclear, contiguous faster |
| dct | 1000 | resident | OTFFT-avx2 | split | 0.959 | scatter unclear, contiguous unclear |
| dct | 1024 | fresh | OTFFT-avx2 | split | 0.974 | scatter same, contiguous same |
| dct | 1024 | resident | OTFFT-avx2 | split | 0.963 | scatter unclear, contiguous same |
| dct | 2048 | fresh | OTFFT-avx2 | split | 0.966 | scatter unclear, contiguous same |
| dct | 2048 | resident | OTFFT-avx2 | split | 0.961 | scatter unclear, contiguous unclear |
| dct | 3000 | fresh | OTFFT-avx2 | split | 0.970 | scatter same, contiguous unclear |
| dct | 3000 | resident | OTFFT-avx2 | split | 0.963 | scatter same, contiguous unclear |
| dct | 4096 | fresh | OTFFT-avx2 | split | 0.973 | scatter unclear, contiguous unclear |
| dct | 4096 | resident | OTFFT-avx2 | split | 0.975 | scatter same, contiguous unclear |
| dct | 8192 | fresh | OTFFT-avx2 | split | 0.980 | scatter same, contiguous same |
| dct | 8192 | resident | OTFFT-avx2 | split | 0.979 | scatter same, contiguous same |
| dct | 10080 | fresh | OTFFT-avx2 | split | 0.973 | scatter same, contiguous unclear |
| dct | 10080 | resident | OTFFT-avx2 | split | 0.969 | scatter same, contiguous unclear |
| dct | 16384 | fresh | OTFFT-avx2 | split | 0.981 | scatter same, contiguous same |
| dct | 16384 | resident | OTFFT-avx2 | split | 0.980 | scatter same, contiguous same |
| dct | 32768 | fresh | OTFFT-avx2 | split | 0.985 | scatter same, contiguous same |
| dct | 32768 | resident | OTFFT-avx2 | split | 0.989 | scatter same, contiguous same |
| dct | 65536 | fresh | OTFFT-avx2 | split | 0.997 | scatter same, contiguous same |
| dct | 65536 | resident | OTFFT-avx2 | split | 0.999 | scatter same, contiguous same |
| dct | 100000 | fresh | OTFFT-avx2 | split | 0.974 | scatter same, contiguous unclear |
| dct | 100000 | resident | OTFFT-avx2 | split | 0.972 | scatter same, contiguous unclear |
| dct | 131072 | fresh | OTFFT-avx2 | split | 0.988 | scatter same, contiguous same |
| dct | 131072 | resident | OTFFT-avx2 | split | 0.995 | scatter same, contiguous same |
| dct | 262144 | fresh | OTFFT-avx2 | split | 0.999 | scatter same, contiguous same |
| dct | 262144 | resident | OTFFT-avx2 | split | 0.994 | scatter same, contiguous unclear |
| dct | 524288 | fresh | OTFFT-avx2 | split | 1.014 | scatter same, contiguous unclear |
| dct | 524288 | resident | OTFFT-avx2 | split | 1.006 | scatter same, contiguous same |
| dct | 1000000 | fresh | OTFFT-avx2 | split | 0.998 | scatter unclear, contiguous unclear |
| dct | 1000000 | resident | OTFFT-avx2 | split | 0.997 | scatter unclear, contiguous unclear |
| dct | 1048576 | fresh | OTFFT-avx2 | split | 0.984 | scatter same, contiguous unclear |
| dct | 1048576 | resident | OTFFT-avx2 | split | 1.004 | scatter unclear, contiguous unclear |
| dct | 2097152 | fresh | OTFFT-avx2 | split | 0.996 | scatter same, contiguous same |
| dct | 2097152 | resident | OTFFT-avx2 | split | 1.003 | scatter same, contiguous same |
| dct | 4194304 | fresh | OTFFT-avx2 | split | 0.995 | scatter same, contiguous same |
| dct | 4194304 | resident | OTFFT-avx2 | split | 0.994 | scatter same, contiguous same |
| dct | 8388608 | fresh | OTFFT-avx2 | split | 0.987 | scatter same, contiguous same |
| dct | 8388608 | resident | OTFFT-avx2 | split | 0.992 | scatter same, contiguous same |
| dct | 16777216 | fresh | OTFFT-avx2 | split | 0.993 | scatter unclear, contiguous same |
| dct | 16777216 | resident | OTFFT-avx2 | split | 0.992 | scatter unclear, contiguous same |
| real | 2 | fresh | OTFFT-avx2 | split | 0.998 | scatter unclear, contiguous same |
| real | 2 | resident | OTFFT-avx2 | split | 1.003 | scatter unclear, contiguous same |
| real | 4 | fresh | OTFFT-avx2 | split | 1.025 | scatter slower, contiguous same |
| real | 4 | resident | OTFFT-avx2 | split | 1.002 | scatter same, contiguous same |
| real | 8 | fresh | OTFFT-avx2 | split | 1.017 | scatter slower, contiguous same |
| real | 8 | resident | OTFFT-avx2 | split | 1.008 | scatter unclear, contiguous unclear |
| real | 16 | fresh | OTFFT-avx2 | split | 0.998 | scatter unclear, contiguous same |
| real | 16 | resident | OTFFT-avx2 | split | 1.010 | scatter unclear, contiguous same |
| real | 32 | fresh | OTFFT-avx2 | split | 0.979 | scatter same, contiguous unclear |
| real | 32 | resident | OTFFT-avx2 | split | 0.978 | scatter same, contiguous unclear |
| real | 64 | fresh | OTFFT-avx2 | split | 0.928 | scatter faster, contiguous faster |
| real | 64 | resident | OTFFT-avx2 | split | 0.936 | scatter unclear, contiguous faster |
| real | 128 | fresh | OTFFT-avx2 | split | 0.923 | scatter faster, contiguous faster |
| real | 128 | resident | OTFFT-avx2 | split | 0.909 | scatter faster, contiguous faster |
| real | 256 | fresh | OTFFT-avx2 | split | 0.863 | scatter faster, contiguous faster |
| real | 256 | resident | OTFFT-avx2 | split | 0.899 | scatter faster, contiguous faster |
| real | 480 | fresh | OTFFT-avx2 | split | 0.919 | scatter faster, contiguous faster |
| real | 480 | resident | OTFFT-avx2 | split | 0.930 | scatter faster, contiguous faster |
| real | 512 | fresh | OTFFT-avx2 | split | 0.897 | scatter faster, contiguous faster |
| real | 512 | resident | OTFFT-avx2 | split | 0.910 | scatter faster, contiguous faster |
| real | 1000 | fresh | OTFFT-avx2 | split | 0.942 | scatter faster, contiguous faster |
| real | 1000 | resident | OTFFT-avx2 | split | 0.938 | scatter faster, contiguous faster |
| real | 1024 | fresh | OTFFT-avx2 | split | 0.922 | scatter faster, contiguous faster |
| real | 1024 | resident | OTFFT-avx2 | split | 0.910 | scatter faster, contiguous faster |
| real | 2048 | fresh | OTFFT-avx2 | split | 0.932 | scatter unclear, contiguous faster |
| real | 2048 | resident | OTFFT-avx2 | split | 0.924 | scatter faster, contiguous faster |
| real | 3000 | fresh | OTFFT-avx2 | split | 0.958 | scatter unclear, contiguous unclear |
| real | 3000 | resident | OTFFT-avx2 | split | 0.953 | scatter faster, contiguous unclear |
| real | 4096 | fresh | OTFFT-avx2 | split | 0.939 | scatter unclear, contiguous faster |
| real | 4096 | resident | OTFFT-avx2 | split | 0.937 | scatter unclear, contiguous faster |
| real | 8192 | fresh | OTFFT-avx2 | split | 0.954 | scatter unclear, contiguous faster |
| real | 8192 | resident | OTFFT-avx2 | split | 0.949 | scatter unclear, contiguous faster |
| real | 10080 | fresh | OTFFT-avx2 | split | 0.971 | scatter unclear, contiguous unclear |
| real | 10080 | resident | OTFFT-avx2 | split | 0.963 | scatter unclear, contiguous unclear |
| real | 16384 | fresh | OTFFT-avx2 | split | 0.947 | scatter unclear, contiguous faster |
| real | 16384 | resident | OTFFT-avx2 | split | 0.947 | scatter unclear, contiguous faster |
| real | 32768 | fresh | OTFFT-avx2 | split | 0.957 | scatter unclear, contiguous unclear |
| real | 32768 | resident | OTFFT-avx2 | split | 0.956 | scatter unclear, contiguous faster |
| real | 65536 | fresh | OTFFT-avx2 | split | 0.973 | scatter unclear, contiguous unclear |
| real | 65536 | resident | OTFFT-avx2 | split | 0.976 | scatter unclear, contiguous unclear |
| real | 100000 | fresh | OTFFT-avx2 | split | 0.974 | scatter same, contiguous same |
| real | 100000 | resident | OTFFT-avx2 | split | 0.971 | scatter unclear, contiguous same |
| real | 131072 | fresh | OTFFT-avx2 | split | 0.969 | scatter same, contiguous unclear |
| real | 131072 | resident | OTFFT-avx2 | split | 0.962 | scatter unclear, contiguous unclear |
| real | 262144 | fresh | OTFFT-avx2 | split | 0.956 | scatter unclear, contiguous faster |
| real | 262144 | resident | OTFFT-avx2 | split | 0.960 | scatter unclear, contiguous faster |
| real | 524288 | fresh | OTFFT-avx2 | split | 0.999 | scatter same, contiguous same |
| real | 524288 | resident | OTFFT-avx2 | split | 0.995 | scatter unclear, contiguous same |
| real | 1000000 | fresh | OTFFT-avx2 | split | 0.999 | scatter unclear, contiguous unclear |
| real | 1000000 | resident | OTFFT-avx2 | split | 0.998 | scatter unclear, contiguous unclear |
| real | 1048576 | fresh | OTFFT-avx2 | split | 0.994 | scatter same, contiguous same |
| real | 1048576 | resident | OTFFT-avx2 | split | 0.995 | scatter unclear, contiguous same |
| real | 2097152 | fresh | OTFFT-avx2 | split | 0.988 | scatter unclear, contiguous unclear |
| real | 2097152 | resident | OTFFT-avx2 | split | 0.977 | scatter faster, contiguous unclear |
| real | 4194304 | fresh | OTFFT-avx2 | split | 0.995 | scatter same, contiguous same |
| real | 4194304 | resident | OTFFT-avx2 | split | 0.987 | scatter unclear, contiguous same |
| real | 8388608 | fresh | OTFFT-avx2 | split | 0.998 | scatter unclear, contiguous same |
| real | 8388608 | resident | OTFFT-avx2 | split | 1.007 | scatter unclear, contiguous same |
| real | 16777216 | fresh | OTFFT-avx2 | split | 0.987 | scatter same, contiguous unclear |
| real | 16777216 | resident | OTFFT-avx2 | split | 0.996 | scatter same, contiguous same |

