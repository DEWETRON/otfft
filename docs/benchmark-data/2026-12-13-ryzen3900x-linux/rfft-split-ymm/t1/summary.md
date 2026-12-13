Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.09) | 0.00 (1.04) | 1.046 | 1.027 - 1.054 | 0.08 | 4 | slower |
| dct | 2 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.03) | 0.00 (1.07) | 0.936 | 0.931 - 0.972 | 0.97 | 10 | faster |
| dct | 4 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.03) | 0.00 (1.02) | 1.024 | 1.016 - 1.028 | 0.04 | 2 | same |
| dct | 4 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.03) | 0.00 (1.03) | 1.002 | 0.994 - 1.008 | 0.44 | 2 | same |
| dct | 8 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.09) | 0.00 (1.07) | 1.012 | 1.004 - 1.023 | 0.18 | 2 | same |
| dct | 8 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.12) | 0.00 (1.09) | 0.994 | 0.989 - 1.000 | 0.73 | 2 | same |
| dct | 16 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.03) | 0.00 (1.05) | 0.996 | 0.990 - 1.006 | 0.65 | 2 | same |
| dct | 16 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.06) | 1.013 | 1.009 - 1.018 | 0.00 | 2 | same |
| dct | 32 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.10) | 0.00 (1.07) | 0.987 | 0.937 - 0.998 | 0.80 | 20 | unclear |
| dct | 32 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.08) | 0.00 (1.06) | 0.995 | 0.952 - 1.003 | 0.66 | 14 | same |
| dct | 64 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.973 | 0.965 - 0.977 | 1.00 | 2 | same |
| dct | 64 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.966 | 0.956 - 0.972 | 1.00 | 2 | same |
| dct | 128 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.04) | 0.00 (1.03) | 0.956 | 0.951 - 0.964 | 1.00 | 2 | same |
| dct | 128 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.03) | 0.00 (1.01) | 0.953 | 0.950 - 0.956 | 1.00 | 2 | unclear |
| dct | 256 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.03) | 0.919 | 0.913 - 0.924 | 1.00 | 2 | faster |
| dct | 256 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.02) | 0.927 | 0.923 - 0.933 | 1.00 | 2 | faster |
| dct | 480 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.05) | 0.940 | 0.933 - 0.945 | 1.00 | 2 | faster |
| dct | 480 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.05) | 0.942 | 0.938 - 0.945 | 1.00 | 2 | faster |
| dct | 512 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.937 | 0.931 - 0.943 | 1.00 | 2 | faster |
| dct | 512 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.939 | 0.934 - 0.944 | 1.00 | 2 | faster |
| dct | 1000 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.03) | 0.00 (1.02) | 0.955 | 0.949 - 0.959 | 1.00 | 2 | unclear |
| dct | 1000 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.954 | 0.947 - 0.959 | 1.00 | 2 | unclear |
| dct | 1024 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.953 | 0.948 - 0.958 | 1.00 | 2 | unclear |
| dct | 1024 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.944 | 0.940 - 0.948 | 1.00 | 2 | faster |
| dct | 2048 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.02) | 0.957 | 0.952 - 0.964 | 1.00 | 2 | same |
| dct | 2048 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.953 | 0.950 - 0.960 | 1.00 | 2 | unclear |
| dct | 3000 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.02) | 0.01 (1.02) | 0.964 | 0.958 - 0.969 | 1.00 | 2 | same |
| dct | 3000 | resident | OTFFT-avx2 | split | 12/12 | 0.01 (1.01) | 0.01 (1.02) | 0.962 | 0.958 - 0.967 | 1.00 | 2 | same |
| dct | 4096 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.03) | 0.01 (1.02) | 0.968 | 0.963 - 0.979 | 1.00 | 2 | same |
| dct | 4096 | resident | OTFFT-avx2 | split | 12/12 | 0.01 (1.03) | 0.01 (1.01) | 0.965 | 0.958 - 0.973 | 1.00 | 2 | same |
| dct | 8192 | fresh | OTFFT-avx2 | split | 12/12 | 0.02 (1.02) | 0.02 (1.01) | 0.972 | 0.969 - 0.978 | 1.00 | 2 | same |
| dct | 8192 | resident | OTFFT-avx2 | split | 12/12 | 0.02 (1.02) | 0.02 (1.01) | 0.970 | 0.964 - 0.976 | 1.00 | 2 | same |
| dct | 10080 | fresh | OTFFT-avx2 | split | 12/12 | 0.02 (1.02) | 0.02 (1.04) | 0.973 | 0.963 - 0.979 | 0.94 | 2 | same |
| dct | 10080 | resident | OTFFT-avx2 | split | 12/12 | 0.02 (1.04) | 0.02 (1.03) | 0.966 | 0.959 - 0.973 | 1.00 | 2 | same |
| dct | 16384 | fresh | OTFFT-avx2 | split | 12/12 | 0.05 (1.02) | 0.04 (1.03) | 0.979 | 0.971 - 0.989 | 0.91 | 2 | same |
| dct | 16384 | resident | OTFFT-avx2 | split | 12/12 | 0.04 (1.02) | 0.04 (1.03) | 0.976 | 0.969 - 0.987 | 0.96 | 2 | same |
| dct | 32768 | fresh | OTFFT-avx2 | split | 12/12 | 0.09 (1.02) | 0.09 (1.02) | 0.985 | 0.975 - 0.989 | 1.00 | 2 | same |
| dct | 32768 | resident | OTFFT-avx2 | split | 12/12 | 0.09 (1.03) | 0.09 (1.05) | 0.979 | 0.973 - 0.984 | 0.91 | 2 | same |
| dct | 65536 | fresh | OTFFT-avx2 | split | 12/12 | 0.19 (1.02) | 0.19 (1.06) | 0.984 | 0.976 - 0.994 | 0.82 | 2 | same |
| dct | 65536 | resident | OTFFT-avx2 | split | 12/12 | 0.18 (1.03) | 0.18 (1.06) | 0.981 | 0.975 - 0.989 | 0.84 | 2 | same |
| dct | 100000 | fresh | OTFFT-avx2 | split | 12/12 | 0.30 (1.01) | 0.29 (1.01) | 0.972 | 0.968 - 0.977 | 1.00 | 2 | same |
| dct | 100000 | resident | OTFFT-avx2 | split | 12/12 | 0.28 (1.01) | 0.28 (1.06) | 0.972 | 0.969 - 0.974 | 0.92 | 2 | same |
| dct | 131072 | fresh | OTFFT-avx2 | split | 12/12 | 0.36 (1.05) | 0.35 (1.03) | 0.977 | 0.963 - 0.984 | 0.89 | 3 | same |
| dct | 131072 | resident | OTFFT-avx2 | split | 12/12 | 0.34 (1.03) | 0.33 (1.08) | 0.979 | 0.965 - 0.987 | 0.83 | 3 | same |
| dct | 262144 | fresh | OTFFT-avx2 | split | 12/12 | 1.10 (1.07) | 1.08 (1.06) | 0.988 | 0.976 - 0.996 | 0.81 | 2 | same |
| dct | 262144 | resident | OTFFT-avx2 | split | 12/12 | 0.97 (1.07) | 0.96 (1.05) | 0.985 | 0.976 - 0.995 | 0.88 | 2 | same |
| dct | 524288 | fresh | OTFFT-avx2 | split | 12/12 | 3.59 (1.03) | 3.57 (1.01) | 0.996 | 0.987 - 1.000 | 0.79 | 2 | same |
| dct | 524288 | resident | OTFFT-avx2 | split | 12/12 | 3.22 (1.02) | 3.21 (1.04) | 0.997 | 0.991 - 1.005 | 0.60 | 2 | same |
| dct | 1000000 | fresh | OTFFT-avx2 | split | 12/12 | 9.07 (1.01) | 9.08 (1.02) | 1.001 | 0.995 - 1.007 | 0.47 | 2 | same |
| dct | 1000000 | resident | OTFFT-avx2 | split | 12/12 | 8.34 (1.01) | 8.35 (1.04) | 1.001 | 0.994 - 1.010 | 0.49 | 2 | same |
| dct | 1048576 | fresh | OTFFT-avx2 | split | 12/12 | 9.22 (1.02) | 9.04 (1.01) | 0.980 | 0.976 - 0.987 | 1.00 | 2 | same |
| dct | 1048576 | resident | OTFFT-avx2 | split | 12/12 | 8.36 (1.02) | 8.22 (1.01) | 0.983 | 0.977 - 0.987 | 0.99 | 2 | same |
| dct | 2097152 | fresh | OTFFT-avx2 | split | 12/12 | 19.84 (1.02) | 19.51 (1.01) | 0.983 | 0.978 - 0.989 | 1.00 | 2 | same |
| dct | 2097152 | resident | OTFFT-avx2 | split | 12/12 | 18.53 (1.02) | 18.23 (1.01) | 0.984 | 0.975 - 0.988 | 0.99 | 2 | same |
| dct | 4194304 | fresh | OTFFT-avx2 | split | 12/12 | 42.76 (1.01) | 42.70 (1.01) | 0.998 | 0.995 - 1.001 | 0.72 | 2 | same |
| dct | 4194304 | resident | OTFFT-avx2 | split | 12/12 | 40.26 (1.01) | 40.17 (1.02) | 0.998 | 0.994 - 1.000 | 0.69 | 2 | same |
| dct | 8388608 | fresh | OTFFT-avx2 | split | 12/12 | 89.15 (1.09) | 88.94 (1.01) | 0.998 | 0.995 - 1.000 | 0.85 | 2 | same |
| dct | 8388608 | resident | OTFFT-avx2 | split | 12/12 | 84.08 (1.01) | 83.80 (1.01) | 0.997 | 0.993 - 0.999 | 0.85 | 2 | same |
| dct | 16777216 | fresh | OTFFT-avx2 | split | 12/12 | 206.04 (1.01) | 206.15 (1.01) | 1.001 | 0.998 - 1.004 | 0.42 | 2 | same |
| dct | 16777216 | resident | OTFFT-avx2 | split | 12/12 | 195.85 (1.01) | 196.05 (1.01) | 1.001 | 0.999 - 1.005 | 0.36 | 2 | same |
| real | 2 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.10) | 0.00 (1.10) | 0.976 | 0.915 - 1.020 | 0.71 | 58 | unclear |
| real | 2 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.08) | 0.00 (1.12) | 0.964 | 0.893 - 1.012 | 0.70 | 78 | unclear |
| real | 4 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.10) | 0.00 (1.02) | 1.022 | 1.019 - 1.029 | 0.08 | 2 | same |
| real | 4 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 1.008 | 0.996 - 1.011 | 0.35 | 2 | same |
| real | 8 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.18) | 0.00 (1.02) | 1.008 | 0.981 - 1.017 | 0.44 | 7 | same |
| real | 8 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.28) | 0.00 (1.02) | 1.003 | 0.990 - 1.010 | 0.37 | 2 | same |
| real | 16 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.03) | 0.998 | 0.992 - 1.002 | 0.59 | 2 | same |
| real | 16 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.01) | 1.010 | 1.002 - 1.012 | 0.12 | 2 | same |
| real | 32 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.15) | 0.00 (1.14) | 0.984 | 0.931 - 1.034 | 0.74 | 55 | unclear |
| real | 32 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.18) | 0.00 (1.19) | 0.973 | 0.969 - 1.038 | 0.76 | 24 | unclear |
| real | 64 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.08) | 0.945 | 0.935 - 0.958 | 0.93 | 3 | faster |
| real | 64 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.10) | 0.934 | 0.928 - 0.941 | 0.92 | 2 | faster |
| real | 128 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.06) | 0.926 | 0.922 - 0.932 | 1.00 | 2 | faster |
| real | 128 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.06) | 0.915 | 0.911 - 0.919 | 1.00 | 2 | faster |
| real | 256 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.869 | 0.863 - 0.874 | 1.00 | 2 | faster |
| real | 256 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.01) | 0.905 | 0.901 - 0.911 | 1.00 | 2 | faster |
| real | 480 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.03) | 0.922 | 0.916 - 0.929 | 1.00 | 2 | faster |
| real | 480 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.930 | 0.923 - 0.936 | 1.00 | 2 | faster |
| real | 512 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.910 | 0.907 - 0.918 | 1.00 | 2 | faster |
| real | 512 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.02) | 0.910 | 0.906 - 0.916 | 1.00 | 2 | faster |
| real | 1000 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.03) | 0.00 (1.02) | 0.935 | 0.930 - 0.939 | 1.00 | 2 | faster |
| real | 1000 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.04) | 0.00 (1.02) | 0.933 | 0.929 - 0.938 | 1.00 | 2 | faster |
| real | 1024 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.03) | 0.00 (1.02) | 0.917 | 0.912 - 0.925 | 1.00 | 2 | faster |
| real | 1024 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.911 | 0.902 - 0.915 | 1.00 | 2 | faster |
| real | 2048 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.03) | 0.00 (1.02) | 0.931 | 0.926 - 0.939 | 1.00 | 2 | faster |
| real | 2048 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.01) | 0.923 | 0.919 - 0.926 | 1.00 | 2 | faster |
| real | 3000 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.01) | 0.01 (1.02) | 0.955 | 0.949 - 0.961 | 1.00 | 2 | unclear |
| real | 3000 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.948 | 0.942 - 0.952 | 1.00 | 2 | faster |
| real | 4096 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.02) | 0.01 (1.01) | 0.945 | 0.939 - 0.950 | 1.00 | 2 | faster |
| real | 4096 | resident | OTFFT-avx2 | split | 12/12 | 0.01 (1.01) | 0.01 (1.02) | 0.943 | 0.938 - 0.947 | 1.00 | 2 | faster |
| real | 8192 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.02) | 0.01 (1.02) | 0.963 | 0.957 - 0.970 | 1.00 | 2 | same |
| real | 8192 | resident | OTFFT-avx2 | split | 12/12 | 0.01 (1.01) | 0.01 (1.03) | 0.962 | 0.956 - 0.965 | 1.00 | 2 | same |
| real | 10080 | fresh | OTFFT-avx2 | split | 12/12 | 0.02 (1.02) | 0.02 (1.03) | 0.960 | 0.955 - 0.966 | 1.00 | 2 | same |
| real | 10080 | resident | OTFFT-avx2 | split | 12/12 | 0.02 (1.02) | 0.02 (1.03) | 0.957 | 0.954 - 0.962 | 1.00 | 2 | same |
| real | 16384 | fresh | OTFFT-avx2 | split | 12/12 | 0.03 (1.03) | 0.03 (1.03) | 0.963 | 0.959 - 0.967 | 1.00 | 2 | same |
| real | 16384 | resident | OTFFT-avx2 | split | 12/12 | 0.03 (1.02) | 0.03 (1.03) | 0.958 | 0.953 - 0.965 | 1.00 | 2 | same |
| real | 32768 | fresh | OTFFT-avx2 | split | 12/12 | 0.06 (1.06) | 0.06 (1.02) | 0.972 | 0.965 - 0.978 | 1.00 | 2 | same |
| real | 32768 | resident | OTFFT-avx2 | split | 12/12 | 0.06 (1.06) | 0.06 (1.02) | 0.969 | 0.962 - 0.974 | 1.00 | 2 | same |
| real | 65536 | fresh | OTFFT-avx2 | split | 12/12 | 0.18 (1.08) | 0.17 (1.06) | 0.967 | 0.948 - 0.983 | 0.90 | 7 | unclear |
| real | 65536 | resident | OTFFT-avx2 | split | 12/12 | 0.17 (1.09) | 0.16 (1.06) | 0.968 | 0.947 - 0.981 | 0.90 | 6 | unclear |
| real | 100000 | fresh | OTFFT-avx2 | split | 12/12 | 0.24 (1.02) | 0.23 (1.01) | 0.967 | 0.963 - 0.972 | 1.00 | 2 | same |
| real | 100000 | resident | OTFFT-avx2 | split | 12/12 | 0.22 (1.02) | 0.22 (1.01) | 0.965 | 0.962 - 0.971 | 1.00 | 2 | same |
| real | 131072 | fresh | OTFFT-avx2 | split | 12/12 | 0.29 (1.01) | 0.28 (1.01) | 0.972 | 0.968 - 0.977 | 1.00 | 2 | same |
| real | 131072 | resident | OTFFT-avx2 | split | 12/12 | 0.27 (1.02) | 0.26 (1.02) | 0.969 | 0.964 - 0.972 | 1.00 | 2 | same |
| real | 262144 | fresh | OTFFT-avx2 | split | 12/12 | 0.71 (1.06) | 0.69 (1.03) | 0.979 | 0.973 - 0.989 | 0.93 | 2 | same |
| real | 262144 | resident | OTFFT-avx2 | split | 12/12 | 0.66 (1.05) | 0.65 (1.04) | 0.979 | 0.970 - 0.984 | 0.92 | 2 | same |
| real | 524288 | fresh | OTFFT-avx2 | split | 12/12 | 2.31 (1.05) | 2.28 (1.05) | 0.985 | 0.977 - 0.996 | 0.80 | 2 | same |
| real | 524288 | resident | OTFFT-avx2 | split | 12/12 | 1.94 (1.05) | 1.91 (1.04) | 0.984 | 0.977 - 0.993 | 0.85 | 2 | same |
| real | 1000000 | fresh | OTFFT-avx2 | split | 12/12 | 6.71 (1.03) | 6.66 (1.02) | 0.992 | 0.987 - 1.000 | 0.69 | 2 | same |
| real | 1000000 | resident | OTFFT-avx2 | split | 12/12 | 5.38 (1.07) | 5.33 (1.03) | 0.990 | 0.983 - 1.002 | 0.67 | 2 | same |
| real | 1048576 | fresh | OTFFT-avx2 | split | 12/12 | 6.40 (1.03) | 6.23 (1.01) | 0.974 | 0.963 - 0.980 | 1.00 | 2 | same |
| real | 1048576 | resident | OTFFT-avx2 | split | 12/12 | 5.14 (1.06) | 4.98 (1.01) | 0.970 | 0.955 - 0.975 | 1.00 | 3 | same |
| real | 2097152 | fresh | OTFFT-avx2 | split | 12/12 | 13.83 (1.03) | 13.51 (1.01) | 0.977 | 0.964 - 0.984 | 1.00 | 3 | same |
| real | 2097152 | resident | OTFFT-avx2 | split | 12/12 | 12.51 (1.03) | 12.19 (1.02) | 0.975 | 0.963 - 0.982 | 0.98 | 2 | same |
| real | 4194304 | fresh | OTFFT-avx2 | split | 12/12 | 28.46 (1.02) | 28.46 (1.02) | 1.000 | 0.994 - 1.006 | 0.49 | 2 | same |
| real | 4194304 | resident | OTFFT-avx2 | split | 12/12 | 25.66 (1.02) | 25.67 (1.02) | 1.000 | 0.994 - 1.006 | 0.51 | 2 | same |
| real | 8388608 | fresh | OTFFT-avx2 | split | 12/12 | 57.44 (1.02) | 57.23 (1.01) | 0.996 | 0.992 - 1.002 | 0.71 | 2 | same |
| real | 8388608 | resident | OTFFT-avx2 | split | 12/12 | 52.16 (1.02) | 51.96 (1.01) | 0.996 | 0.991 - 1.003 | 0.69 | 2 | same |
| real | 16777216 | fresh | OTFFT-avx2 | split | 12/12 | 146.75 (1.01) | 146.80 (1.01) | 1.000 | 0.998 - 1.003 | 0.42 | 2 | same |
| real | 16777216 | resident | OTFFT-avx2 | split | 12/12 | 136.00 (1.01) | 136.11 (1.02) | 1.001 | 0.998 - 1.003 | 0.38 | 2 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.08) | 0.00 (1.04) | 1.040 | 1.032 - 1.051 | 0.08 | 2 | slower |
| dct | 2 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.03) | 0.00 (1.12) | 0.950 | 0.925 - 0.964 | 0.91 | 9 | unclear |
| dct | 4 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.12) | 0.00 (1.02) | 1.016 | 1.006 - 1.024 | 0.15 | 2 | same |
| dct | 4 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.11) | 0.00 (1.06) | 1.000 | 0.992 - 1.002 | 0.59 | 2 | same |
| dct | 8 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.14) | 0.00 (1.18) | 1.004 | 0.994 - 1.010 | 0.37 | 2 | same |
| dct | 8 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.16) | 0.994 | 0.985 - 1.000 | 0.75 | 2 | same |
| dct | 16 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.03) | 0.00 (1.04) | 0.994 | 0.992 - 1.001 | 0.67 | 2 | same |
| dct | 16 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.02) | 1.009 | 1.006 - 1.018 | 0.12 | 2 | same |
| dct | 32 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.08) | 0.00 (1.08) | 0.987 | 0.980 - 1.001 | 0.76 | 3 | same |
| dct | 32 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.06) | 0.00 (1.05) | 0.994 | 0.983 - 0.999 | 0.77 | 2 | same |
| dct | 64 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.03) | 0.00 (1.07) | 0.971 | 0.961 - 0.975 | 0.92 | 2 | same |
| dct | 64 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.03) | 0.00 (1.02) | 0.962 | 0.958 - 0.967 | 1.00 | 2 | same |
| dct | 128 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.953 | 0.946 - 0.959 | 1.00 | 2 | unclear |
| dct | 128 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.950 | 0.946 - 0.955 | 1.00 | 2 | unclear |
| dct | 256 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.03) | 0.915 | 0.911 - 0.921 | 1.00 | 2 | faster |
| dct | 256 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.927 | 0.924 - 0.931 | 1.00 | 2 | faster |
| dct | 480 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.01) | 0.941 | 0.934 - 0.945 | 1.00 | 2 | faster |
| dct | 480 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.01) | 0.941 | 0.936 - 0.944 | 1.00 | 2 | faster |
| dct | 512 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.936 | 0.932 - 0.940 | 1.00 | 2 | faster |
| dct | 512 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.03) | 0.938 | 0.930 - 0.942 | 1.00 | 2 | faster |
| dct | 1000 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.02) | 0.962 | 0.954 - 0.964 | 1.00 | 2 | same |
| dct | 1000 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.956 | 0.952 - 0.960 | 1.00 | 2 | same |
| dct | 1024 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.02) | 0.953 | 0.947 - 0.956 | 1.00 | 2 | unclear |
| dct | 1024 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.02) | 0.945 | 0.939 - 0.948 | 1.00 | 2 | faster |
| dct | 2048 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.01) | 0.956 | 0.951 - 0.960 | 1.00 | 2 | same |
| dct | 2048 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.03) | 0.951 | 0.947 - 0.953 | 1.00 | 2 | unclear |
| dct | 3000 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.02) | 0.01 (1.02) | 0.963 | 0.960 - 0.967 | 1.00 | 2 | same |
| dct | 3000 | resident | OTFFT-avx2 | split | 12/12 | 0.01 (1.02) | 0.01 (1.02) | 0.961 | 0.958 - 0.965 | 1.00 | 2 | same |
| dct | 4096 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.15) | 0.01 (1.12) | 0.964 | 0.956 - 0.970 | 0.92 | 2 | same |
| dct | 4096 | resident | OTFFT-avx2 | split | 12/12 | 0.01 (1.16) | 0.01 (1.11) | 0.960 | 0.955 - 0.969 | 0.92 | 2 | same |
| dct | 8192 | fresh | OTFFT-avx2 | split | 12/12 | 0.02 (2.48) | 0.02 (3.31) | 0.965 | 0.962 - 0.970 | 0.92 | 2 | same |
| dct | 8192 | resident | OTFFT-avx2 | split | 12/12 | 0.02 (2.57) | 0.02 (3.42) | 0.962 | 0.957 - 0.967 | 0.92 | 2 | same |
| dct | 10080 | fresh | OTFFT-avx2 | split | 12/12 | 0.02 (1.04) | 0.02 (1.02) | 0.967 | 0.961 - 0.972 | 1.00 | 2 | same |
| dct | 10080 | resident | OTFFT-avx2 | split | 12/12 | 0.02 (1.05) | 0.02 (1.01) | 0.966 | 0.961 - 0.971 | 1.00 | 2 | same |
| dct | 16384 | fresh | OTFFT-avx2 | split | 12/12 | 0.05 (4.23) | 0.04 (1.93) | 0.970 | 0.964 - 0.977 | 0.85 | 2 | same |
| dct | 16384 | resident | OTFFT-avx2 | split | 12/12 | 0.04 (4.37) | 0.04 (1.96) | 0.973 | 0.967 - 0.977 | 0.92 | 2 | same |
| dct | 32768 | fresh | OTFFT-avx2 | split | 12/12 | 0.09 (1.05) | 0.09 (1.13) | 0.974 | 0.965 - 0.981 | 0.84 | 2 | same |
| dct | 32768 | resident | OTFFT-avx2 | split | 12/12 | 0.09 (1.05) | 0.09 (1.13) | 0.973 | 0.966 - 0.984 | 0.84 | 2 | same |
| dct | 65536 | fresh | OTFFT-avx2 | split | 12/12 | 0.26 (1.41) | 0.26 (1.08) | 1.003 | 0.962 - 1.031 | 0.55 | 24 | unclear |
| dct | 65536 | resident | OTFFT-avx2 | split | 12/12 | 0.25 (1.43) | 0.25 (1.08) | 1.005 | 0.964 - 1.033 | 0.53 | 24 | unclear |
| dct | 100000 | fresh | OTFFT-avx2 | split | 12/12 | 0.30 (1.04) | 0.29 (1.01) | 0.971 | 0.968 - 0.975 | 1.00 | 2 | same |
| dct | 100000 | resident | OTFFT-avx2 | split | 12/12 | 0.28 (1.04) | 0.28 (1.01) | 0.973 | 0.969 - 0.977 | 1.00 | 2 | same |
| dct | 131072 | fresh | OTFFT-avx2 | split | 12/12 | 0.36 (1.01) | 0.35 (1.01) | 0.979 | 0.974 - 0.980 | 1.00 | 2 | same |
| dct | 131072 | resident | OTFFT-avx2 | split | 12/12 | 0.34 (1.01) | 0.33 (1.01) | 0.975 | 0.972 - 0.977 | 1.00 | 2 | same |
| dct | 262144 | fresh | OTFFT-avx2 | split | 12/12 | 1.21 (1.11) | 1.19 (1.21) | 0.983 | 0.976 - 1.000 | 0.71 | 3 | same |
| dct | 262144 | resident | OTFFT-avx2 | split | 12/12 | 1.09 (1.12) | 1.07 (1.22) | 0.983 | 0.975 - 0.990 | 0.78 | 2 | same |
| dct | 524288 | fresh | OTFFT-avx2 | split | 12/12 | 3.87 (1.02) | 3.85 (1.06) | 0.995 | 0.991 - 1.002 | 0.69 | 2 | same |
| dct | 524288 | resident | OTFFT-avx2 | split | 12/12 | 3.54 (1.02) | 3.53 (1.07) | 0.998 | 0.992 - 1.001 | 0.65 | 2 | same |
| dct | 1000000 | fresh | OTFFT-avx2 | split | 12/12 | 8.65 (1.10) | 8.59 (1.14) | 0.993 | 0.952 - 0.999 | 0.72 | 12 | same |
| dct | 1000000 | resident | OTFFT-avx2 | split | 12/12 | 7.93 (1.11) | 7.89 (1.15) | 0.995 | 0.937 - 1.003 | 0.67 | 23 | unclear |
| dct | 1048576 | fresh | OTFFT-avx2 | split | 12/12 | 9.24 (1.02) | 9.04 (1.01) | 0.978 | 0.972 - 0.983 | 1.00 | 2 | same |
| dct | 1048576 | resident | OTFFT-avx2 | split | 12/12 | 8.39 (1.02) | 8.19 (1.02) | 0.976 | 0.971 - 0.982 | 1.00 | 2 | same |
| dct | 2097152 | fresh | OTFFT-avx2 | split | 12/12 | 22.20 (1.10) | 21.80 (1.01) | 0.982 | 0.979 - 0.987 | 0.92 | 2 | same |
| dct | 2097152 | resident | OTFFT-avx2 | split | 12/12 | 20.97 (1.11) | 20.61 (1.02) | 0.983 | 0.979 - 0.985 | 0.92 | 2 | same |
| dct | 4194304 | fresh | OTFFT-avx2 | split | 12/12 | 43.70 (1.01) | 43.50 (1.01) | 0.995 | 0.992 - 0.999 | 0.77 | 2 | same |
| dct | 4194304 | resident | OTFFT-avx2 | split | 12/12 | 41.27 (1.01) | 41.01 (1.01) | 0.994 | 0.990 - 0.998 | 0.85 | 2 | same |
| dct | 8388608 | fresh | OTFFT-avx2 | split | 12/12 | 109.63 (1.02) | 109.52 (1.01) | 0.999 | 0.996 - 1.003 | 0.56 | 2 | same |
| dct | 8388608 | resident | OTFFT-avx2 | split | 12/12 | 104.70 (1.03) | 104.49 (1.01) | 0.998 | 0.994 - 1.002 | 0.60 | 2 | same |
| dct | 16777216 | fresh | OTFFT-avx2 | split | 12/12 | 240.86 (1.16) | 240.15 (1.15) | 0.997 | 0.958 - 1.002 | 0.64 | 10 | same |
| dct | 16777216 | resident | OTFFT-avx2 | split | 12/12 | 230.83 (1.17) | 230.67 (1.15) | 0.999 | 0.959 - 1.003 | 0.56 | 11 | same |
| real | 2 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.10) | 0.00 (1.03) | 1.005 | 0.976 - 1.010 | 0.56 | 6 | same |
| real | 2 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.12) | 0.00 (1.04) | 1.000 | 0.982 - 1.012 | 0.56 | 5 | same |
| real | 4 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.03) | 0.00 (1.02) | 1.019 | 1.016 - 1.026 | 0.01 | 2 | same |
| real | 4 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.03) | 0.00 (1.02) | 1.004 | 0.989 - 1.008 | 0.52 | 2 | same |
| real | 8 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.16) | 1.008 | 1.003 - 1.023 | 0.25 | 2 | same |
| real | 8 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.05) | 0.00 (1.24) | 1.007 | 1.000 - 1.017 | 0.22 | 2 | same |
| real | 16 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 1.000 | 0.992 - 1.002 | 0.60 | 2 | same |
| real | 16 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.03) | 1.010 | 1.005 - 1.017 | 0.12 | 2 | same |
| real | 32 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.07) | 0.00 (1.09) | 0.983 | 0.977 - 1.015 | 0.75 | 8 | same |
| real | 32 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.03) | 0.00 (1.14) | 0.978 | 0.969 - 0.987 | 0.82 | 2 | same |
| real | 64 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.06) | 0.947 | 0.942 - 0.958 | 1.00 | 2 | faster |
| real | 64 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.09) | 0.937 | 0.932 - 0.946 | 0.92 | 2 | faster |
| real | 128 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.04) | 0.926 | 0.922 - 0.931 | 1.00 | 2 | faster |
| real | 128 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.06) | 0.921 | 0.914 - 0.927 | 1.00 | 2 | faster |
| real | 256 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.871 | 0.864 - 0.876 | 1.00 | 2 | faster |
| real | 256 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.01) | 0.905 | 0.900 - 0.912 | 1.00 | 2 | faster |
| real | 480 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.919 | 0.915 - 0.927 | 1.00 | 2 | faster |
| real | 480 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.01) | 0.928 | 0.923 - 0.931 | 1.00 | 2 | faster |
| real | 512 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.917 | 0.913 - 0.920 | 1.00 | 2 | faster |
| real | 512 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.916 | 0.910 - 0.921 | 1.00 | 2 | faster |
| real | 1000 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.932 | 0.926 - 0.935 | 1.00 | 2 | faster |
| real | 1000 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.01) | 0.928 | 0.923 - 0.932 | 1.00 | 2 | faster |
| real | 1024 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.02) | 0.921 | 0.915 - 0.926 | 1.00 | 2 | faster |
| real | 1024 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.01) | 0.914 | 0.911 - 0.919 | 1.00 | 2 | faster |
| real | 2048 | fresh | OTFFT-avx2 | split | 12/12 | 0.00 (1.02) | 0.00 (1.01) | 0.935 | 0.931 - 0.940 | 1.00 | 2 | faster |
| real | 2048 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.01) | 0.928 | 0.923 - 0.935 | 1.00 | 2 | faster |
| real | 3000 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.01) | 0.01 (1.02) | 0.952 | 0.947 - 0.956 | 1.00 | 2 | unclear |
| real | 3000 | resident | OTFFT-avx2 | split | 12/12 | 0.00 (1.01) | 0.00 (1.02) | 0.949 | 0.945 - 0.952 | 1.00 | 2 | faster |
| real | 4096 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.02) | 0.01 (1.02) | 0.948 | 0.941 - 0.953 | 1.00 | 2 | faster |
| real | 4096 | resident | OTFFT-avx2 | split | 12/12 | 0.01 (1.01) | 0.01 (1.02) | 0.945 | 0.940 - 0.950 | 1.00 | 2 | faster |
| real | 8192 | fresh | OTFFT-avx2 | split | 12/12 | 0.01 (1.02) | 0.01 (1.02) | 0.957 | 0.953 - 0.963 | 1.00 | 2 | same |
| real | 8192 | resident | OTFFT-avx2 | split | 12/12 | 0.01 (1.02) | 0.01 (1.02) | 0.956 | 0.951 - 0.964 | 1.00 | 2 | same |
| real | 10080 | fresh | OTFFT-avx2 | split | 12/12 | 0.02 (1.02) | 0.02 (1.02) | 0.960 | 0.952 - 0.966 | 1.00 | 2 | same |
| real | 10080 | resident | OTFFT-avx2 | split | 12/12 | 0.02 (1.02) | 0.02 (1.01) | 0.958 | 0.952 - 0.962 | 1.00 | 2 | same |
| real | 16384 | fresh | OTFFT-avx2 | split | 12/12 | 0.03 (1.02) | 0.03 (1.06) | 0.965 | 0.959 - 0.970 | 0.92 | 2 | same |
| real | 16384 | resident | OTFFT-avx2 | split | 12/12 | 0.03 (1.02) | 0.03 (1.02) | 0.963 | 0.955 - 0.969 | 1.00 | 2 | same |
| real | 32768 | fresh | OTFFT-avx2 | split | 12/12 | 0.06 (1.04) | 0.06 (1.06) | 0.971 | 0.959 - 0.984 | 0.97 | 4 | same |
| real | 32768 | resident | OTFFT-avx2 | split | 12/12 | 0.06 (1.04) | 0.06 (1.06) | 0.971 | 0.958 - 0.984 | 0.96 | 4 | same |
| real | 65536 | fresh | OTFFT-avx2 | split | 12/12 | 0.13 (1.39) | 0.13 (1.39) | 0.966 | 0.718 - 1.305 | 0.75 | 1758 | unclear |
| real | 65536 | resident | OTFFT-avx2 | split | 12/12 | 0.12 (1.43) | 0.12 (1.43) | 0.964 | 0.700 - 1.332 | 0.76 | 2038 | unclear |
| real | 100000 | fresh | OTFFT-avx2 | split | 12/12 | 0.24 (1.05) | 0.23 (1.02) | 0.969 | 0.949 - 0.975 | 1.00 | 4 | unclear |
| real | 100000 | resident | OTFFT-avx2 | split | 12/12 | 0.22 (1.05) | 0.22 (1.04) | 0.966 | 0.945 - 0.971 | 0.97 | 4 | unclear |
| real | 131072 | fresh | OTFFT-avx2 | split | 12/12 | 0.29 (1.07) | 0.28 (1.04) | 0.963 | 0.945 - 0.975 | 0.99 | 5 | unclear |
| real | 131072 | resident | OTFFT-avx2 | split | 12/12 | 0.27 (1.09) | 0.26 (1.10) | 0.959 | 0.941 - 0.979 | 0.84 | 8 | unclear |
| real | 262144 | fresh | OTFFT-avx2 | split | 12/12 | 0.82 (1.29) | 0.80 (1.26) | 0.974 | 0.935 - 1.029 | 0.63 | 46 | unclear |
| real | 262144 | resident | OTFFT-avx2 | split | 12/12 | 0.78 (1.32) | 0.76 (1.28) | 0.973 | 0.928 - 1.021 | 0.66 | 45 | unclear |
| real | 524288 | fresh | OTFFT-avx2 | split | 12/12 | 2.53 (1.07) | 2.49 (1.07) | 0.983 | 0.972 - 1.007 | 0.67 | 7 | same |
| real | 524288 | resident | OTFFT-avx2 | split | 12/12 | 2.20 (1.09) | 2.18 (1.06) | 0.993 | 0.973 - 1.009 | 0.62 | 7 | same |
| real | 1000000 | fresh | OTFFT-avx2 | split | 12/12 | 6.27 (1.07) | 6.26 (1.13) | 0.999 | 0.988 - 1.008 | 0.59 | 2 | same |
| real | 1000000 | resident | OTFFT-avx2 | split | 12/12 | 4.83 (1.11) | 4.81 (1.19) | 0.996 | 0.980 - 1.006 | 0.72 | 4 | same |
| real | 1048576 | fresh | OTFFT-avx2 | split | 12/12 | 6.49 (1.02) | 6.29 (1.01) | 0.968 | 0.963 - 0.976 | 1.00 | 2 | same |
| real | 1048576 | resident | OTFFT-avx2 | split | 12/12 | 5.12 (1.02) | 4.95 (1.02) | 0.967 | 0.956 - 0.974 | 1.00 | 2 | same |
| real | 2097152 | fresh | OTFFT-avx2 | split | 12/12 | 16.21 (1.04) | 15.88 (1.02) | 0.979 | 0.972 - 0.986 | 0.99 | 2 | same |
| real | 2097152 | resident | OTFFT-avx2 | split | 12/12 | 14.97 (1.05) | 14.66 (1.02) | 0.980 | 0.969 - 0.986 | 0.97 | 2 | same |
| real | 4194304 | fresh | OTFFT-avx2 | split | 12/12 | 28.78 (1.02) | 28.71 (1.02) | 0.998 | 0.991 - 1.004 | 0.62 | 2 | same |
| real | 4194304 | resident | OTFFT-avx2 | split | 12/12 | 26.12 (1.03) | 26.01 (1.02) | 0.996 | 0.986 - 1.003 | 0.65 | 2 | same |
| real | 8388608 | fresh | OTFFT-avx2 | split | 12/12 | 79.74 (1.01) | 79.39 (1.02) | 0.996 | 0.990 - 0.999 | 0.77 | 2 | same |
| real | 8388608 | resident | OTFFT-avx2 | split | 12/12 | 74.87 (1.02) | 74.51 (1.02) | 0.995 | 0.990 - 1.001 | 0.70 | 2 | same |
| real | 16777216 | fresh | OTFFT-avx2 | split | 12/12 | 147.10 (1.01) | 146.86 (1.01) | 0.998 | 0.995 - 1.000 | 0.73 | 2 | same |
| real | 16777216 | resident | OTFFT-avx2 | split | 12/12 | 137.11 (1.01) | 136.62 (1.01) | 0.996 | 0.993 - 0.999 | 0.84 | 2 | same |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | split | 1.043 | scatter slower, contiguous slower |
| dct | 2 | resident | OTFFT-avx2 | split | 0.943 | scatter faster, contiguous unclear |
| dct | 4 | fresh | OTFFT-avx2 | split | 1.020 | scatter same, contiguous same |
| dct | 4 | resident | OTFFT-avx2 | split | 1.001 | scatter same, contiguous same |
| dct | 8 | fresh | OTFFT-avx2 | split | 1.008 | scatter same, contiguous same |
| dct | 8 | resident | OTFFT-avx2 | split | 0.994 | scatter same, contiguous same |
| dct | 16 | fresh | OTFFT-avx2 | split | 0.995 | scatter same, contiguous same |
| dct | 16 | resident | OTFFT-avx2 | split | 1.011 | scatter same, contiguous same |
| dct | 32 | fresh | OTFFT-avx2 | split | 0.987 | scatter unclear, contiguous same |
| dct | 32 | resident | OTFFT-avx2 | split | 0.995 | scatter same, contiguous same |
| dct | 64 | fresh | OTFFT-avx2 | split | 0.972 | scatter same, contiguous same |
| dct | 64 | resident | OTFFT-avx2 | split | 0.964 | scatter same, contiguous same |
| dct | 128 | fresh | OTFFT-avx2 | split | 0.955 | scatter same, contiguous unclear |
| dct | 128 | resident | OTFFT-avx2 | split | 0.952 | scatter unclear, contiguous unclear |
| dct | 256 | fresh | OTFFT-avx2 | split | 0.917 | scatter faster, contiguous faster |
| dct | 256 | resident | OTFFT-avx2 | split | 0.927 | scatter faster, contiguous faster |
| dct | 480 | fresh | OTFFT-avx2 | split | 0.941 | scatter faster, contiguous faster |
| dct | 480 | resident | OTFFT-avx2 | split | 0.941 | scatter faster, contiguous faster |
| dct | 512 | fresh | OTFFT-avx2 | split | 0.936 | scatter faster, contiguous faster |
| dct | 512 | resident | OTFFT-avx2 | split | 0.938 | scatter faster, contiguous faster |
| dct | 1000 | fresh | OTFFT-avx2 | split | 0.958 | scatter unclear, contiguous same |
| dct | 1000 | resident | OTFFT-avx2 | split | 0.955 | scatter unclear, contiguous same |
| dct | 1024 | fresh | OTFFT-avx2 | split | 0.953 | scatter unclear, contiguous unclear |
| dct | 1024 | resident | OTFFT-avx2 | split | 0.944 | scatter faster, contiguous faster |
| dct | 2048 | fresh | OTFFT-avx2 | split | 0.957 | scatter same, contiguous same |
| dct | 2048 | resident | OTFFT-avx2 | split | 0.952 | scatter unclear, contiguous unclear |
| dct | 3000 | fresh | OTFFT-avx2 | split | 0.964 | scatter same, contiguous same |
| dct | 3000 | resident | OTFFT-avx2 | split | 0.961 | scatter same, contiguous same |
| dct | 4096 | fresh | OTFFT-avx2 | split | 0.966 | scatter same, contiguous same |
| dct | 4096 | resident | OTFFT-avx2 | split | 0.963 | scatter same, contiguous same |
| dct | 8192 | fresh | OTFFT-avx2 | split | 0.968 | scatter same, contiguous same |
| dct | 8192 | resident | OTFFT-avx2 | split | 0.966 | scatter same, contiguous same |
| dct | 10080 | fresh | OTFFT-avx2 | split | 0.970 | scatter same, contiguous same |
| dct | 10080 | resident | OTFFT-avx2 | split | 0.966 | scatter same, contiguous same |
| dct | 16384 | fresh | OTFFT-avx2 | split | 0.975 | scatter same, contiguous same |
| dct | 16384 | resident | OTFFT-avx2 | split | 0.974 | scatter same, contiguous same |
| dct | 32768 | fresh | OTFFT-avx2 | split | 0.979 | scatter same, contiguous same |
| dct | 32768 | resident | OTFFT-avx2 | split | 0.976 | scatter same, contiguous same |
| dct | 65536 | fresh | OTFFT-avx2 | split | 0.993 | scatter same, contiguous unclear |
| dct | 65536 | resident | OTFFT-avx2 | split | 0.993 | scatter same, contiguous unclear |
| dct | 100000 | fresh | OTFFT-avx2 | split | 0.972 | scatter same, contiguous same |
| dct | 100000 | resident | OTFFT-avx2 | split | 0.972 | scatter same, contiguous same |
| dct | 131072 | fresh | OTFFT-avx2 | split | 0.978 | scatter same, contiguous same |
| dct | 131072 | resident | OTFFT-avx2 | split | 0.977 | scatter same, contiguous same |
| dct | 262144 | fresh | OTFFT-avx2 | split | 0.986 | scatter same, contiguous same |
| dct | 262144 | resident | OTFFT-avx2 | split | 0.984 | scatter same, contiguous same |
| dct | 524288 | fresh | OTFFT-avx2 | split | 0.996 | scatter same, contiguous same |
| dct | 524288 | resident | OTFFT-avx2 | split | 0.997 | scatter same, contiguous same |
| dct | 1000000 | fresh | OTFFT-avx2 | split | 0.997 | scatter same, contiguous same |
| dct | 1000000 | resident | OTFFT-avx2 | split | 0.998 | scatter same, contiguous unclear |
| dct | 1048576 | fresh | OTFFT-avx2 | split | 0.979 | scatter same, contiguous same |
| dct | 1048576 | resident | OTFFT-avx2 | split | 0.980 | scatter same, contiguous same |
| dct | 2097152 | fresh | OTFFT-avx2 | split | 0.983 | scatter same, contiguous same |
| dct | 2097152 | resident | OTFFT-avx2 | split | 0.983 | scatter same, contiguous same |
| dct | 4194304 | fresh | OTFFT-avx2 | split | 0.997 | scatter same, contiguous same |
| dct | 4194304 | resident | OTFFT-avx2 | split | 0.996 | scatter same, contiguous same |
| dct | 8388608 | fresh | OTFFT-avx2 | split | 0.998 | scatter same, contiguous same |
| dct | 8388608 | resident | OTFFT-avx2 | split | 0.997 | scatter same, contiguous same |
| dct | 16777216 | fresh | OTFFT-avx2 | split | 0.999 | scatter same, contiguous same |
| dct | 16777216 | resident | OTFFT-avx2 | split | 1.000 | scatter same, contiguous same |
| real | 2 | fresh | OTFFT-avx2 | split | 0.990 | scatter unclear, contiguous same |
| real | 2 | resident | OTFFT-avx2 | split | 0.982 | scatter unclear, contiguous same |
| real | 4 | fresh | OTFFT-avx2 | split | 1.021 | scatter same, contiguous same |
| real | 4 | resident | OTFFT-avx2 | split | 1.006 | scatter same, contiguous same |
| real | 8 | fresh | OTFFT-avx2 | split | 1.008 | scatter same, contiguous same |
| real | 8 | resident | OTFFT-avx2 | split | 1.005 | scatter same, contiguous same |
| real | 16 | fresh | OTFFT-avx2 | split | 0.999 | scatter same, contiguous same |
| real | 16 | resident | OTFFT-avx2 | split | 1.010 | scatter same, contiguous same |
| real | 32 | fresh | OTFFT-avx2 | split | 0.983 | scatter unclear, contiguous same |
| real | 32 | resident | OTFFT-avx2 | split | 0.976 | scatter unclear, contiguous same |
| real | 64 | fresh | OTFFT-avx2 | split | 0.946 | scatter faster, contiguous faster |
| real | 64 | resident | OTFFT-avx2 | split | 0.936 | scatter faster, contiguous faster |
| real | 128 | fresh | OTFFT-avx2 | split | 0.926 | scatter faster, contiguous faster |
| real | 128 | resident | OTFFT-avx2 | split | 0.918 | scatter faster, contiguous faster |
| real | 256 | fresh | OTFFT-avx2 | split | 0.870 | scatter faster, contiguous faster |
| real | 256 | resident | OTFFT-avx2 | split | 0.905 | scatter faster, contiguous faster |
| real | 480 | fresh | OTFFT-avx2 | split | 0.921 | scatter faster, contiguous faster |
| real | 480 | resident | OTFFT-avx2 | split | 0.929 | scatter faster, contiguous faster |
| real | 512 | fresh | OTFFT-avx2 | split | 0.913 | scatter faster, contiguous faster |
| real | 512 | resident | OTFFT-avx2 | split | 0.913 | scatter faster, contiguous faster |
| real | 1000 | fresh | OTFFT-avx2 | split | 0.933 | scatter faster, contiguous faster |
| real | 1000 | resident | OTFFT-avx2 | split | 0.930 | scatter faster, contiguous faster |
| real | 1024 | fresh | OTFFT-avx2 | split | 0.919 | scatter faster, contiguous faster |
| real | 1024 | resident | OTFFT-avx2 | split | 0.912 | scatter faster, contiguous faster |
| real | 2048 | fresh | OTFFT-avx2 | split | 0.933 | scatter faster, contiguous faster |
| real | 2048 | resident | OTFFT-avx2 | split | 0.925 | scatter faster, contiguous faster |
| real | 3000 | fresh | OTFFT-avx2 | split | 0.953 | scatter unclear, contiguous unclear |
| real | 3000 | resident | OTFFT-avx2 | split | 0.948 | scatter faster, contiguous faster |
| real | 4096 | fresh | OTFFT-avx2 | split | 0.947 | scatter faster, contiguous faster |
| real | 4096 | resident | OTFFT-avx2 | split | 0.944 | scatter faster, contiguous faster |
| real | 8192 | fresh | OTFFT-avx2 | split | 0.960 | scatter same, contiguous same |
| real | 8192 | resident | OTFFT-avx2 | split | 0.959 | scatter same, contiguous same |
| real | 10080 | fresh | OTFFT-avx2 | split | 0.960 | scatter same, contiguous same |
| real | 10080 | resident | OTFFT-avx2 | split | 0.957 | scatter same, contiguous same |
| real | 16384 | fresh | OTFFT-avx2 | split | 0.964 | scatter same, contiguous same |
| real | 16384 | resident | OTFFT-avx2 | split | 0.961 | scatter same, contiguous same |
| real | 32768 | fresh | OTFFT-avx2 | split | 0.972 | scatter same, contiguous same |
| real | 32768 | resident | OTFFT-avx2 | split | 0.970 | scatter same, contiguous same |
| real | 65536 | fresh | OTFFT-avx2 | split | 0.966 | scatter unclear, contiguous unclear |
| real | 65536 | resident | OTFFT-avx2 | split | 0.966 | scatter unclear, contiguous unclear |
| real | 100000 | fresh | OTFFT-avx2 | split | 0.968 | scatter same, contiguous unclear |
| real | 100000 | resident | OTFFT-avx2 | split | 0.965 | scatter same, contiguous unclear |
| real | 131072 | fresh | OTFFT-avx2 | split | 0.967 | scatter same, contiguous unclear |
| real | 131072 | resident | OTFFT-avx2 | split | 0.964 | scatter same, contiguous unclear |
| real | 262144 | fresh | OTFFT-avx2 | split | 0.977 | scatter same, contiguous unclear |
| real | 262144 | resident | OTFFT-avx2 | split | 0.976 | scatter same, contiguous unclear |
| real | 524288 | fresh | OTFFT-avx2 | split | 0.984 | scatter same, contiguous same |
| real | 524288 | resident | OTFFT-avx2 | split | 0.988 | scatter same, contiguous same |
| real | 1000000 | fresh | OTFFT-avx2 | split | 0.995 | scatter same, contiguous same |
| real | 1000000 | resident | OTFFT-avx2 | split | 0.993 | scatter same, contiguous same |
| real | 1048576 | fresh | OTFFT-avx2 | split | 0.971 | scatter same, contiguous same |
| real | 1048576 | resident | OTFFT-avx2 | split | 0.968 | scatter same, contiguous same |
| real | 2097152 | fresh | OTFFT-avx2 | split | 0.978 | scatter same, contiguous same |
| real | 2097152 | resident | OTFFT-avx2 | split | 0.977 | scatter same, contiguous same |
| real | 4194304 | fresh | OTFFT-avx2 | split | 0.999 | scatter same, contiguous same |
| real | 4194304 | resident | OTFFT-avx2 | split | 0.998 | scatter same, contiguous same |
| real | 8388608 | fresh | OTFFT-avx2 | split | 0.996 | scatter same, contiguous same |
| real | 8388608 | resident | OTFFT-avx2 | split | 0.996 | scatter same, contiguous same |
| real | 16777216 | fresh | OTFFT-avx2 | split | 0.999 | scatter same, contiguous same |
| real | 16777216 | resident | OTFFT-avx2 | split | 0.999 | scatter same, contiguous same |
