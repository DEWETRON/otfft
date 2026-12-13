Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.07) | 0.00 (1.07) | 1.012 | 0.995 - 1.028 | 0.37 | 9 | same |
| dct | 2 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.20) | 0.00 (1.09) | 1.080 | 0.984 - 1.102 | 0.32 | 105 | unclear |
| dct | 4 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.09) | 0.992 | 0.975 - 1.004 | 0.65 | 8 | same |
| dct | 4 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.10) | 0.00 (1.05) | 1.012 | 0.990 - 1.021 | 0.41 | 8 | same |
| dct | 8 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.09) | 0.00 (1.14) | 0.867 | 0.850 - 0.890 | 0.99 | 17 | faster |
| dct | 8 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.18) | 0.00 (1.07) | 1.037 | 1.007 - 1.061 | 0.17 | 23 | slower |
| dct | 16 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 1.025 | 1.010 - 1.048 | 0.15 | 11 | unclear |
| dct | 16 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.09) | 0.00 (1.05) | 1.209 | 1.189 - 1.226 | 0.00 | 8 | slower |
| dct | 32 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.948 | 0.935 - 0.960 | 1.00 | 6 | faster |
| dct | 32 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.09) | 0.00 (1.05) | 0.938 | 0.929 - 0.953 | 1.00 | 6 | faster |
| dct | 64 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.964 | 0.951 - 0.977 | 0.95 | 7 | same |
| dct | 64 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.07) | 0.993 | 0.980 - 1.007 | 0.56 | 7 | same |
| dct | 128 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.910 | 0.896 - 0.921 | 1.00 | 7 | faster |
| dct | 128 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.941 | 0.917 - 0.959 | 1.00 | 17 | faster |
| dct | 256 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.11) | 0.00 (1.15) | 0.959 | 0.936 - 0.972 | 0.94 | 12 | unclear |
| dct | 256 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.945 | 0.933 - 0.966 | 1.00 | 11 | faster |
| dct | 480 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.977 | 0.955 - 0.988 | 0.91 | 10 | same |
| dct | 480 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.977 | 0.955 - 0.989 | 0.92 | 11 | same |
| dct | 512 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.957 | 0.945 - 0.982 | 0.96 | 12 | unclear |
| dct | 512 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.957 | 0.941 - 0.980 | 0.99 | 14 | unclear |
| dct | 1000 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.988 | 0.965 - 0.998 | 0.79 | 10 | same |
| dct | 1000 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.982 | 0.954 - 0.996 | 0.84 | 16 | same |
| dct | 1024 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.962 | 0.947 - 0.979 | 0.95 | 10 | unclear |
| dct | 1024 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.11) | 0.00 (1.06) | 0.959 | 0.939 - 0.976 | 0.98 | 13 | unclear |
| dct | 2048 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.07) | 0.958 | 0.940 - 0.979 | 0.98 | 14 | unclear |
| dct | 2048 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.06) | 0.954 | 0.936 - 0.977 | 0.98 | 16 | unclear |
| dct | 3000 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.05) | 0.01 (1.06) | 0.967 | 0.943 - 0.980 | 1.00 | 13 | unclear |
| dct | 3000 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.13) | 0.01 (1.05) | 0.959 | 0.938 - 0.976 | 1.00 | 13 | unclear |
| dct | 4096 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.08) | 0.01 (1.06) | 0.940 | 0.928 - 0.961 | 0.99 | 10 | faster |
| dct | 4096 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.09) | 0.01 (1.08) | 0.940 | 0.922 - 0.966 | 0.97 | 19 | faster |
| dct | 8192 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.06) | 0.02 (1.07) | 1.000 | 0.985 - 1.016 | 0.51 | 8 | same |
| dct | 8192 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.06) | 0.02 (1.07) | 0.998 | 0.982 - 1.015 | 0.54 | 10 | same |
| dct | 10080 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.05) | 0.02 (1.09) | 0.964 | 0.942 - 0.982 | 0.97 | 14 | unclear |
| dct | 10080 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.05) | 0.02 (1.09) | 0.965 | 0.941 - 0.980 | 0.95 | 14 | unclear |
| dct | 16384 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.05 (1.06) | 0.04 (1.09) | 0.875 | 0.858 - 0.890 | 1.00 | 11 | faster |
| dct | 16384 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.04 (1.09) | 0.04 (1.06) | 0.870 | 0.853 - 0.886 | 1.00 | 12 | faster |
| dct | 32768 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.09 (1.07) | 0.09 (1.05) | 0.999 | 0.988 - 1.021 | 0.48 | 9 | same |
| dct | 32768 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.09 (1.11) | 0.09 (1.05) | 0.998 | 0.984 - 1.024 | 0.48 | 13 | same |
| dct | 65536 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.19 (1.10) | 0.19 (1.06) | 1.008 | 0.993 - 1.028 | 0.40 | 10 | same |
| dct | 65536 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.18 (1.10) | 0.18 (1.14) | 1.009 | 0.992 - 1.022 | 0.42 | 8 | same |
| real | 2 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.23) | 0.00 (1.12) | 0.912 | 0.890 - 0.947 | 0.94 | 33 | faster |
| real | 2 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.19) | 0.00 (1.25) | 0.899 | 0.877 - 0.929 | 0.91 | 27 | faster |
| real | 4 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.16) | 0.00 (1.14) | 1.018 | 1.003 - 1.040 | 0.25 | 11 | unclear |
| real | 4 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.31) | 0.00 (1.28) | 1.040 | 1.011 - 1.060 | 0.16 | 19 | slower |
| real | 8 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.15) | 0.00 (1.06) | 1.119 | 1.098 - 1.136 | 0.02 | 10 | slower |
| real | 8 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.26) | 0.00 (1.08) | 1.131 | 1.117 - 1.155 | 0.05 | 10 | slower |
| real | 16 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.12) | 0.00 (1.16) | 1.008 | 0.998 - 1.027 | 0.33 | 7 | same |
| real | 16 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.14) | 0.00 (1.07) | 1.014 | 0.993 - 1.038 | 0.35 | 17 | unclear |
| real | 32 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.12) | 0.00 (1.18) | 0.928 | 0.905 - 0.945 | 0.95 | 16 | faster |
| real | 32 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.12) | 0.00 (1.11) | 0.911 | 0.890 - 0.932 | 1.00 | 17 | faster |
| real | 64 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.08) | 0.00 (1.08) | 1.004 | 0.991 - 1.020 | 0.41 | 8 | same |
| real | 64 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 1.021 | 1.000 - 1.033 | 0.24 | 9 | unclear |
| real | 128 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.849 | 0.837 - 0.864 | 1.00 | 9 | faster |
| real | 128 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.10) | 0.934 | 0.910 - 0.948 | 1.00 | 14 | faster |
| real | 256 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.07) | 0.895 | 0.879 - 0.914 | 1.00 | 13 | faster |
| real | 256 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.07) | 0.00 (1.06) | 0.927 | 0.918 - 0.952 | 1.00 | 11 | faster |
| real | 480 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.07) | 0.966 | 0.951 - 0.985 | 0.95 | 11 | same |
| real | 480 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.959 | 0.942 - 0.975 | 1.00 | 10 | unclear |
| real | 512 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.944 | 0.929 - 0.963 | 1.00 | 11 | faster |
| real | 512 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.943 | 0.922 - 0.961 | 1.00 | 15 | faster |
| real | 1000 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.969 | 0.954 - 0.991 | 0.89 | 12 | same |
| real | 1000 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.966 | 0.950 - 0.985 | 0.97 | 11 | unclear |
| real | 1024 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.971 | 0.948 - 0.984 | 0.98 | 12 | unclear |
| real | 1024 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.960 | 0.939 - 0.973 | 1.00 | 11 | unclear |
| real | 2048 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.951 | 0.936 - 0.972 | 1.00 | 12 | unclear |
| real | 2048 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.07) | 0.950 | 0.938 - 0.974 | 0.99 | 13 | faster |
| real | 3000 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.05) | 0.00 (1.06) | 0.934 | 0.919 - 0.949 | 1.00 | 9 | faster |
| real | 3000 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.07) | 0.939 | 0.923 - 0.957 | 1.00 | 11 | faster |
| real | 4096 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.06) | 0.01 (1.07) | 0.922 | 0.906 - 0.940 | 1.00 | 12 | faster |
| real | 4096 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.04) | 0.00 (1.06) | 0.914 | 0.899 - 0.937 | 1.00 | 14 | faster |
| real | 8192 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.05) | 0.01 (1.06) | 1.008 | 0.989 - 1.031 | 0.36 | 15 | unclear |
| real | 8192 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.05) | 0.01 (1.07) | 1.006 | 0.992 - 1.029 | 0.39 | 12 | same |
| real | 10080 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.06) | 0.02 (1.07) | 0.943 | 0.921 - 0.957 | 1.00 | 12 | faster |
| real | 10080 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.06) | 0.02 (1.07) | 0.941 | 0.920 - 0.956 | 1.00 | 13 | faster |
| real | 16384 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.03 (1.07) | 0.03 (1.07) | 0.908 | 0.887 - 0.928 | 1.00 | 17 | faster |
| real | 16384 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.03 (1.08) | 0.02 (1.08) | 0.894 | 0.877 - 0.913 | 1.00 | 13 | faster |
| real | 32768 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.06 (1.09) | 0.06 (1.10) | 1.006 | 0.987 - 1.019 | 0.47 | 9 | same |
| real | 32768 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.06 (1.09) | 0.06 (1.11) | 1.002 | 0.982 - 1.017 | 0.51 | 11 | same |
| real | 65536 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.21 (1.05) | 0.21 (1.10) | 1.001 | 0.988 - 1.026 | 0.44 | 12 | same |
| real | 65536 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.20 (1.06) | 0.20 (1.11) | 1.004 | 0.984 - 1.022 | 0.45 | 12 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.08) | 1.020 | 1.002 - 1.025 | 0.30 | 5 | same |
| dct | 2 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.20) | 0.00 (1.08) | 1.080 | 0.984 - 1.104 | 0.32 | 109 | unclear |
| dct | 4 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.07) | 0.00 (1.07) | 0.994 | 0.969 - 1.012 | 0.65 | 16 | same |
| dct | 4 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 1.012 | 0.988 - 1.033 | 0.38 | 17 | unclear |
| dct | 8 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.07) | 0.00 (1.17) | 0.869 | 0.849 - 0.878 | 0.99 | 10 | faster |
| dct | 8 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.18) | 1.042 | 1.027 - 1.063 | 0.02 | 10 | slower |
| dct | 16 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 1.037 | 1.009 - 1.052 | 0.17 | 15 | slower |
| dct | 16 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 1.219 | 1.193 - 1.236 | 0.00 | 11 | slower |
| dct | 32 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.04) | 0.00 (1.06) | 0.952 | 0.936 - 0.972 | 1.00 | 12 | unclear |
| dct | 32 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.18) | 0.00 (1.07) | 0.942 | 0.922 - 0.966 | 1.00 | 18 | faster |
| dct | 64 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.09) | 0.00 (1.15) | 0.962 | 0.948 - 0.986 | 0.85 | 14 | unclear |
| dct | 64 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 1.005 | 0.986 - 1.022 | 0.43 | 11 | same |
| dct | 128 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.915 | 0.897 - 0.931 | 1.00 | 12 | faster |
| dct | 128 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.07) | 0.940 | 0.925 - 0.965 | 0.99 | 15 | faster |
| dct | 256 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.956 | 0.934 - 0.977 | 0.97 | 17 | unclear |
| dct | 256 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.945 | 0.925 - 0.970 | 0.98 | 19 | faster |
| dct | 480 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.966 | 0.941 - 0.979 | 0.95 | 14 | unclear |
| dct | 480 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.969 | 0.940 - 0.985 | 0.91 | 19 | unclear |
| dct | 512 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.962 | 0.942 - 0.982 | 0.94 | 15 | unclear |
| dct | 512 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.958 | 0.932 - 0.978 | 0.96 | 20 | unclear |
| dct | 1000 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.977 | 0.948 - 0.995 | 0.82 | 20 | unclear |
| dct | 1000 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.968 | 0.939 - 0.987 | 0.89 | 21 | unclear |
| dct | 1024 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.963 | 0.942 - 0.986 | 0.94 | 18 | unclear |
| dct | 1024 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.15) | 0.00 (1.07) | 0.958 | 0.937 - 0.977 | 0.96 | 15 | unclear |
| dct | 2048 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.11) | 0.00 (1.06) | 0.957 | 0.939 - 0.972 | 0.98 | 10 | unclear |
| dct | 2048 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.956 | 0.937 - 0.974 | 0.98 | 13 | unclear |
| dct | 3000 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.06) | 0.01 (1.06) | 0.950 | 0.925 - 0.974 | 0.98 | 23 | unclear |
| dct | 3000 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.06) | 0.01 (1.07) | 0.950 | 0.925 - 0.974 | 0.98 | 22 | unclear |
| dct | 4096 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.05) | 0.01 (1.13) | 0.954 | 0.934 - 0.965 | 0.93 | 9 | unclear |
| dct | 4096 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.05) | 0.01 (1.04) | 0.940 | 0.925 - 0.959 | 1.00 | 11 | faster |
| dct | 8192 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.06) | 0.02 (1.06) | 1.006 | 0.988 - 1.022 | 0.44 | 10 | same |
| dct | 8192 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.06) | 0.02 (1.06) | 1.003 | 0.986 - 1.024 | 0.44 | 12 | same |
| dct | 10080 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.05) | 0.02 (1.07) | 0.960 | 0.935 - 0.972 | 0.99 | 13 | unclear |
| dct | 10080 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.05) | 0.02 (1.06) | 0.951 | 0.930 - 0.969 | 0.98 | 15 | unclear |
| dct | 16384 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.05 (1.06) | 0.04 (1.07) | 0.871 | 0.857 - 0.889 | 1.00 | 12 | faster |
| dct | 16384 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.04 (1.05) | 0.04 (1.07) | 0.866 | 0.847 - 0.886 | 1.00 | 18 | faster |
| dct | 32768 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.09 (1.05) | 0.09 (1.06) | 0.991 | 0.982 - 1.005 | 0.64 | 5 | same |
| dct | 32768 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.09 (1.05) | 0.09 (1.11) | 0.991 | 0.975 - 1.006 | 0.63 | 9 | same |
| dct | 65536 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.19 (1.06) | 0.19 (1.05) | 0.998 | 0.980 - 1.005 | 0.63 | 6 | same |
| dct | 65536 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.18 (1.07) | 0.18 (1.10) | 0.998 | 0.984 - 1.010 | 0.56 | 6 | same |
| real | 2 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.16) | 0.00 (1.11) | 0.925 | 0.907 - 0.944 | 0.98 | 14 | faster |
| real | 2 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.13) | 0.00 (1.11) | 0.917 | 0.899 - 0.934 | 0.97 | 13 | faster |
| real | 4 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.15) | 0.00 (1.07) | 1.022 | 1.003 - 1.047 | 0.25 | 16 | unclear |
| real | 4 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 1.041 | 1.022 - 1.052 | 0.08 | 8 | slower |
| real | 8 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.12) | 0.00 (1.07) | 1.117 | 1.099 - 1.136 | 0.01 | 10 | slower |
| real | 8 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.20) | 0.00 (1.06) | 1.117 | 1.101 - 1.146 | 0.05 | 14 | slower |
| real | 16 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.21) | 0.00 (1.05) | 1.015 | 1.000 - 1.021 | 0.29 | 4 | same |
| real | 16 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.07) | 0.00 (1.05) | 1.012 | 1.002 - 1.024 | 0.30 | 4 | same |
| real | 32 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.17) | 0.00 (1.27) | 0.906 | 0.878 - 0.924 | 0.90 | 22 | faster |
| real | 32 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.23) | 0.00 (1.27) | 0.892 | 0.881 - 0.917 | 0.96 | 14 | faster |
| real | 64 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.07) | 1.001 | 0.985 - 1.011 | 0.53 | 6 | same |
| real | 64 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.04) | 1.004 | 0.993 - 1.017 | 0.38 | 5 | same |
| real | 128 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.840 | 0.828 - 0.849 | 1.00 | 5 | faster |
| real | 128 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.923 | 0.905 - 0.934 | 1.00 | 8 | faster |
| real | 256 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.07) | 0.889 | 0.875 - 0.903 | 1.00 | 8 | faster |
| real | 256 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.930 | 0.912 - 0.943 | 1.00 | 10 | faster |
| real | 480 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.07) | 0.00 (1.05) | 0.955 | 0.944 - 0.971 | 0.96 | 7 | unclear |
| real | 480 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.48) | 0.00 (1.06) | 0.948 | 0.937 - 0.961 | 0.99 | 6 | faster |
| real | 512 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.941 | 0.923 - 0.955 | 1.00 | 10 | faster |
| real | 512 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.938 | 0.921 - 0.950 | 1.00 | 8 | faster |
| real | 1000 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.17) | 0.961 | 0.949 - 0.972 | 0.90 | 5 | unclear |
| real | 1000 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.19) | 0.00 (1.06) | 0.958 | 0.944 - 0.973 | 0.96 | 8 | unclear |
| real | 1024 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.12) | 0.00 (1.07) | 0.961 | 0.942 - 0.969 | 0.98 | 7 | unclear |
| real | 1024 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.19) | 0.00 (1.06) | 0.949 | 0.928 - 0.959 | 1.00 | 9 | faster |
| real | 2048 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.07) | 0.945 | 0.928 - 0.952 | 1.00 | 6 | faster |
| real | 2048 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.15) | 0.00 (1.06) | 0.951 | 0.930 - 0.963 | 1.00 | 11 | unclear |
| real | 3000 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.05) | 0.00 (1.05) | 0.926 | 0.912 - 0.941 | 1.00 | 8 | faster |
| real | 3000 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.932 | 0.921 - 0.951 | 1.00 | 9 | faster |
| real | 4096 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.10) | 0.01 (1.06) | 0.910 | 0.893 - 0.926 | 1.00 | 11 | faster |
| real | 4096 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.06) | 0.00 (1.06) | 0.912 | 0.889 - 0.925 | 1.00 | 13 | faster |
| real | 8192 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.07) | 0.01 (1.05) | 1.003 | 0.990 - 1.018 | 0.43 | 7 | same |
| real | 8192 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.01 (1.07) | 0.01 (1.06) | 1.004 | 0.994 - 1.021 | 0.43 | 6 | same |
| real | 10080 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.13) | 0.02 (1.05) | 0.931 | 0.918 - 0.946 | 1.00 | 8 | faster |
| real | 10080 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.02 (1.13) | 0.02 (1.05) | 0.931 | 0.915 - 0.951 | 1.00 | 13 | faster |
| real | 16384 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.03 (1.08) | 0.03 (1.09) | 0.904 | 0.891 - 0.917 | 1.00 | 7 | faster |
| real | 16384 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.03 (1.08) | 0.02 (1.09) | 0.896 | 0.877 - 0.907 | 1.00 | 10 | faster |
| real | 32768 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.06 (1.10) | 0.06 (1.07) | 1.005 | 0.981 - 1.020 | 0.49 | 13 | same |
| real | 32768 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.06 (1.10) | 0.06 (1.08) | 1.002 | 0.986 - 1.017 | 0.49 | 8 | same |
| real | 65536 | fresh | OTFFT-avx2 | nocopy | 20/20 | 0.21 (1.07) | 0.21 (1.08) | 1.000 | 0.979 - 1.017 | 0.50 | 12 | same |
| real | 65536 | resident | OTFFT-avx2 | nocopy | 20/20 | 0.20 (1.07) | 0.20 (1.08) | 0.999 | 0.978 - 1.021 | 0.51 | 16 | same |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | nocopy | 1.016 | scatter same, contiguous same |
| dct | 2 | resident | OTFFT-avx2 | nocopy | 1.080 | scatter unclear, contiguous unclear |
| dct | 4 | fresh | OTFFT-avx2 | nocopy | 0.993 | scatter same, contiguous same |
| dct | 4 | resident | OTFFT-avx2 | nocopy | 1.012 | scatter same, contiguous unclear |
| dct | 8 | fresh | OTFFT-avx2 | nocopy | 0.868 | scatter faster, contiguous faster |
| dct | 8 | resident | OTFFT-avx2 | nocopy | 1.040 | scatter slower, contiguous slower |
| dct | 16 | fresh | OTFFT-avx2 | nocopy | 1.031 | scatter unclear, contiguous slower |
| dct | 16 | resident | OTFFT-avx2 | nocopy | 1.214 | scatter slower, contiguous slower |
| dct | 32 | fresh | OTFFT-avx2 | nocopy | 0.950 | scatter faster, contiguous unclear |
| dct | 32 | resident | OTFFT-avx2 | nocopy | 0.940 | scatter faster, contiguous faster |
| dct | 64 | fresh | OTFFT-avx2 | nocopy | 0.963 | scatter same, contiguous unclear |
| dct | 64 | resident | OTFFT-avx2 | nocopy | 0.999 | scatter same, contiguous same |
| dct | 128 | fresh | OTFFT-avx2 | nocopy | 0.913 | scatter faster, contiguous faster |
| dct | 128 | resident | OTFFT-avx2 | nocopy | 0.940 | scatter faster, contiguous faster |
| dct | 256 | fresh | OTFFT-avx2 | nocopy | 0.958 | scatter unclear, contiguous unclear |
| dct | 256 | resident | OTFFT-avx2 | nocopy | 0.945 | scatter faster, contiguous faster |
| dct | 480 | fresh | OTFFT-avx2 | nocopy | 0.972 | scatter same, contiguous unclear |
| dct | 480 | resident | OTFFT-avx2 | nocopy | 0.973 | scatter same, contiguous unclear |
| dct | 512 | fresh | OTFFT-avx2 | nocopy | 0.960 | scatter unclear, contiguous unclear |
| dct | 512 | resident | OTFFT-avx2 | nocopy | 0.958 | scatter unclear, contiguous unclear |
| dct | 1000 | fresh | OTFFT-avx2 | nocopy | 0.983 | scatter same, contiguous unclear |
| dct | 1000 | resident | OTFFT-avx2 | nocopy | 0.975 | scatter same, contiguous unclear |
| dct | 1024 | fresh | OTFFT-avx2 | nocopy | 0.963 | scatter unclear, contiguous unclear |
| dct | 1024 | resident | OTFFT-avx2 | nocopy | 0.958 | scatter unclear, contiguous unclear |
| dct | 2048 | fresh | OTFFT-avx2 | nocopy | 0.957 | scatter unclear, contiguous unclear |
| dct | 2048 | resident | OTFFT-avx2 | nocopy | 0.955 | scatter unclear, contiguous unclear |
| dct | 3000 | fresh | OTFFT-avx2 | nocopy | 0.958 | scatter unclear, contiguous unclear |
| dct | 3000 | resident | OTFFT-avx2 | nocopy | 0.955 | scatter unclear, contiguous unclear |
| dct | 4096 | fresh | OTFFT-avx2 | nocopy | 0.947 | scatter faster, contiguous unclear |
| dct | 4096 | resident | OTFFT-avx2 | nocopy | 0.940 | scatter faster, contiguous faster |
| dct | 8192 | fresh | OTFFT-avx2 | nocopy | 1.003 | scatter same, contiguous same |
| dct | 8192 | resident | OTFFT-avx2 | nocopy | 1.000 | scatter same, contiguous same |
| dct | 10080 | fresh | OTFFT-avx2 | nocopy | 0.962 | scatter unclear, contiguous unclear |
| dct | 10080 | resident | OTFFT-avx2 | nocopy | 0.958 | scatter unclear, contiguous unclear |
| dct | 16384 | fresh | OTFFT-avx2 | nocopy | 0.873 | scatter faster, contiguous faster |
| dct | 16384 | resident | OTFFT-avx2 | nocopy | 0.868 | scatter faster, contiguous faster |
| dct | 32768 | fresh | OTFFT-avx2 | nocopy | 0.995 | scatter same, contiguous same |
| dct | 32768 | resident | OTFFT-avx2 | nocopy | 0.995 | scatter same, contiguous same |
| dct | 65536 | fresh | OTFFT-avx2 | nocopy | 1.003 | scatter same, contiguous same |
| dct | 65536 | resident | OTFFT-avx2 | nocopy | 1.003 | scatter same, contiguous same |
| real | 2 | fresh | OTFFT-avx2 | nocopy | 0.919 | scatter faster, contiguous faster |
| real | 2 | resident | OTFFT-avx2 | nocopy | 0.908 | scatter faster, contiguous faster |
| real | 4 | fresh | OTFFT-avx2 | nocopy | 1.020 | scatter unclear, contiguous unclear |
| real | 4 | resident | OTFFT-avx2 | nocopy | 1.041 | scatter slower, contiguous slower |
| real | 8 | fresh | OTFFT-avx2 | nocopy | 1.118 | scatter slower, contiguous slower |
| real | 8 | resident | OTFFT-avx2 | nocopy | 1.124 | scatter slower, contiguous slower |
| real | 16 | fresh | OTFFT-avx2 | nocopy | 1.011 | scatter same, contiguous same |
| real | 16 | resident | OTFFT-avx2 | nocopy | 1.013 | scatter unclear, contiguous same |
| real | 32 | fresh | OTFFT-avx2 | nocopy | 0.917 | scatter faster, contiguous faster |
| real | 32 | resident | OTFFT-avx2 | nocopy | 0.901 | scatter faster, contiguous faster |
| real | 64 | fresh | OTFFT-avx2 | nocopy | 1.002 | scatter same, contiguous same |
| real | 64 | resident | OTFFT-avx2 | nocopy | 1.013 | scatter unclear, contiguous same |
| real | 128 | fresh | OTFFT-avx2 | nocopy | 0.845 | scatter faster, contiguous faster |
| real | 128 | resident | OTFFT-avx2 | nocopy | 0.928 | scatter faster, contiguous faster |
| real | 256 | fresh | OTFFT-avx2 | nocopy | 0.892 | scatter faster, contiguous faster |
| real | 256 | resident | OTFFT-avx2 | nocopy | 0.929 | scatter faster, contiguous faster |
| real | 480 | fresh | OTFFT-avx2 | nocopy | 0.961 | scatter same, contiguous unclear |
| real | 480 | resident | OTFFT-avx2 | nocopy | 0.953 | scatter unclear, contiguous faster |
| real | 512 | fresh | OTFFT-avx2 | nocopy | 0.942 | scatter faster, contiguous faster |
| real | 512 | resident | OTFFT-avx2 | nocopy | 0.941 | scatter faster, contiguous faster |
| real | 1000 | fresh | OTFFT-avx2 | nocopy | 0.965 | scatter same, contiguous unclear |
| real | 1000 | resident | OTFFT-avx2 | nocopy | 0.962 | scatter unclear, contiguous unclear |
| real | 1024 | fresh | OTFFT-avx2 | nocopy | 0.966 | scatter unclear, contiguous unclear |
| real | 1024 | resident | OTFFT-avx2 | nocopy | 0.954 | scatter unclear, contiguous faster |
| real | 2048 | fresh | OTFFT-avx2 | nocopy | 0.948 | scatter unclear, contiguous faster |
| real | 2048 | resident | OTFFT-avx2 | nocopy | 0.950 | scatter faster, contiguous unclear |
| real | 3000 | fresh | OTFFT-avx2 | nocopy | 0.930 | scatter faster, contiguous faster |
| real | 3000 | resident | OTFFT-avx2 | nocopy | 0.936 | scatter faster, contiguous faster |
| real | 4096 | fresh | OTFFT-avx2 | nocopy | 0.916 | scatter faster, contiguous faster |
| real | 4096 | resident | OTFFT-avx2 | nocopy | 0.913 | scatter faster, contiguous faster |
| real | 8192 | fresh | OTFFT-avx2 | nocopy | 1.006 | scatter unclear, contiguous same |
| real | 8192 | resident | OTFFT-avx2 | nocopy | 1.005 | scatter same, contiguous same |
| real | 10080 | fresh | OTFFT-avx2 | nocopy | 0.937 | scatter faster, contiguous faster |
| real | 10080 | resident | OTFFT-avx2 | nocopy | 0.936 | scatter faster, contiguous faster |
| real | 16384 | fresh | OTFFT-avx2 | nocopy | 0.906 | scatter faster, contiguous faster |
| real | 16384 | resident | OTFFT-avx2 | nocopy | 0.895 | scatter faster, contiguous faster |
| real | 32768 | fresh | OTFFT-avx2 | nocopy | 1.005 | scatter same, contiguous same |
| real | 32768 | resident | OTFFT-avx2 | nocopy | 1.002 | scatter same, contiguous same |
| real | 65536 | fresh | OTFFT-avx2 | nocopy | 1.000 | scatter same, contiguous same |
| real | 65536 | resident | OTFFT-avx2 | nocopy | 1.002 | scatter same, contiguous same |

