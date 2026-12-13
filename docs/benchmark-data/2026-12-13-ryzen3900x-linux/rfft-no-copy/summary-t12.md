Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.09) | 0.970 | 0.953 - 0.990 | 0.83 | 12 | same |
| dct | 2 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.19) | 0.00 (1.12) | 1.109 | 1.078 - 1.132 | 0.12 | 20 | slower |
| dct | 4 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.17) | 0.00 (1.15) | 0.988 | 0.958 - 0.994 | 0.77 | 12 | same |
| dct | 4 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.18) | 0.00 (1.18) | 0.967 | 0.953 - 0.984 | 0.81 | 8 | same |
| dct | 8 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.08) | 0.00 (1.05) | 0.801 | 0.786 - 0.822 | 1.00 | 17 | faster |
| dct | 8 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.11) | 0.00 (1.05) | 1.000 | 0.984 - 1.013 | 0.54 | 8 | same |
| dct | 16 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.11) | 0.811 | 0.800 - 0.823 | 1.00 | 7 | faster |
| dct | 16 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.11) | 0.993 | 0.979 - 1.009 | 0.57 | 8 | same |
| dct | 32 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.08) | 0.859 | 0.845 - 0.871 | 1.00 | 8 | faster |
| dct | 32 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.09) | 0.00 (1.08) | 0.939 | 0.926 - 0.953 | 0.99 | 7 | faster |
| dct | 64 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.954 | 0.939 - 0.967 | 0.98 | 8 | unclear |
| dct | 64 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.18) | 0.992 | 0.972 - 1.005 | 0.61 | 10 | same |
| dct | 128 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.861 | 0.849 - 0.873 | 1.00 | 7 | faster |
| dct | 128 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.22) | 0.938 | 0.921 - 0.957 | 0.94 | 12 | faster |
| dct | 256 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.909 | 0.897 - 0.931 | 1.00 | 12 | faster |
| dct | 256 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.935 | 0.922 - 0.954 | 1.00 | 10 | faster |
| dct | 480 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.04) | 0.00 (1.06) | 0.945 | 0.930 - 0.960 | 0.99 | 9 | faster |
| dct | 480 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.04) | 0.00 (1.06) | 0.935 | 0.922 - 0.951 | 1.00 | 8 | faster |
| dct | 512 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.939 | 0.929 - 0.964 | 0.97 | 12 | faster |
| dct | 512 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.938 | 0.930 - 0.956 | 0.98 | 6 | faster |
| dct | 1000 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.945 | 0.931 - 0.966 | 0.99 | 11 | faster |
| dct | 1000 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.937 | 0.927 - 0.957 | 1.00 | 9 | faster |
| dct | 1024 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.940 | 0.934 - 0.961 | 0.96 | 8 | faster |
| dct | 1024 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.939 | 0.926 - 0.957 | 0.99 | 9 | faster |
| dct | 2048 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.938 | 0.929 - 0.957 | 0.98 | 8 | faster |
| dct | 2048 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.935 | 0.926 - 0.955 | 0.99 | 8 | faster |
| dct | 3000 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.06) | 0.01 (1.06) | 0.932 | 0.919 - 0.950 | 0.99 | 10 | faster |
| dct | 3000 | resident | OTFFT-avx2 | final | 20/20 | 0.01 (1.06) | 0.01 (1.05) | 0.933 | 0.922 - 0.947 | 1.00 | 7 | faster |
| dct | 4096 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.07) | 0.01 (1.08) | 0.929 | 0.921 - 0.949 | 0.99 | 8 | faster |
| dct | 4096 | resident | OTFFT-avx2 | final | 20/20 | 0.01 (1.07) | 0.01 (1.08) | 0.926 | 0.913 - 0.942 | 0.99 | 9 | faster |
| dct | 8192 | fresh | OTFFT-avx2 | final | 20/20 | 0.02 (1.06) | 0.02 (1.06) | 0.989 | 0.978 - 1.010 | 0.65 | 9 | same |
| dct | 8192 | resident | OTFFT-avx2 | final | 20/20 | 0.02 (1.06) | 0.02 (1.08) | 0.989 | 0.974 - 1.006 | 0.63 | 9 | same |
| dct | 10080 | fresh | OTFFT-avx2 | final | 20/20 | 0.02 (1.08) | 0.02 (1.07) | 0.941 | 0.926 - 0.956 | 0.99 | 9 | faster |
| dct | 10080 | resident | OTFFT-avx2 | final | 20/20 | 0.02 (1.08) | 0.02 (1.05) | 0.937 | 0.927 - 0.948 | 1.00 | 5 | faster |
| dct | 16384 | fresh | OTFFT-avx2 | final | 20/20 | 0.05 (1.06) | 0.04 (1.09) | 0.863 | 0.849 - 0.876 | 1.00 | 9 | faster |
| dct | 16384 | resident | OTFFT-avx2 | final | 20/20 | 0.04 (1.06) | 0.04 (1.09) | 0.862 | 0.845 - 0.875 | 1.00 | 10 | faster |
| dct | 32768 | fresh | OTFFT-avx2 | final | 20/20 | 0.09 (1.08) | 0.09 (1.05) | 0.987 | 0.971 - 1.003 | 0.71 | 9 | same |
| dct | 32768 | resident | OTFFT-avx2 | final | 20/20 | 0.09 (1.09) | 0.09 (1.08) | 0.983 | 0.972 - 1.003 | 0.72 | 9 | same |
| dct | 65536 | fresh | OTFFT-avx2 | final | 20/20 | 0.19 (1.11) | 0.19 (1.06) | 0.980 | 0.971 - 0.999 | 0.76 | 7 | same |
| dct | 65536 | resident | OTFFT-avx2 | final | 20/20 | 0.18 (1.11) | 0.18 (1.06) | 0.988 | 0.977 - 1.002 | 0.71 | 6 | same |
| real | 2 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.13) | 0.00 (1.29) | 0.832 | 0.813 - 0.858 | 0.95 | 25 | faster |
| real | 2 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.24) | 0.00 (1.34) | 0.845 | 0.817 - 0.869 | 0.94 | 32 | faster |
| real | 4 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.13) | 0.00 (1.16) | 1.006 | 0.994 - 1.028 | 0.38 | 10 | same |
| real | 4 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.21) | 1.026 | 1.007 - 1.044 | 0.15 | 11 | unclear |
| real | 8 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.09) | 1.011 | 0.995 - 1.036 | 0.29 | 14 | unclear |
| real | 8 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.09) | 0.00 (1.18) | 1.013 | 1.000 - 1.038 | 0.26 | 12 | unclear |
| real | 16 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.19) | 0.00 (1.06) | 0.998 | 0.979 - 1.015 | 0.49 | 11 | same |
| real | 16 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.26) | 0.988 | 0.979 - 1.005 | 0.64 | 6 | same |
| real | 32 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.17) | 0.00 (1.08) | 0.909 | 0.894 - 0.923 | 1.00 | 9 | faster |
| real | 32 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.21) | 0.00 (1.07) | 0.901 | 0.889 - 0.918 | 1.00 | 9 | faster |
| real | 64 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.09) | 0.00 (1.11) | 1.012 | 0.994 - 1.026 | 0.40 | 9 | same |
| real | 64 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.07) | 0.00 (1.10) | 1.014 | 0.998 - 1.036 | 0.32 | 12 | unclear |
| real | 128 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.838 | 0.820 - 0.850 | 1.00 | 11 | faster |
| real | 128 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.913 | 0.898 - 0.929 | 1.00 | 10 | faster |
| real | 256 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.14) | 0.00 (1.07) | 0.879 | 0.865 - 0.900 | 1.00 | 13 | faster |
| real | 256 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.912 | 0.900 - 0.937 | 1.00 | 13 | faster |
| real | 480 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.08) | 0.958 | 0.942 - 0.971 | 0.96 | 8 | unclear |
| real | 480 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.931 | 0.919 - 0.942 | 1.00 | 6 | faster |
| real | 512 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.923 | 0.910 - 0.946 | 1.00 | 12 | faster |
| real | 512 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.922 | 0.908 - 0.946 | 1.00 | 14 | faster |
| real | 1000 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.959 | 0.938 - 0.972 | 0.96 | 11 | unclear |
| real | 1000 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.960 | 0.937 - 0.976 | 0.94 | 14 | unclear |
| real | 1024 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.945 | 0.929 - 0.967 | 0.99 | 13 | faster |
| real | 1024 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.07) | 0.934 | 0.917 - 0.952 | 1.00 | 12 | faster |
| real | 2048 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.14) | 0.00 (1.05) | 0.937 | 0.921 - 0.954 | 1.00 | 11 | faster |
| real | 2048 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.941 | 0.922 - 0.957 | 1.00 | 11 | faster |
| real | 3000 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.06) | 0.00 (1.05) | 0.925 | 0.909 - 0.937 | 1.00 | 8 | faster |
| real | 3000 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.926 | 0.912 - 0.950 | 1.00 | 15 | faster |
| real | 4096 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.05) | 0.01 (1.06) | 0.901 | 0.891 - 0.921 | 1.00 | 10 | faster |
| real | 4096 | resident | OTFFT-avx2 | final | 20/20 | 0.01 (1.06) | 0.00 (1.06) | 0.898 | 0.880 - 0.917 | 1.00 | 14 | faster |
| real | 8192 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.05) | 0.01 (1.07) | 1.000 | 0.985 - 1.012 | 0.54 | 7 | same |
| real | 8192 | resident | OTFFT-avx2 | final | 20/20 | 0.01 (1.05) | 0.01 (1.07) | 0.998 | 0.984 - 1.015 | 0.56 | 8 | same |
| real | 10080 | fresh | OTFFT-avx2 | final | 20/20 | 0.02 (1.07) | 0.02 (1.07) | 0.927 | 0.914 - 0.944 | 1.00 | 9 | faster |
| real | 10080 | resident | OTFFT-avx2 | final | 20/20 | 0.02 (1.06) | 0.02 (1.07) | 0.920 | 0.909 - 0.941 | 1.00 | 10 | faster |
| real | 16384 | fresh | OTFFT-avx2 | final | 20/20 | 0.03 (1.09) | 0.03 (1.09) | 0.890 | 0.874 - 0.914 | 1.00 | 17 | faster |
| real | 16384 | resident | OTFFT-avx2 | final | 20/20 | 0.03 (1.09) | 0.02 (1.10) | 0.881 | 0.862 - 0.897 | 1.00 | 13 | faster |
| real | 32768 | fresh | OTFFT-avx2 | final | 20/20 | 0.06 (1.09) | 0.06 (1.06) | 1.001 | 0.981 - 1.014 | 0.48 | 9 | same |
| real | 32768 | resident | OTFFT-avx2 | final | 20/20 | 0.06 (1.10) | 0.06 (1.06) | 0.997 | 0.984 - 1.014 | 0.52 | 8 | same |
| real | 65536 | fresh | OTFFT-avx2 | final | 20/20 | 0.21 (1.23) | 0.21 (1.08) | 0.991 | 0.975 - 1.006 | 0.63 | 9 | same |
| real | 65536 | resident | OTFFT-avx2 | final | 20/20 | 0.20 (1.26) | 0.20 (1.08) | 0.985 | 0.968 - 1.012 | 0.59 | 16 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.09) | 0.00 (1.06) | 0.982 | 0.963 - 0.992 | 0.78 | 8 | same |
| dct | 2 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.16) | 0.00 (1.06) | 1.090 | 1.051 - 1.110 | 0.04 | 25 | slower |
| dct | 4 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.08) | 0.975 | 0.950 - 0.992 | 0.83 | 16 | unclear |
| dct | 4 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.957 | 0.940 - 0.979 | 0.91 | 15 | unclear |
| dct | 8 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.09) | 0.00 (1.05) | 0.808 | 0.785 - 0.827 | 1.00 | 22 | faster |
| dct | 8 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.19) | 0.00 (1.06) | 1.007 | 0.985 - 1.019 | 0.48 | 10 | same |
| dct | 16 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.821 | 0.803 - 0.830 | 1.00 | 9 | faster |
| dct | 16 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.13) | 0.00 (1.05) | 0.996 | 0.977 - 1.009 | 0.60 | 9 | same |
| dct | 32 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.856 | 0.841 - 0.868 | 1.00 | 9 | faster |
| dct | 32 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.07) | 0.00 (1.05) | 0.941 | 0.918 - 0.953 | 1.00 | 12 | faster |
| dct | 64 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.07) | 0.00 (1.06) | 0.959 | 0.945 - 0.972 | 0.95 | 7 | unclear |
| dct | 64 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 1.011 | 0.986 - 1.020 | 0.55 | 10 | same |
| dct | 128 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.08) | 0.00 (1.07) | 0.858 | 0.847 - 0.874 | 1.00 | 9 | faster |
| dct | 128 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.09) | 0.00 (1.06) | 0.947 | 0.931 - 0.964 | 1.00 | 10 | faster |
| dct | 256 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.07) | 0.00 (1.06) | 0.925 | 0.913 - 0.944 | 1.00 | 10 | faster |
| dct | 256 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.953 | 0.938 - 0.967 | 1.00 | 8 | unclear |
| dct | 480 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.07) | 0.961 | 0.950 - 0.976 | 0.94 | 6 | unclear |
| dct | 480 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.953 | 0.943 - 0.970 | 1.00 | 7 | unclear |
| dct | 512 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.957 | 0.946 - 0.981 | 0.95 | 11 | unclear |
| dct | 512 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.958 | 0.946 - 0.981 | 0.96 | 11 | unclear |
| dct | 1000 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.968 | 0.955 - 0.983 | 0.93 | 7 | same |
| dct | 1000 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.14) | 0.962 | 0.950 - 0.988 | 0.88 | 14 | unclear |
| dct | 1024 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.966 | 0.956 - 0.981 | 0.96 | 6 | same |
| dct | 1024 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.960 | 0.947 - 0.980 | 0.98 | 10 | unclear |
| dct | 2048 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.14) | 0.962 | 0.948 - 0.974 | 0.95 | 7 | unclear |
| dct | 2048 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.957 | 0.942 - 0.969 | 1.00 | 7 | unclear |
| dct | 3000 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.06) | 0.01 (1.05) | 0.957 | 0.941 - 0.964 | 1.00 | 6 | unclear |
| dct | 3000 | resident | OTFFT-avx2 | final | 20/20 | 0.01 (1.06) | 0.01 (1.06) | 0.953 | 0.945 - 0.966 | 0.99 | 4 | unclear |
| dct | 4096 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.06) | 0.01 (1.05) | 0.948 | 0.931 - 0.960 | 1.00 | 8 | faster |
| dct | 4096 | resident | OTFFT-avx2 | final | 20/20 | 0.01 (1.06) | 0.01 (1.11) | 0.944 | 0.927 - 0.961 | 0.95 | 11 | faster |
| dct | 8192 | fresh | OTFFT-avx2 | final | 20/20 | 0.02 (1.06) | 0.02 (1.05) | 0.999 | 0.992 - 1.016 | 0.46 | 5 | same |
| dct | 8192 | resident | OTFFT-avx2 | final | 20/20 | 0.02 (1.06) | 0.02 (1.07) | 1.006 | 0.992 - 1.018 | 0.41 | 6 | same |
| dct | 10080 | fresh | OTFFT-avx2 | final | 20/20 | 0.02 (1.05) | 0.02 (1.08) | 0.954 | 0.940 - 0.972 | 0.95 | 9 | unclear |
| dct | 10080 | resident | OTFFT-avx2 | final | 20/20 | 0.02 (1.05) | 0.02 (1.08) | 0.953 | 0.938 - 0.972 | 0.96 | 11 | unclear |
| dct | 16384 | fresh | OTFFT-avx2 | final | 20/20 | 0.04 (1.07) | 0.04 (1.06) | 0.875 | 0.862 - 0.884 | 1.00 | 6 | faster |
| dct | 16384 | resident | OTFFT-avx2 | final | 20/20 | 0.04 (1.09) | 0.04 (1.06) | 0.867 | 0.856 - 0.876 | 1.00 | 5 | faster |
| dct | 32768 | fresh | OTFFT-avx2 | final | 20/20 | 0.09 (1.06) | 0.09 (1.09) | 1.000 | 0.983 - 1.015 | 0.55 | 8 | same |
| dct | 32768 | resident | OTFFT-avx2 | final | 20/20 | 0.09 (1.07) | 0.09 (1.05) | 0.994 | 0.984 - 1.003 | 0.67 | 3 | same |
| dct | 65536 | fresh | OTFFT-avx2 | final | 20/20 | 0.19 (1.08) | 0.19 (1.06) | 1.001 | 0.981 - 1.017 | 0.52 | 11 | same |
| dct | 65536 | resident | OTFFT-avx2 | final | 20/20 | 0.18 (1.08) | 0.18 (1.10) | 1.000 | 0.983 - 1.013 | 0.52 | 8 | same |
| real | 2 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.19) | 0.00 (1.26) | 0.836 | 0.816 - 0.872 | 0.92 | 37 | faster |
| real | 2 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.16) | 0.00 (1.31) | 0.873 | 0.845 - 0.920 | 0.83 | 60 | faster |
| real | 4 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.07) | 0.00 (1.05) | 1.000 | 0.988 - 1.019 | 0.39 | 8 | same |
| real | 4 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.07) | 0.00 (1.06) | 1.030 | 1.018 - 1.041 | 0.11 | 4 | unclear |
| real | 8 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.17) | 0.00 (1.12) | 0.997 | 0.989 - 1.017 | 0.45 | 7 | same |
| real | 8 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.30) | 0.00 (1.17) | 1.016 | 1.003 - 1.045 | 0.25 | 14 | unclear |
| real | 16 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 1.011 | 0.996 - 1.023 | 0.34 | 7 | same |
| real | 16 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.993 | 0.983 - 1.005 | 0.58 | 4 | same |
| real | 32 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.17) | 0.00 (1.26) | 0.910 | 0.889 - 0.931 | 0.92 | 18 | faster |
| real | 32 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.21) | 0.00 (1.06) | 0.906 | 0.890 - 0.923 | 1.00 | 11 | faster |
| real | 64 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.08) | 0.00 (1.15) | 0.995 | 0.986 - 1.007 | 0.54 | 4 | same |
| real | 64 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.10) | 0.00 (1.11) | 1.009 | 0.992 - 1.020 | 0.36 | 7 | same |
| real | 128 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.836 | 0.826 - 0.847 | 1.00 | 6 | faster |
| real | 128 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.19) | 0.914 | 0.901 - 0.937 | 0.90 | 13 | faster |
| real | 256 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.882 | 0.870 - 0.901 | 1.00 | 10 | faster |
| real | 256 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.06) | 0.924 | 0.903 - 0.936 | 1.00 | 11 | faster |
| real | 480 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.962 | 0.946 - 0.976 | 0.96 | 8 | unclear |
| real | 480 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.933 | 0.916 - 0.948 | 1.00 | 10 | faster |
| real | 512 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.16) | 0.00 (1.05) | 0.930 | 0.917 - 0.948 | 1.00 | 9 | faster |
| real | 512 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.05) | 0.00 (1.05) | 0.930 | 0.918 - 0.945 | 1.00 | 7 | faster |
| real | 1000 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.15) | 0.00 (1.06) | 0.957 | 0.938 - 0.975 | 0.93 | 13 | unclear |
| real | 1000 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.18) | 0.959 | 0.940 - 0.976 | 0.89 | 12 | unclear |
| real | 1024 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.05) | 0.953 | 0.942 - 0.969 | 0.97 | 7 | unclear |
| real | 1024 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.939 | 0.923 - 0.951 | 1.00 | 8 | faster |
| real | 2048 | fresh | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.13) | 0.943 | 0.930 - 0.962 | 0.95 | 10 | faster |
| real | 2048 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.951 | 0.937 - 0.969 | 0.98 | 9 | unclear |
| real | 3000 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.06) | 0.00 (1.06) | 0.927 | 0.907 - 0.940 | 1.00 | 12 | faster |
| real | 3000 | resident | OTFFT-avx2 | final | 20/20 | 0.00 (1.06) | 0.00 (1.06) | 0.937 | 0.914 - 0.952 | 1.00 | 14 | faster |
| real | 4096 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.05) | 0.01 (1.07) | 0.907 | 0.896 - 0.926 | 1.00 | 10 | faster |
| real | 4096 | resident | OTFFT-avx2 | final | 20/20 | 0.01 (1.05) | 0.00 (1.07) | 0.902 | 0.892 - 0.924 | 1.00 | 11 | faster |
| real | 8192 | fresh | OTFFT-avx2 | final | 20/20 | 0.01 (1.05) | 0.01 (1.06) | 1.000 | 0.990 - 1.011 | 0.48 | 4 | same |
| real | 8192 | resident | OTFFT-avx2 | final | 20/20 | 0.01 (1.04) | 0.01 (1.05) | 0.999 | 0.986 - 1.009 | 0.52 | 5 | same |
| real | 10080 | fresh | OTFFT-avx2 | final | 20/20 | 0.02 (1.06) | 0.02 (1.06) | 0.925 | 0.910 - 0.944 | 1.00 | 12 | faster |
| real | 10080 | resident | OTFFT-avx2 | final | 20/20 | 0.02 (1.06) | 0.02 (1.06) | 0.926 | 0.910 - 0.941 | 1.00 | 10 | faster |
| real | 16384 | fresh | OTFFT-avx2 | final | 20/20 | 0.03 (1.07) | 0.03 (1.08) | 0.888 | 0.879 - 0.907 | 1.00 | 8 | faster |
| real | 16384 | resident | OTFFT-avx2 | final | 20/20 | 0.03 (1.06) | 0.02 (1.08) | 0.869 | 0.863 - 0.892 | 1.00 | 9 | faster |
| real | 32768 | fresh | OTFFT-avx2 | final | 20/20 | 0.06 (1.07) | 0.06 (1.07) | 1.003 | 0.992 - 1.017 | 0.42 | 5 | same |
| real | 32768 | resident | OTFFT-avx2 | final | 20/20 | 0.06 (1.09) | 0.06 (1.08) | 1.004 | 0.989 - 1.022 | 0.43 | 9 | same |
| real | 65536 | fresh | OTFFT-avx2 | final | 20/20 | 0.21 (1.06) | 0.21 (1.06) | 1.003 | 0.987 - 1.016 | 0.47 | 8 | same |
| real | 65536 | resident | OTFFT-avx2 | final | 20/20 | 0.20 (1.06) | 0.20 (1.06) | 1.004 | 0.985 - 1.023 | 0.42 | 12 | same |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| dct | 2 | fresh | OTFFT-avx2 | final | 0.976 | scatter same, contiguous same |
| dct | 2 | resident | OTFFT-avx2 | final | 1.099 | scatter slower, contiguous slower |
| dct | 4 | fresh | OTFFT-avx2 | final | 0.981 | scatter same, contiguous unclear |
| dct | 4 | resident | OTFFT-avx2 | final | 0.962 | scatter same, contiguous unclear |
| dct | 8 | fresh | OTFFT-avx2 | final | 0.804 | scatter faster, contiguous faster |
| dct | 8 | resident | OTFFT-avx2 | final | 1.004 | scatter same, contiguous same |
| dct | 16 | fresh | OTFFT-avx2 | final | 0.816 | scatter faster, contiguous faster |
| dct | 16 | resident | OTFFT-avx2 | final | 0.994 | scatter same, contiguous same |
| dct | 32 | fresh | OTFFT-avx2 | final | 0.858 | scatter faster, contiguous faster |
| dct | 32 | resident | OTFFT-avx2 | final | 0.940 | scatter faster, contiguous faster |
| dct | 64 | fresh | OTFFT-avx2 | final | 0.957 | scatter unclear, contiguous unclear |
| dct | 64 | resident | OTFFT-avx2 | final | 1.001 | scatter same, contiguous same |
| dct | 128 | fresh | OTFFT-avx2 | final | 0.860 | scatter faster, contiguous faster |
| dct | 128 | resident | OTFFT-avx2 | final | 0.942 | scatter faster, contiguous faster |
| dct | 256 | fresh | OTFFT-avx2 | final | 0.917 | scatter faster, contiguous faster |
| dct | 256 | resident | OTFFT-avx2 | final | 0.944 | scatter faster, contiguous unclear |
| dct | 480 | fresh | OTFFT-avx2 | final | 0.953 | scatter faster, contiguous unclear |
| dct | 480 | resident | OTFFT-avx2 | final | 0.944 | scatter faster, contiguous unclear |
| dct | 512 | fresh | OTFFT-avx2 | final | 0.948 | scatter faster, contiguous unclear |
| dct | 512 | resident | OTFFT-avx2 | final | 0.948 | scatter faster, contiguous unclear |
| dct | 1000 | fresh | OTFFT-avx2 | final | 0.956 | scatter faster, contiguous same |
| dct | 1000 | resident | OTFFT-avx2 | final | 0.950 | scatter faster, contiguous unclear |
| dct | 1024 | fresh | OTFFT-avx2 | final | 0.953 | scatter faster, contiguous same |
| dct | 1024 | resident | OTFFT-avx2 | final | 0.949 | scatter faster, contiguous unclear |
| dct | 2048 | fresh | OTFFT-avx2 | final | 0.950 | scatter faster, contiguous unclear |
| dct | 2048 | resident | OTFFT-avx2 | final | 0.946 | scatter faster, contiguous unclear |
| dct | 3000 | fresh | OTFFT-avx2 | final | 0.944 | scatter faster, contiguous unclear |
| dct | 3000 | resident | OTFFT-avx2 | final | 0.943 | scatter faster, contiguous unclear |
| dct | 4096 | fresh | OTFFT-avx2 | final | 0.939 | scatter faster, contiguous faster |
| dct | 4096 | resident | OTFFT-avx2 | final | 0.935 | scatter faster, contiguous faster |
| dct | 8192 | fresh | OTFFT-avx2 | final | 0.994 | scatter same, contiguous same |
| dct | 8192 | resident | OTFFT-avx2 | final | 0.997 | scatter same, contiguous same |
| dct | 10080 | fresh | OTFFT-avx2 | final | 0.947 | scatter faster, contiguous unclear |
| dct | 10080 | resident | OTFFT-avx2 | final | 0.945 | scatter faster, contiguous unclear |
| dct | 16384 | fresh | OTFFT-avx2 | final | 0.869 | scatter faster, contiguous faster |
| dct | 16384 | resident | OTFFT-avx2 | final | 0.864 | scatter faster, contiguous faster |
| dct | 32768 | fresh | OTFFT-avx2 | final | 0.993 | scatter same, contiguous same |
| dct | 32768 | resident | OTFFT-avx2 | final | 0.988 | scatter same, contiguous same |
| dct | 65536 | fresh | OTFFT-avx2 | final | 0.990 | scatter same, contiguous same |
| dct | 65536 | resident | OTFFT-avx2 | final | 0.994 | scatter same, contiguous same |
| real | 2 | fresh | OTFFT-avx2 | final | 0.834 | scatter faster, contiguous faster |
| real | 2 | resident | OTFFT-avx2 | final | 0.859 | scatter faster, contiguous faster |
| real | 4 | fresh | OTFFT-avx2 | final | 1.003 | scatter same, contiguous same |
| real | 4 | resident | OTFFT-avx2 | final | 1.028 | scatter unclear, contiguous unclear |
| real | 8 | fresh | OTFFT-avx2 | final | 1.004 | scatter unclear, contiguous same |
| real | 8 | resident | OTFFT-avx2 | final | 1.014 | scatter unclear, contiguous unclear |
| real | 16 | fresh | OTFFT-avx2 | final | 1.004 | scatter same, contiguous same |
| real | 16 | resident | OTFFT-avx2 | final | 0.991 | scatter same, contiguous same |
| real | 32 | fresh | OTFFT-avx2 | final | 0.909 | scatter faster, contiguous faster |
| real | 32 | resident | OTFFT-avx2 | final | 0.904 | scatter faster, contiguous faster |
| real | 64 | fresh | OTFFT-avx2 | final | 1.003 | scatter same, contiguous same |
| real | 64 | resident | OTFFT-avx2 | final | 1.011 | scatter unclear, contiguous same |
| real | 128 | fresh | OTFFT-avx2 | final | 0.837 | scatter faster, contiguous faster |
| real | 128 | resident | OTFFT-avx2 | final | 0.914 | scatter faster, contiguous faster |
| real | 256 | fresh | OTFFT-avx2 | final | 0.880 | scatter faster, contiguous faster |
| real | 256 | resident | OTFFT-avx2 | final | 0.918 | scatter faster, contiguous faster |
| real | 480 | fresh | OTFFT-avx2 | final | 0.960 | scatter unclear, contiguous unclear |
| real | 480 | resident | OTFFT-avx2 | final | 0.932 | scatter faster, contiguous faster |
| real | 512 | fresh | OTFFT-avx2 | final | 0.926 | scatter faster, contiguous faster |
| real | 512 | resident | OTFFT-avx2 | final | 0.926 | scatter faster, contiguous faster |
| real | 1000 | fresh | OTFFT-avx2 | final | 0.958 | scatter unclear, contiguous unclear |
| real | 1000 | resident | OTFFT-avx2 | final | 0.960 | scatter unclear, contiguous unclear |
| real | 1024 | fresh | OTFFT-avx2 | final | 0.949 | scatter faster, contiguous unclear |
| real | 1024 | resident | OTFFT-avx2 | final | 0.937 | scatter faster, contiguous faster |
| real | 2048 | fresh | OTFFT-avx2 | final | 0.940 | scatter faster, contiguous faster |
| real | 2048 | resident | OTFFT-avx2 | final | 0.946 | scatter faster, contiguous unclear |
| real | 3000 | fresh | OTFFT-avx2 | final | 0.926 | scatter faster, contiguous faster |
| real | 3000 | resident | OTFFT-avx2 | final | 0.931 | scatter faster, contiguous faster |
| real | 4096 | fresh | OTFFT-avx2 | final | 0.904 | scatter faster, contiguous faster |
| real | 4096 | resident | OTFFT-avx2 | final | 0.900 | scatter faster, contiguous faster |
| real | 8192 | fresh | OTFFT-avx2 | final | 1.000 | scatter same, contiguous same |
| real | 8192 | resident | OTFFT-avx2 | final | 0.999 | scatter same, contiguous same |
| real | 10080 | fresh | OTFFT-avx2 | final | 0.926 | scatter faster, contiguous faster |
| real | 10080 | resident | OTFFT-avx2 | final | 0.923 | scatter faster, contiguous faster |
| real | 16384 | fresh | OTFFT-avx2 | final | 0.889 | scatter faster, contiguous faster |
| real | 16384 | resident | OTFFT-avx2 | final | 0.875 | scatter faster, contiguous faster |
| real | 32768 | fresh | OTFFT-avx2 | final | 1.002 | scatter same, contiguous same |
| real | 32768 | resident | OTFFT-avx2 | final | 1.000 | scatter same, contiguous same |
| real | 65536 | fresh | OTFFT-avx2 | final | 0.997 | scatter same, contiguous same |
| real | 65536 | resident | OTFFT-avx2 | final | 0.994 | scatter same, contiguous same |

