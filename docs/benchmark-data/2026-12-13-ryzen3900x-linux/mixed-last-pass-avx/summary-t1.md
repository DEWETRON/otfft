Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.888 | 0.884 - 0.892 | 1.00 | 2 | faster |
| complex | 480 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.01) | 0.891 | 0.888 - 0.895 | 1.00 | 2 | faster |
| complex | 1000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.879 | 0.875 - 0.883 | 1.00 | 2 | faster |
| complex | 1000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.871 | 0.868 - 0.875 | 1.00 | 2 | faster |
| complex | 3000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.03) | 0.01 (1.01) | 0.931 | 0.925 - 0.935 | 1.00 | 2 | faster |
| complex | 3000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.02) | 0.01 (1.03) | 0.926 | 0.921 - 0.929 | 1.00 | 2 | faster |
| complex | 10080 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.03 (1.02) | 0.03 (1.02) | 0.888 | 0.882 - 0.892 | 1.00 | 2 | faster |
| complex | 10080 | resident | OTFFT-avx2 | endymm | 20/20 | 0.03 (1.02) | 0.03 (1.02) | 0.876 | 0.871 - 0.879 | 1.00 | 2 | faster |
| complex | 100000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.41 (1.02) | 0.38 (1.02) | 0.919 | 0.916 - 0.924 | 1.00 | 2 | faster |
| complex | 100000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.38 (1.02) | 0.35 (1.02) | 0.914 | 0.909 - 0.918 | 1.00 | 2 | faster |
| complex | 1000000 | fresh | OTFFT-avx2 | endymm | 20/20 | 12.80 (1.03) | 12.14 (1.05) | 0.949 | 0.944 - 0.956 | 1.00 | 2 | faster |
| complex | 1000000 | resident | OTFFT-avx2 | endymm | 20/20 | 12.00 (1.04) | 11.35 (1.02) | 0.946 | 0.940 - 0.949 | 1.00 | 2 | faster |
| dct | 480 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.977 | 0.971 - 0.980 | 1.00 | 2 | same |
| dct | 480 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.01) | 0.00 (1.02) | 0.979 | 0.975 - 0.982 | 1.00 | 2 | same |
| dct | 1000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.926 | 0.923 - 0.929 | 1.00 | 2 | faster |
| dct | 1000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.922 | 0.918 - 0.926 | 1.00 | 2 | faster |
| dct | 3000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.01) | 0.01 (1.01) | 0.957 | 0.955 - 0.960 | 1.00 | 2 | same |
| dct | 3000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.01) | 0.01 (1.01) | 0.955 | 0.952 - 0.957 | 1.00 | 2 | same |
| dct | 10080 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.03 (1.02) | 0.03 (1.02) | 0.930 | 0.927 - 0.933 | 1.00 | 2 | faster |
| dct | 10080 | resident | OTFFT-avx2 | endymm | 20/20 | 0.03 (1.01) | 0.02 (1.02) | 0.927 | 0.923 - 0.929 | 1.00 | 2 | faster |
| dct | 100000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.32 (1.02) | 0.30 (1.04) | 0.951 | 0.948 - 0.955 | 1.00 | 2 | unclear |
| dct | 100000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.30 (1.09) | 0.29 (1.06) | 0.945 | 0.942 - 0.950 | 1.00 | 2 | faster |
| dct | 1000000 | fresh | OTFFT-avx2 | endymm | 20/20 | 9.16 (1.02) | 9.10 (1.02) | 0.993 | 0.989 - 0.999 | 0.80 | 2 | same |
| dct | 1000000 | resident | OTFFT-avx2 | endymm | 20/20 | 8.43 (1.02) | 8.40 (1.02) | 0.996 | 0.991 - 1.000 | 0.74 | 2 | same |
| real | 480 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.954 | 0.950 - 0.960 | 1.00 | 2 | same |
| real | 480 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.954 | 0.946 - 0.959 | 1.00 | 2 | unclear |
| real | 1000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.899 | 0.896 - 0.900 | 1.00 | 2 | faster |
| real | 1000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.891 | 0.887 - 0.896 | 1.00 | 2 | faster |
| real | 3000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.944 | 0.941 - 0.946 | 1.00 | 2 | faster |
| real | 3000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.01) | 0.00 (1.01) | 0.942 | 0.939 - 0.944 | 1.00 | 2 | faster |
| real | 10080 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.02 (1.02) | 0.02 (1.01) | 0.911 | 0.908 - 0.913 | 1.00 | 2 | faster |
| real | 10080 | resident | OTFFT-avx2 | endymm | 20/20 | 0.02 (1.03) | 0.02 (1.02) | 0.905 | 0.902 - 0.908 | 1.00 | 2 | faster |
| real | 100000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.26 (1.02) | 0.24 (1.02) | 0.937 | 0.935 - 0.940 | 1.00 | 2 | faster |
| real | 100000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.24 (1.02) | 0.23 (1.02) | 0.932 | 0.928 - 0.937 | 1.00 | 2 | faster |
| real | 1000000 | fresh | OTFFT-avx2 | endymm | 20/20 | 6.76 (1.03) | 6.71 (1.03) | 0.993 | 0.987 - 0.999 | 0.73 | 2 | same |
| real | 1000000 | resident | OTFFT-avx2 | endymm | 20/20 | 5.45 (1.08) | 5.39 (1.05) | 0.988 | 0.979 - 0.997 | 0.76 | 3 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.895 | 0.888 - 0.898 | 1.00 | 2 | faster |
| complex | 480 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.897 | 0.890 - 0.900 | 1.00 | 2 | faster |
| complex | 1000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.880 | 0.874 - 0.888 | 1.00 | 2 | faster |
| complex | 1000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.03) | 0.00 (1.02) | 0.874 | 0.869 - 0.877 | 1.00 | 2 | faster |
| complex | 3000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.932 | 0.927 - 0.937 | 1.00 | 2 | faster |
| complex | 3000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.925 | 0.919 - 0.930 | 1.00 | 2 | faster |
| complex | 10080 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.03 (1.03) | 0.03 (1.02) | 0.887 | 0.882 - 0.893 | 1.00 | 2 | faster |
| complex | 10080 | resident | OTFFT-avx2 | endymm | 20/20 | 0.03 (1.03) | 0.03 (1.03) | 0.875 | 0.871 - 0.881 | 1.00 | 2 | faster |
| complex | 100000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.41 (1.02) | 0.38 (1.05) | 0.925 | 0.919 - 0.928 | 1.00 | 2 | faster |
| complex | 100000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.38 (1.05) | 0.35 (1.05) | 0.917 | 0.912 - 0.920 | 1.00 | 2 | faster |
| complex | 1000000 | fresh | OTFFT-avx2 | endymm | 20/20 | 12.38 (1.05) | 11.65 (1.05) | 0.942 | 0.937 - 0.954 | 1.00 | 3 | faster |
| complex | 1000000 | resident | OTFFT-avx2 | endymm | 20/20 | 11.37 (1.03) | 10.72 (1.04) | 0.943 | 0.938 - 0.948 | 1.00 | 2 | faster |
| dct | 480 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.01) | 0.00 (1.02) | 0.974 | 0.971 - 0.978 | 1.00 | 2 | same |
| dct | 480 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.976 | 0.973 - 0.980 | 1.00 | 2 | same |
| dct | 1000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.01) | 0.00 (1.02) | 0.926 | 0.924 - 0.929 | 1.00 | 2 | faster |
| dct | 1000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.920 | 0.919 - 0.923 | 1.00 | 2 | faster |
| dct | 3000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.958 | 0.954 - 0.961 | 1.00 | 2 | same |
| dct | 3000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.02) | 0.01 (1.03) | 0.956 | 0.950 - 0.959 | 1.00 | 2 | same |
| dct | 10080 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.03 (1.02) | 0.03 (1.02) | 0.929 | 0.925 - 0.932 | 1.00 | 2 | faster |
| dct | 10080 | resident | OTFFT-avx2 | endymm | 20/20 | 0.03 (1.03) | 0.02 (1.01) | 0.926 | 0.923 - 0.929 | 1.00 | 2 | faster |
| dct | 100000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.32 (1.02) | 0.30 (1.06) | 0.952 | 0.946 - 0.955 | 1.00 | 2 | unclear |
| dct | 100000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.30 (1.02) | 0.29 (1.07) | 0.946 | 0.941 - 0.950 | 0.98 | 2 | faster |
| dct | 1000000 | fresh | OTFFT-avx2 | endymm | 20/20 | 9.23 (1.13) | 9.36 (1.13) | 1.014 | 0.975 - 1.043 | 0.46 | 37 | unclear |
| dct | 1000000 | resident | OTFFT-avx2 | endymm | 20/20 | 8.54 (1.20) | 8.53 (1.15) | 0.998 | 0.960 - 1.040 | 0.51 | 54 | unclear |
| real | 480 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.960 | 0.956 - 0.963 | 1.00 | 2 | same |
| real | 480 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.01) | 0.00 (1.02) | 0.958 | 0.956 - 0.962 | 1.00 | 2 | same |
| real | 1000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.03) | 0.902 | 0.897 - 0.906 | 1.00 | 2 | faster |
| real | 1000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.00 (1.02) | 0.00 (1.02) | 0.895 | 0.892 - 0.898 | 1.00 | 2 | faster |
| real | 3000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.02) | 0.01 (1.02) | 0.948 | 0.945 - 0.951 | 1.00 | 2 | faster |
| real | 3000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.01 (1.03) | 0.00 (1.02) | 0.943 | 0.939 - 0.947 | 1.00 | 2 | faster |
| real | 10080 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.02 (1.05) | 0.02 (1.02) | 0.911 | 0.908 - 0.915 | 1.00 | 2 | faster |
| real | 10080 | resident | OTFFT-avx2 | endymm | 20/20 | 0.02 (1.05) | 0.02 (1.01) | 0.904 | 0.902 - 0.909 | 1.00 | 2 | faster |
| real | 100000 | fresh | OTFFT-avx2 | endymm | 20/20 | 0.26 (1.02) | 0.24 (1.05) | 0.938 | 0.936 - 0.942 | 1.00 | 2 | faster |
| real | 100000 | resident | OTFFT-avx2 | endymm | 20/20 | 0.24 (1.03) | 0.23 (1.05) | 0.935 | 0.932 - 0.937 | 1.00 | 2 | faster |
| real | 1000000 | fresh | OTFFT-avx2 | endymm | 20/20 | 6.37 (1.02) | 6.25 (1.03) | 0.981 | 0.978 - 0.984 | 0.96 | 2 | same |
| real | 1000000 | resident | OTFFT-avx2 | endymm | 20/20 | 4.93 (1.02) | 4.83 (1.07) | 0.980 | 0.973 - 0.987 | 0.85 | 2 | same |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 480 | fresh | OTFFT-avx2 | endymm | 0.891 | scatter faster, contiguous faster |
| complex | 480 | resident | OTFFT-avx2 | endymm | 0.894 | scatter faster, contiguous faster |
| complex | 1000 | fresh | OTFFT-avx2 | endymm | 0.879 | scatter faster, contiguous faster |
| complex | 1000 | resident | OTFFT-avx2 | endymm | 0.872 | scatter faster, contiguous faster |
| complex | 3000 | fresh | OTFFT-avx2 | endymm | 0.931 | scatter faster, contiguous faster |
| complex | 3000 | resident | OTFFT-avx2 | endymm | 0.926 | scatter faster, contiguous faster |
| complex | 10080 | fresh | OTFFT-avx2 | endymm | 0.888 | scatter faster, contiguous faster |
| complex | 10080 | resident | OTFFT-avx2 | endymm | 0.876 | scatter faster, contiguous faster |
| complex | 100000 | fresh | OTFFT-avx2 | endymm | 0.922 | scatter faster, contiguous faster |
| complex | 100000 | resident | OTFFT-avx2 | endymm | 0.916 | scatter faster, contiguous faster |
| complex | 1000000 | fresh | OTFFT-avx2 | endymm | 0.945 | scatter faster, contiguous faster |
| complex | 1000000 | resident | OTFFT-avx2 | endymm | 0.944 | scatter faster, contiguous faster |
| dct | 480 | fresh | OTFFT-avx2 | endymm | 0.975 | scatter same, contiguous same |
| dct | 480 | resident | OTFFT-avx2 | endymm | 0.978 | scatter same, contiguous same |
| dct | 1000 | fresh | OTFFT-avx2 | endymm | 0.926 | scatter faster, contiguous faster |
| dct | 1000 | resident | OTFFT-avx2 | endymm | 0.921 | scatter faster, contiguous faster |
| dct | 3000 | fresh | OTFFT-avx2 | endymm | 0.957 | scatter same, contiguous same |
| dct | 3000 | resident | OTFFT-avx2 | endymm | 0.955 | scatter same, contiguous same |
| dct | 10080 | fresh | OTFFT-avx2 | endymm | 0.930 | scatter faster, contiguous faster |
| dct | 10080 | resident | OTFFT-avx2 | endymm | 0.926 | scatter faster, contiguous faster |
| dct | 100000 | fresh | OTFFT-avx2 | endymm | 0.952 | scatter unclear, contiguous unclear |
| dct | 100000 | resident | OTFFT-avx2 | endymm | 0.945 | scatter faster, contiguous faster |
| dct | 1000000 | fresh | OTFFT-avx2 | endymm | 1.004 | scatter same, contiguous unclear |
| dct | 1000000 | resident | OTFFT-avx2 | endymm | 0.997 | scatter same, contiguous unclear |
| real | 480 | fresh | OTFFT-avx2 | endymm | 0.957 | scatter same, contiguous same |
| real | 480 | resident | OTFFT-avx2 | endymm | 0.956 | scatter unclear, contiguous same |
| real | 1000 | fresh | OTFFT-avx2 | endymm | 0.901 | scatter faster, contiguous faster |
| real | 1000 | resident | OTFFT-avx2 | endymm | 0.893 | scatter faster, contiguous faster |
| real | 3000 | fresh | OTFFT-avx2 | endymm | 0.946 | scatter faster, contiguous faster |
| real | 3000 | resident | OTFFT-avx2 | endymm | 0.943 | scatter faster, contiguous faster |
| real | 10080 | fresh | OTFFT-avx2 | endymm | 0.911 | scatter faster, contiguous faster |
| real | 10080 | resident | OTFFT-avx2 | endymm | 0.905 | scatter faster, contiguous faster |
| real | 100000 | fresh | OTFFT-avx2 | endymm | 0.938 | scatter faster, contiguous faster |
| real | 100000 | resident | OTFFT-avx2 | endymm | 0.934 | scatter faster, contiguous faster |
| real | 1000000 | fresh | OTFFT-avx2 | endymm | 0.987 | scatter same, contiguous same |
| real | 1000000 | resident | OTFFT-avx2 | endymm | 0.984 | scatter same, contiguous same |

