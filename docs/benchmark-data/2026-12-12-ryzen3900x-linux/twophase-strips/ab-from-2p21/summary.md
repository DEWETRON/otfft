Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 1048576 | resident | OTFFT-avx2 | strips | 20/20 | 11.57 (1.02) | 11.65 (1.03) | 1.007 | 1.003 - 1.011 | 0.15 | 2 | same |
| complex | 2097152 | resident | OTFFT-avx2 | strips | 20/20 | 25.05 (1.01) | 22.54 (1.05) | 0.900 | 0.895 - 0.904 | 1.00 | 2 | faster |
| complex | 4194304 | resident | OTFFT-avx2 | strips | 20/20 | 48.05 (1.02) | 41.81 (1.06) | 0.870 | 0.866 - 0.897 | 1.00 | 11 | faster |
| complex | 8388608 | resident | OTFFT-avx2 | strips | 20/20 | 153.84 (1.01) | 238.27 (1.02) | 1.549 | 1.541 - 1.556 | 0.00 | 2 | slower |
| complex | 16777216 | resident | OTFFT-avx2 | strips | 20/20 | 318.23 (1.02) | 686.36 (1.02) | 2.157 | 2.154 - 2.165 | 0.00 | 2 | slower |
| dct | 1048576 | resident | OTFFT-avx2 | strips | 20/20 | 8.02 (1.01) | 8.03 (1.01) | 1.002 | 0.999 - 1.004 | 0.37 | 2 | same |
| dct | 2097152 | resident | OTFFT-avx2 | strips | 20/20 | 17.95 (1.01) | 17.99 (1.02) | 1.002 | 1.000 - 1.005 | 0.35 | 2 | same |
| dct | 4194304 | resident | OTFFT-avx2 | strips | 20/20 | 39.80 (1.02) | 40.20 (1.03) | 1.010 | 1.007 - 1.013 | 0.07 | 2 | same |
| dct | 8388608 | resident | OTFFT-avx2 | strips | 20/20 | 88.14 (1.01) | 80.45 (1.05) | 0.913 | 0.910 - 0.914 | 1.00 | 2 | faster |
| dct | 16777216 | resident | OTFFT-avx2 | strips | 20/20 | 235.23 (1.02) | 171.97 (1.04) | 0.731 | 0.729 - 0.733 | 1.00 | 2 | faster |
| real | 1048576 | resident | OTFFT-avx2 | strips | 20/20 | 4.82 (1.07) | 4.85 (1.03) | 1.006 | 1.002 - 1.009 | 0.29 | 2 | same |
| real | 2097152 | resident | OTFFT-avx2 | strips | 20/20 | 11.70 (1.02) | 11.70 (1.02) | 1.000 | 0.996 - 1.004 | 0.48 | 2 | same |
| real | 4194304 | resident | OTFFT-avx2 | strips | 20/20 | 26.61 (1.01) | 27.21 (1.03) | 1.023 | 1.019 - 1.025 | 0.00 | 2 | same |
| real | 8388608 | resident | OTFFT-avx2 | strips | 20/20 | 59.62 (1.01) | 55.64 (1.01) | 0.933 | 0.931 - 0.936 | 1.00 | 2 | faster |
| real | 16777216 | resident | OTFFT-avx2 | strips | 20/20 | 187.84 (1.01) | 266.84 (1.02) | 1.421 | 1.415 - 1.425 | 0.00 | 2 | slower |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 1048576 | resident | OTFFT-avx2 | strips | 20/20 | 13.28 (1.16) | 13.28 (1.07) | 1.000 | 0.997 - 1.004 | 0.45 | 2 | same |
| complex | 2097152 | resident | OTFFT-avx2 | strips | 20/20 | 75.11 (1.95) | 29.93 (1.03) | 0.398 | 0.397 - 0.399 | 1.00 | 2 | faster |
| complex | 4194304 | resident | OTFFT-avx2 | strips | 20/20 | 110.03 (1.34) | 72.34 (1.45) | 0.657 | 0.648 - 0.673 | 1.00 | 11 | faster |
| complex | 8388608 | resident | OTFFT-avx2 | strips | 20/20 | 163.93 (1.16) | 115.11 (1.04) | 0.702 | 0.684 - 0.712 | 1.00 | 14 | faster |
| complex | 16777216 | resident | OTFFT-avx2 | strips | 20/20 | 470.05 (1.68) | 292.56 (1.71) | 0.622 | 0.612 - 0.637 | 0.93 | 14 | faster |
| dct | 1048576 | resident | OTFFT-avx2 | strips | 20/20 | 8.05 (1.02) | 8.07 (1.03) | 1.002 | 0.996 - 1.006 | 0.44 | 2 | same |
| dct | 2097152 | resident | OTFFT-avx2 | strips | 20/20 | 18.78 (1.07) | 18.84 (1.05) | 1.003 | 0.985 - 1.010 | 0.54 | 6 | same |
| dct | 4194304 | resident | OTFFT-avx2 | strips | 20/20 | 41.03 (1.09) | 41.70 (1.08) | 1.016 | 0.989 - 1.050 | 0.31 | 29 | unclear |
| dct | 8388608 | resident | OTFFT-avx2 | strips | 20/20 | 194.17 (1.07) | 104.71 (1.26) | 0.539 | 0.538 - 0.540 | 1.00 | 2 | faster |
| dct | 16777216 | resident | OTFFT-avx2 | strips | 20/20 | 392.99 (1.56) | 183.73 (1.03) | 0.468 | 0.465 - 0.549 | 1.00 | 225 | faster |
| real | 1048576 | resident | OTFFT-avx2 | strips | 20/20 | 4.88 (1.21) | 4.88 (1.26) | 1.000 | 0.995 - 1.014 | 0.45 | 3 | same |
| real | 2097152 | resident | OTFFT-avx2 | strips | 20/20 | 12.62 (1.27) | 12.84 (1.24) | 1.018 | 0.980 - 1.054 | 0.40 | 44 | unclear |
| real | 4194304 | resident | OTFFT-avx2 | strips | 20/20 | 29.53 (1.11) | 29.66 (1.08) | 1.004 | 0.988 - 1.021 | 0.44 | 10 | same |
| real | 8388608 | resident | OTFFT-avx2 | strips | 20/20 | 128.61 (1.22) | 85.78 (1.32) | 0.667 | 0.638 - 0.681 | 1.00 | 36 | faster |
| real | 16777216 | resident | OTFFT-avx2 | strips | 20/20 | 237.12 (1.47) | 146.12 (1.03) | 0.616 | 0.588 - 0.621 | 1.00 | 25 | faster |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 1048576 | resident | OTFFT-avx2 | strips | 1.003 | scatter same, contiguous same |
| complex | 2097152 | resident | OTFFT-avx2 | strips | 0.599 | scatter faster, contiguous faster |
| complex | 4194304 | resident | OTFFT-avx2 | strips | 0.756 | scatter faster, contiguous faster |
| complex | 8388608 | resident | OTFFT-avx2 | strips | 1.043 | scatter slower, contiguous faster |
| complex | 16777216 | resident | OTFFT-avx2 | strips | 1.159 | scatter slower, contiguous faster |
| dct | 1048576 | resident | OTFFT-avx2 | strips | 1.002 | scatter same, contiguous same |
| dct | 2097152 | resident | OTFFT-avx2 | strips | 1.003 | scatter same, contiguous same |
| dct | 4194304 | resident | OTFFT-avx2 | strips | 1.013 | scatter same, contiguous unclear |
| dct | 8388608 | resident | OTFFT-avx2 | strips | 0.702 | scatter faster, contiguous faster |
| dct | 16777216 | resident | OTFFT-avx2 | strips | 0.585 | scatter faster, contiguous faster |
| real | 1048576 | resident | OTFFT-avx2 | strips | 1.003 | scatter same, contiguous same |
| real | 2097152 | resident | OTFFT-avx2 | strips | 1.009 | scatter same, contiguous unclear |
| real | 4194304 | resident | OTFFT-avx2 | strips | 1.013 | scatter same, contiguous same |
| real | 8388608 | resident | OTFFT-avx2 | strips | 0.789 | scatter faster, contiguous faster |
| real | 16777216 | resident | OTFFT-avx2 | strips | 0.936 | scatter slower, contiguous faster |
