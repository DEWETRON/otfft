Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 1000000 | fresh | OTFFT-avx2 | firstpass | 30/30 | 3.05 (1.20) | 3.02 (1.19) | 0.992 | 0.989 - 0.997 | 0.78 | 2 | same |
| complex | 1000000 | resident | OTFFT-avx2 | firstpass | 30/30 | 1.30 (1.31) | 1.28 (1.30) | 0.986 | 0.979 - 0.997 | 0.73 | 4 | same |
| real | 1000000 | fresh | OTFFT-avx2 | firstpass | 30/30 | 2.86 (1.17) | 2.85 (1.23) | 0.995 | 0.987 - 1.003 | 0.60 | 4 | same |
| real | 1000000 | resident | OTFFT-avx2 | firstpass | 30/30 | 1.53 (1.23) | 1.53 (1.26) | 0.999 | 0.990 - 1.010 | 0.54 | 6 | same |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 1000000 | fresh | OTFFT-avx2 | firstpass | 30/30 | 2.97 (1.21) | 2.93 (1.12) | 0.989 | 0.945 - 0.994 | 0.83 | 32 | unclear |
| complex | 1000000 | resident | OTFFT-avx2 | firstpass | 30/30 | 1.31 (1.35) | 1.28 (1.31) | 0.980 | 0.971 - 0.988 | 0.80 | 4 | same |
| real | 1000000 | fresh | OTFFT-avx2 | firstpass | 30/30 | 2.81 (1.21) | 2.81 (1.16) | 0.998 | 0.979 - 1.010 | 0.59 | 13 | same |
| real | 1000000 | resident | OTFFT-avx2 | firstpass | 30/30 | 1.53 (1.29) | 1.52 (1.22) | 0.996 | 0.987 - 1.009 | 0.54 | 6 | same |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 1000000 | fresh | OTFFT-avx2 | firstpass | 0.990 | scatter same, contiguous unclear |
| complex | 1000000 | resident | OTFFT-avx2 | firstpass | 0.983 | scatter same, contiguous same |
| real | 1000000 | fresh | OTFFT-avx2 | firstpass | 0.997 | scatter same, contiguous same |
| real | 1000000 | resident | OTFFT-avx2 | firstpass | 0.997 | scatter same, contiguous same |

