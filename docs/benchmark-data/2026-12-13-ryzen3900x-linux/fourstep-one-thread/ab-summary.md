Baseline: master. Ratio = median time of the variant / median time of the baseline, over the processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster than one of the baseline; spread: slowest / fastest process; needed: processes per variant for an interval of about +-0.025. Verdict limits: 0.95 and 1.03.

State: scatter

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 4194304 | fresh | OTFFT-avx2 | fourstep | 20/20 | 45.80 (1.06) | 45.96 (1.06) | 1.003 | 0.997 - 1.010 | 0.39 | 2 | same |
| complex | 4194304 | resident | OTFFT-avx2 | fourstep | 20/20 | 40.75 (1.07) | 41.60 (1.08) | 1.021 | 0.996 - 1.045 | 0.42 | 19 | unclear |
| complex | 8388608 | fresh | OTFFT-avx2 | fourstep | 20/20 | 164.48 (1.01) | 109.59 (1.01) | 0.666 | 0.665 - 0.668 | 1.00 | 2 | faster |
| complex | 8388608 | resident | OTFFT-avx2 | fourstep | 20/20 | 154.17 (1.01) | 98.79 (1.01) | 0.641 | 0.639 - 0.643 | 1.00 | 2 | faster |
| complex | 16777216 | fresh | OTFFT-avx2 | fourstep | 20/20 | 339.49 (1.01) | 221.54 (1.01) | 0.653 | 0.651 - 0.654 | 1.00 | 2 | faster |
| complex | 16777216 | resident | OTFFT-avx2 | fourstep | 20/20 | 318.16 (1.02) | 199.54 (1.01) | 0.627 | 0.626 - 0.628 | 1.00 | 2 | faster |
| dct | 4194304 | fresh | OTFFT-avx2 | fourstep | 20/20 | 42.86 (1.01) | 42.80 (1.04) | 0.999 | 0.997 - 1.002 | 0.47 | 2 | same |
| dct | 4194304 | resident | OTFFT-avx2 | fourstep | 20/20 | 40.24 (1.04) | 40.33 (1.04) | 1.002 | 0.998 - 1.005 | 0.40 | 2 | same |
| dct | 8388608 | fresh | OTFFT-avx2 | fourstep | 20/20 | 90.48 (1.03) | 90.64 (1.02) | 1.002 | 0.999 - 1.004 | 0.41 | 2 | same |
| dct | 8388608 | resident | OTFFT-avx2 | fourstep | 20/20 | 85.38 (1.04) | 85.49 (1.03) | 1.001 | 0.996 - 1.005 | 0.49 | 2 | same |
| dct | 16777216 | fresh | OTFFT-avx2 | fourstep | 20/20 | 245.04 (1.01) | 206.62 (1.01) | 0.843 | 0.842 - 0.844 | 1.00 | 2 | faster |
| dct | 16777216 | resident | OTFFT-avx2 | fourstep | 20/20 | 234.80 (1.02) | 196.45 (1.01) | 0.837 | 0.835 - 0.838 | 1.00 | 2 | faster |
| real | 4194304 | fresh | OTFFT-avx2 | fourstep | 20/20 | 28.57 (1.02) | 28.69 (1.06) | 1.004 | 0.997 - 1.010 | 0.38 | 2 | same |
| real | 4194304 | resident | OTFFT-avx2 | fourstep | 20/20 | 25.78 (1.05) | 25.86 (1.06) | 1.003 | 0.996 - 1.010 | 0.41 | 2 | same |
| real | 8388608 | fresh | OTFFT-avx2 | fourstep | 20/20 | 57.45 (1.03) | 57.67 (1.04) | 1.004 | 0.996 - 1.007 | 0.47 | 2 | same |
| real | 8388608 | resident | OTFFT-avx2 | fourstep | 20/20 | 52.38 (1.04) | 52.32 (1.05) | 0.999 | 0.994 - 1.006 | 0.48 | 2 | same |
| real | 16777216 | fresh | OTFFT-avx2 | fourstep | 20/20 | 198.42 (1.01) | 147.64 (1.01) | 0.744 | 0.742 - 0.745 | 1.00 | 2 | faster |
| real | 16777216 | resident | OTFFT-avx2 | fourstep | 20/20 | 188.26 (1.01) | 136.99 (1.01) | 0.728 | 0.725 - 0.729 | 1.00 | 2 | faster |

State: contiguous

| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) | ratio | 95% interval | P(faster) | needed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 4194304 | fresh | OTFFT-avx2 | fourstep | 20/20 | 136.22 (1.06) | 135.64 (2.83) | 0.996 | 0.977 - 1.025 | 0.47 | 19 | same |
| complex | 4194304 | resident | OTFFT-avx2 | fourstep | 20/20 | 131.30 (1.06) | 130.62 (3.02) | 0.995 | 0.976 - 1.025 | 0.51 | 20 | same |
| complex | 8388608 | fresh | OTFFT-avx2 | fourstep | 20/20 | 171.97 (1.05) | 129.07 (1.19) | 0.751 | 0.732 - 0.771 | 1.00 | 23 | faster |
| complex | 8388608 | resident | OTFFT-avx2 | fourstep | 20/20 | 162.10 (1.06) | 119.22 (1.21) | 0.735 | 0.718 - 0.758 | 1.00 | 24 | faster |
| complex | 16777216 | fresh | OTFFT-avx2 | fourstep | 20/20 | 491.59 (1.51) | 280.21 (1.15) | 0.570 | 0.563 - 0.575 | 1.00 | 4 | faster |
| complex | 16777216 | resident | OTFFT-avx2 | fourstep | 20/20 | 472.22 (1.54) | 260.28 (1.15) | 0.551 | 0.545 - 0.558 | 1.00 | 5 | faster |
| dct | 4194304 | fresh | OTFFT-avx2 | fourstep | 20/20 | 43.85 (1.02) | 43.73 (1.01) | 0.997 | 0.996 - 0.999 | 0.71 | 2 | same |
| dct | 4194304 | resident | OTFFT-avx2 | fourstep | 20/20 | 41.31 (1.01) | 41.22 (1.02) | 0.998 | 0.995 - 1.000 | 0.69 | 2 | same |
| dct | 8388608 | fresh | OTFFT-avx2 | fourstep | 20/20 | 111.10 (1.01) | 111.03 (1.01) | 0.999 | 0.998 - 1.003 | 0.43 | 2 | same |
| dct | 8388608 | resident | OTFFT-avx2 | fourstep | 20/20 | 105.97 (1.03) | 106.20 (1.01) | 1.002 | 0.998 - 1.005 | 0.43 | 2 | same |
| dct | 16777216 | fresh | OTFFT-avx2 | fourstep | 20/20 | 404.62 (1.41) | 240.25 (1.16) | 0.594 | 0.592 - 0.596 | 1.00 | 2 | faster |
| dct | 16777216 | resident | OTFFT-avx2 | fourstep | 20/20 | 394.76 (1.42) | 231.20 (1.17) | 0.586 | 0.583 - 0.588 | 1.00 | 2 | faster |
| real | 4194304 | fresh | OTFFT-avx2 | fourstep | 20/20 | 29.23 (1.07) | 29.14 (1.06) | 0.997 | 0.987 - 1.007 | 0.58 | 4 | same |
| real | 4194304 | resident | OTFFT-avx2 | fourstep | 20/20 | 26.61 (1.08) | 26.49 (1.08) | 0.996 | 0.984 - 1.008 | 0.59 | 5 | same |
| real | 8388608 | fresh | OTFFT-avx2 | fourstep | 20/20 | 80.44 (1.10) | 80.30 (1.02) | 0.998 | 0.994 - 1.003 | 0.57 | 2 | same |
| real | 8388608 | resident | OTFFT-avx2 | fourstep | 20/20 | 75.40 (1.10) | 75.24 (1.02) | 0.998 | 0.994 - 1.001 | 0.64 | 2 | same |
| real | 16777216 | fresh | OTFFT-avx2 | fourstep | 20/20 | 246.04 (1.16) | 148.08 (1.01) | 0.602 | 0.598 - 0.606 | 1.00 | 2 | faster |
| real | 16777216 | resident | OTFFT-avx2 | fourstep | 20/20 | 236.11 (1.18) | 138.04 (1.01) | 0.585 | 0.580 - 0.588 | 1.00 | 2 | faster |

Over the states (geometric mean of the ratios; the verdicts per state)

| kind | n | input | library | variant | geometric mean | verdicts |
|---|---|---|---|---|---|---|
| complex | 4194304 | fresh | OTFFT-avx2 | fourstep | 1.000 | scatter same, contiguous same |
| complex | 4194304 | resident | OTFFT-avx2 | fourstep | 1.008 | scatter unclear, contiguous same |
| complex | 8388608 | fresh | OTFFT-avx2 | fourstep | 0.707 | scatter faster, contiguous faster |
| complex | 8388608 | resident | OTFFT-avx2 | fourstep | 0.687 | scatter faster, contiguous faster |
| complex | 16777216 | fresh | OTFFT-avx2 | fourstep | 0.610 | scatter faster, contiguous faster |
| complex | 16777216 | resident | OTFFT-avx2 | fourstep | 0.588 | scatter faster, contiguous faster |
| dct | 4194304 | fresh | OTFFT-avx2 | fourstep | 0.998 | scatter same, contiguous same |
| dct | 4194304 | resident | OTFFT-avx2 | fourstep | 1.000 | scatter same, contiguous same |
| dct | 8388608 | fresh | OTFFT-avx2 | fourstep | 1.001 | scatter same, contiguous same |
| dct | 8388608 | resident | OTFFT-avx2 | fourstep | 1.002 | scatter same, contiguous same |
| dct | 16777216 | fresh | OTFFT-avx2 | fourstep | 0.708 | scatter faster, contiguous faster |
| dct | 16777216 | resident | OTFFT-avx2 | fourstep | 0.700 | scatter faster, contiguous faster |
| real | 4194304 | fresh | OTFFT-avx2 | fourstep | 1.001 | scatter same, contiguous same |
| real | 4194304 | resident | OTFFT-avx2 | fourstep | 0.999 | scatter same, contiguous same |
| real | 8388608 | fresh | OTFFT-avx2 | fourstep | 1.001 | scatter same, contiguous same |
| real | 8388608 | resident | OTFFT-avx2 | fourstep | 0.998 | scatter same, contiguous same |
| real | 16777216 | fresh | OTFFT-avx2 | fourstep | 0.669 | scatter faster, contiguous faster |
| real | 16777216 | resident | OTFFT-avx2 | fourstep | 0.652 | scatter faster, contiguous faster |

