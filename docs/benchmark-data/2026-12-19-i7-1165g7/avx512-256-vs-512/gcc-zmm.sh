#!/bin/bash
# Compile the radix-16 kernels of master's AVX-512 backend with GCC and the repository's flags
# (CMakeLists.txt, AVX512_FLAGS for GNU), then count ZMM instructions per kernel namespace.
set -e
src=/tmp/otfft-gcc-src
rm -rf "$src" && mkdir -p "$src/gen"
git -C /mnt/c/Development/otfft archive HEAD | tar -x -C "$src"
printf '#pragma once\n#define OTFFT_WITH_SSE2\n#define OTFFT_WITH_AVX\n#define OTFFT_WITH_AVX2\n#define OTFFT_WITH_AVX512\n' > "$src/gen/otfft_config.h"
flags="-O3 -DNDEBUG -std=c++11 -frounding-math -fno-finite-math-only -fsignaling-nans -fpermissive -fopenmp \
 -mavx2 -mfma -mavx512f -mavx512dq -mavx512vl -mprefer-vector-width=256 -DUSE_AVX512 -DOTFFT_NAMESPACE=OTFFT_AVX512"
echo "commit $(git -C /mnt/c/Development/otfft rev-parse --short HEAD), $(g++ --version | head -1)"
for f in otfft_algo_dit16 otfft_algo_dif8; do
  g++ $flags -I"$src/gen" -I"$src/inc" -I"$src/src" -c "$src/src/$f.cpp" -o /tmp/$f.o
  objdump -d --no-show-raw-insn -C /tmp/$f.o > /tmp/$f.dis
  echo "$f.cpp: zmm lines $(grep -c zmm /tmp/$f.dis), ymm lines $(grep -c ymm /tmp/$f.dis)"
  awk '/^[0-9a-f]+ <.*>:$/ { fn = $0 }
       /zmm/ { if (match(fn, /OTFFT_AVX512::OTFFT_[A-Za-z0-9]+/)) k = substr(fn, RSTART + 14, RLENGTH - 14); else k = "other"; c[k]++ }
       END { for (k in c) print "   ", c[k], k }' /tmp/$f.dis | sort -k1 -rn | head -5
done
