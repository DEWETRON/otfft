#!/bin/bash
# Weak (shared between object files, COMDAT) functions in GCC's AVX-512 objects that use ZMM or any EVEX instruction.
for f in otfft_algo_dit16 otfft_algo_dif8; do
  weak=$(nm -C --defined-only /tmp/$f.o | awk '$2 ~ /^[WVu]$/ { $1 = ""; $2 = ""; sub(/^  /, ""); print }' | sort -u)
  echo "$f.o: $(echo "$weak" | grep -c .) weak symbols, $(echo "$weak" | grep -vc 'OTFFT_AVX512::') outside OTFFT_AVX512"
  objdump -d -C /tmp/$f.o | awk -v list="$(echo "$weak" | grep -v 'OTFFT_AVX512::')" '
    BEGIN { n = split(list, a, "\n"); for (i = 1; i <= n; i++) w[a[i]] = 1 }
    /^[0-9a-f]+ <.*>:$/ { fn = substr($0, index($0, "<") + 1); sub(/>:$/, "", fn); shared = (fn in w) }
    shared && (/zmm/ || /\t62 / || /:\t62/) { bad[fn]++ }
    END { c = 0; for (k in bad) { c++; if (c <= 5) print "   EVEX/ZMM in shared:", k } ; print "   shared functions with EVEX or ZMM:", c }'
done
