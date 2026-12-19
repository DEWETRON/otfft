@echo off
rem AVX-512 against AVX2 on the i7-1165G7, same cases as the Ryzen 9 9950X run of 2026-11-26.
rem One thread pinned to logical CPU 2 (affinity mask 4), 3 rounds, the two backends one after the other.
rem Then 4 threads (all cores), complex powers of two from 65,536, not pinned, 3 rounds.
setlocal
set BENCH=C:\Development\otfft\build-avx512\Release\otfft_bench.exe
cd /d "%~dp0"
for %%R in (1 2 3) do (
  for %%L in (OTFFT-avx2 OTFFT-avx512) do (
    echo %TIME% t1 %%L r%%R
    start "" /affinity 4 /wait /b "%BENCH%" --kinds complex,real,dct --sizes pow2,smooth,prime --lib %%L --threads 1 --csv t1-%%L-r%%R.csv 2> t1-%%L-r%%R.log
  )
)
for %%R in (1 2 3) do (
  for %%L in (OTFFT-avx2 OTFFT-avx512) do (
    echo %TIME% t4 %%L r%%R
    "%BENCH%" --kinds complex --sizes pow2 --min-n 65536 --lib %%L --threads 4 --csv t4-%%L-r%%R.csv 2> t4-%%L-r%%R.log
  )
)
echo %TIME% done
