#!/usr/bin/env python3
"""Load an otfft_c library as a program in another language would, and run one threaded transform with it.

usage: loadtest.py LIBRARY [BACKEND]   BACKEND: the name AUTO must choose, for example neon

On macOS it also checks that the OpenMP runtime in use is the one next to the library (decision D84).
"""
import ctypes
import os
import sys

path = os.path.abspath(sys.argv[1])
if os.name == "nt":
    os.add_dll_directory(os.path.dirname(path))
lib = ctypes.CDLL(path)
lib.otfft_c_alloc.restype = ctypes.POINTER(ctypes.c_double)
lib.otfft_c_alloc.argtypes = [ctypes.c_size_t]
lib.otfft_c_free.argtypes = [ctypes.POINTER(ctypes.c_double)]
lib.otfft_c_complex_create.restype = ctypes.c_void_p
lib.otfft_c_complex_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
lib.otfft_c_backend_name.restype = ctypes.c_char_p
for name in ("otfft_c_complex_fwd0", "otfft_c_complex_invn"):
    getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
lib.otfft_c_complex_isa.argtypes = lib.otfft_c_complex_destroy.argtypes = [ctypes.c_void_p]

N = 1 << 18  # long enough for OpenMP threads
status = ctypes.c_int(-1)
plan = lib.otfft_c_complex_create(N, 0, ctypes.byref(status))
assert plan and status.value == 0, status.value
backend = lib.otfft_c_backend_name(lib.otfft_c_complex_isa(plan)).decode("ascii")
if len(sys.argv) > 2:
    assert backend.lower() == sys.argv[2], backend
data = lib.otfft_c_alloc(2 * N)
for i in range(2 * N):
    data[i] = 0.0
data[2] = 1.0  # a pulse at 1: bin k is exp(-2 pi i k / N)
assert lib.otfft_c_complex_fwd0(plan, data) == 0
k = N // 4
assert abs(data[0] - 1) < 1e-12 and abs(data[2 * k]) < 1e-12 and abs(data[2 * k + 1] + 1) < 1e-12
assert lib.otfft_c_complex_invn(plan, data) == 0
assert abs(data[2] - 1) < 1e-12 and abs(data[0]) < 1e-12
lib.otfft_c_free(data)
lib.otfft_c_complex_destroy(plan)

if sys.platform == "darwin":
    dyld = ctypes.CDLL(None)
    dyld._dyld_get_image_name.restype = ctypes.c_char_p
    images = [dyld._dyld_get_image_name(i).decode() for i in range(dyld._dyld_image_count())]
    omp = [os.path.realpath(n) for n in images if os.path.basename(n) == "libomp.dylib"]
    assert omp == [os.path.join(os.path.dirname(os.path.realpath(path)), "libomp.dylib")], omp
print(f"load test: ok, backend {backend}")
