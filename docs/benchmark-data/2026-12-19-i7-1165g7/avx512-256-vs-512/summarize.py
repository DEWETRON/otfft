"""256-bit against 512-bit AVX-512 build (MSVC /arch:AVX512 with /vlen=256 and the emulated 512-bit helpers) and both against AVX2.
Ratios are taken within one round (same conditions), then the median over the rounds.
Only OTFFT rows count (otfft_bench also times PocketFFT, its reference); the variant comes from the
file name (t1-<variant>-r<round>.csv), because both AVX-512 builds report the library OTFFT-avx512."""
import csv, glob, re, statistics as st, collections

PAIRS = (("ymm256", "zmm512"), ("zmm512", "avx2"), ("ymm256", "avx2"))

def load(prefix):
    d = collections.defaultdict(dict)          # (input, kind, n) -> {(variant, round): us}
    for f in glob.glob(prefix + "-*.csv"):
        m = re.search(prefix + r"-(\w+?)-r(\d+)\.csv$", f)
        variant, rnd = m.group(1), int(m.group(2))
        for r in csv.DictReader(open(f)):
            if r["status"] == "ok" and r["library"].startswith("OTFFT-"):
                d[(r["input"], r["kind"], int(r["n"]))][(variant, rnd)] = float(r["median_ns"]) / 1000
    return d

def ratios(v, a, b):
    rounds = sorted({r for (_, r) in v})
    return [v[(a, r)] / v[(b, r)] for r in rounds if (a, r) in v and (b, r) in v]

for label, prefix in (("1 thread", "t1"), ("4 threads", "t4")):
    d = load(prefix)
    for inp in sorted({i for (i, _, _) in d}):
        print(f"== {label}, input {inp}: time ratios within a round, median over rounds (<1: the first is faster)")
        print(f"{'kind':8}{'N':>9} {'avx2 us':>9} {'512 us':>9} {'256 us':>9}  {'256/512':>7} {'[min-max]':>11} "
              f"{'512/avx2':>8} {'256/avx2':>8}")
        meds = {p: [] for p in PAIRS}
        for (i, k, n) in sorted(d):
            if i != inp: continue
            v = d[(i, k, n)]
            t = {x: st.median([v[(y, r)] for (y, r) in v if y == x]) for x in ("avx2", "zmm512", "ymm256")
                 if any(y == x for (y, _) in v)}
            rs = {p: ratios(v, *p) for p in PAIRS}
            if not all(rs.values()): continue
            for p in PAIRS: meds[p].append(st.median(rs[p]))
            r0 = rs[PAIRS[0]]
            print(f"{k:8}{n:>9} {t['avx2']:9.1f} {t['zmm512']:9.1f} {t['ymm256']:9.1f}  {st.median(r0):7.2f} "
                  f"[{min(r0):.2f}-{max(r0):.2f}] {st.median(rs[PAIRS[1]]):8.2f} {st.median(rs[PAIRS[2]]):8.2f}")
        for p in PAIRS:
            m = meds[p]
            print(f"{p[0]}/{p[1]}: median of the case ratios {st.median(m):.2f}, range {min(m):.2f}-{max(m):.2f}; "
                  f"<0.98 in {sum(x < 0.98 for x in m)}, >1.02 in {sum(x > 1.02 for x in m)} of {len(m)}")
        print()
