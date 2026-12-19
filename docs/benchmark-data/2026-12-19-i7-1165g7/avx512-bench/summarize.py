"""AVX-512 against AVX2: ratio inside each round (same conditions), then the median over rounds.
Only OTFFT rows (otfft_bench also runs PocketFFT as its reference), one table per input mode."""
import csv, glob, re, sys, statistics as st, collections

def load(prefix):
    d = collections.defaultdict(dict)          # (input, kind, n) -> {(lib, round): us}
    for f in glob.glob(prefix + "-*.csv"):
        rnd = int(re.search(r"-r(\d+)\.csv$", f).group(1))
        for r in csv.DictReader(open(f)):
            if r["status"] == "ok" and r["library"] in ("OTFFT-avx2", "OTFFT-avx512"):
                d[(r.get("input", "-"), r["kind"], int(r["n"]))][(r["library"][6:], rnd)] = float(r["median_ns"]) / 1000
    return d

for label, prefix in (("1 thread", "t1"), ("4 threads", "t4")):
    d = load(prefix)
    for inp in sorted({i for (i, _, _) in d}):
        print(f"== {label}, input {inp}: ratio = AVX-512 / AVX2 time in the same round, <1 means AVX-512 faster")
        print(f"{'kind':8}{'N':>9} {'avx2 us':>10} {'avx512 us':>10} {'ratio':>6} {'min':>5} {'max':>5}  rounds<1")
        meds = []
        for (i, k, n) in sorted(d):
            if i != inp: continue
            v = d[(i, k, n)]
            rounds = sorted({r for (_, r) in v})
            rat = [v[("avx512", r)] / v[("avx2", r)] for r in rounds if ("avx2", r) in v and ("avx512", r) in v]
            if not rat: continue
            a = st.median(v[("avx2", r)] for r in rounds if ("avx2", r) in v)
            b = st.median(v[("avx512", r)] for r in rounds if ("avx512", r) in v)
            m = st.median(rat); meds.append(m)
            print(f"{k:8}{n:>9} {a:10.1f} {b:10.1f} {m:6.2f} {min(rat):5.2f} {max(rat):5.2f}  {sum(x < 1 for x in rat)}/{len(rat)}")
        print(f"median of the case ratios {st.median(meds):.2f}, range {min(meds):.2f}-{max(meds):.2f}; "
              f"<0.98 in {sum(x < 0.98 for x in meds)}, >1.02 in {sum(x > 1.02 for x in meds)} of {len(meds)}\n")
