#!/usr/bin/env python3
"""Turn otfft_bench CSV files into Markdown tables.

usage: report.py [--no-copy] bench-t1.csv [bench-t12.csv ...] > tables.md

Each table shows equivalent MFLOPS (higher is better; 5 N log2 N for complex,
2.5 N log2 N for real and DCT). The best library per row is in bold.

The column input of the CSV file says how the input was handled (D37), the same for every
library, and each mode gets tables of its own:

  fresh     the input is copied in before every run; the time includes that copy. Its own
            time is in the column copy_ns, and --no-copy takes it off every library.
  resident  the input is not written between runs (transforms in place are refilled once
            every 64 runs).

Files from older versions have no column input. In them only OTFFT's transforms in place
copied the input (the other libraries did not), and --no-copy takes that copy off OTFFT;
do not compare such a file with a newer one.
"""
import csv
import sys
from collections import defaultdict

MAIN = ["OTFFT", "FFTW-measure", "FFTW-estimate", "PocketFFT", "KissFFT"]
BACKENDS = ["OTFFT-sse2", "OTFFT-avx", "OTFFT-avx2", "OTFFT-avx512", "OTFFT"]


NO_COPY = False


# the heading of each input mode; "" is a file from before D37
MODES = {"fresh": "fresh input", "resident": "resident input", "": ""}


def modes_of(rows):
    """The input modes in the file, in the order of MODES."""
    found = {r.get("input") or "" for r in rows if r["status"] == "ok"}
    if found - {""}:
        found.discard("")
    return [m for m in MODES if m in found] or [""]


def rows_of(rows, mode):
    """The rows of one mode; rows without a mode (wrong or slow results) belong to every mode."""
    return [r for r in rows if (r.get("input") or "") in (mode, "")]


def load(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            copy = float(r.get("copy_ns") or 0)
            if NO_COPY and copy > 0 and r["status"] == "ok":
                med = float(r["median_ns"])
                if med <= copy:  # the copy is all that was measured: there is no time to report
                    r["status"] = "n/a"
                    rows.append(r)
                    continue
                r["mflops"] = str(float(r["mflops"]) * med / (med - copy))
                r["median_ns"] = str(med - copy)
            rows.append(r)
    return rows


def cell(r):
    if r is None:
        return "–"
    if r["status"] == "ok":
        return float(r["mflops"])
    if r["status"] == "invalid":
        return "wrong"
    if r["status"] == "too_slow":
        return "slow"
    return r["status"]


def fmt(v, best):
    if isinstance(v, float):
        s = f"{v:,.0f}"
        return f"**{s}**" if best is not None and v == best else s
    return v


def table(rows, kind, category, libs, caption):
    sel = [r for r in rows if r["kind"] == kind and r["category"] in category]
    if not sel:
        return ""
    by = defaultdict(dict)
    for r in sel:
        by[int(r["n"])][r["library"]] = r
    present = [l for l in libs if any(l in d for d in by.values())]
    if not present:
        return ""
    out = [f"**{caption}**", "", "| N | " + " | ".join(present) + " |",
           "| ---: | " + " | ".join("---:" for _ in present) + " |"]
    for n in sorted(by):
        vals = [cell(by[n].get(l)) for l in present]
        nums = [v for v in vals if isinstance(v, float)]
        best = max(nums) if nums else None
        out.append(f"| {n:,} | " + " | ".join(fmt(v, best) for v in vals) + " |")
    out.append("")
    return "\n".join(out)


SINGLE = ("PocketFFT", "KissFFT")


def main(paths):
    first = None
    for path in paths:
        rows = load(path)
        if not rows:
            continue
        threads = rows[0]["threads"]
        if first is None:
            first = rows
        else:
            # PocketFFT and KissFFT are single-threaded: reuse the first file's numbers
            def key(r):
                return (r["library"], r["kind"], r["n"], r.get("input") or "")

            have = {key(r) for r in rows}
            rows += [r for r in first if r["library"] in SINGLE and key(r) not in have]
        for mode in modes_of(rows):
            heading = f"{threads} thread{'s' if threads != '1' else ''}"
            if MODES[mode]:
                heading += f", {MODES[mode]}"
                if NO_COPY and mode == "fresh":
                    heading += " (copy taken off)"
            print(f"### {heading}\n")
            speed_tables(rows_of(rows, mode))
        other_tables(rows)


def speed_tables(rows):
    # OTFFT/FFTW use the requested thread count; PocketFFT/KissFFT are single-threaded
    for kind, title in (("complex", "Complex FFT"), ("real", "Real FFT (real to complex)"),
                        ("dct", "DCT-II")):
        for cats, label in ((["pow2"], "powers of two"), (["smooth"], "smooth lengths"),
                            (["prime"], "prime lengths")):
            libs = MAIN + (["OTFFT-bluestein"] if kind == "complex" and cats != ["pow2"] else [])
            t = table(rows, kind, cats, libs, f"{title}, {label}, MFLOPS")
            if t:
                print(t)
    t = table(rows, "complex", ["pow2"], BACKENDS, "OTFFT backends, complex FFT, powers of two, MFLOPS")
    if t:
        print(t)


def other_tables(rows):
    # plan time (the same in every input mode: one plan serves both)
    sel = [r for r in rows if r["kind"] == "complex" and r["category"] == "pow2"
           and r["library"] in ("OTFFT", "FFTW-measure", "FFTW-estimate", "PocketFFT", "KissFFT")]
    by = defaultdict(dict)
    for r in sel:
        by[int(r["n"])][r["library"]] = float(r["plan_us"])
    libs = [l for l in MAIN if any(l in d for d in by.values())]
    if by:
        print("**Plan creation, complex FFT, powers of two, microseconds**\n")
        print("| N | " + " | ".join(libs) + " |")
        print("| ---: | " + " | ".join("---:" for _ in libs) + " |")
        for n in sorted(by):
            print(f"| {n:,} | " + " | ".join(f"{by[n][l]:,.0f}" if l in by[n] else "–" for l in libs) + " |")
        print()
    bad = [r for r in rows_of(rows, modes_of(rows)[0]) if r["status"] == "invalid"]
    if bad:
        print("**Wrong results (not timed)**\n")
        print("| Library | Kind | N | Relative error |")
        print("| --- | --- | ---: | ---: |")
        for r in bad:
            print(f"| {r['library']} | {r['kind']} | {int(r['n']):,} | {float(r['rel_error']):.3g} |")
        print()
    scaled = {(r["library"], r["kind"]): r["scale"] for r in rows
              if r["status"] == "ok" and float(r["scale"]) != 1.0}
    for (lib, kind), sc in sorted(scaled.items()):
        print(f"Note: {lib} {kind} output is {sc} times PocketFFT's (convention only).\n")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--no-copy" in args:
        NO_COPY = True
        args.remove("--no-copy")
    if not args:
        sys.exit(__doc__)
    main(args)
