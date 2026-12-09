#!/usr/bin/env python3
"""Compare otfft_bench variants over many fresh processes (D55).

usage: ab.py --variant NAME=COMMAND --variant NAME=COMMAND [...] --out DIR
             [--processes K] [--states none,scatter,contiguous,fragment] [--layout-gib G]
             [--pin CPU] [--max-load L] [--seed S] [--resume] [--dry-run]
             -- OTFFT_BENCH_ARGUMENTS...
       ab.py --summarize DIR [--library NAME] [--gain G] [--loss L]

Some timings move by up to 3x from one process to the next, though the binary and the
machine state are the same: the physical pages a process gets decide which L2 cache sets
its strided accesses use (D53). One process per variant cannot tell two variants apart
there. This script runs every variant in K processes of its own, in every page-layout
state, and compares the distributions.

A variant is a name and a command: the otfft_bench binary and options of its own, for
example "base=build-a/otfft_bench" or "tuned=build/otfft_bench --tuning t.txt". The first
variant is the baseline. The arguments after "--" go to every variant (kinds, sizes,
library, threads, input). The script adds --csv and the layout option of the state:

  none        nothing: the pages the machine gives
  scatter     --scatter G     a random half of G GiB of pages given back (D53)
  contiguous  --contiguous    the small free blocks used up first (D51)
  fragment    --fragment G    every other page of G GiB given back (D51)

Order: K rounds; in each round every state once; in each state every variant once, in a
random order (fixed seed). So slow drifts of the machine hit all variants alike. With
--pin the processes run under taskset on these CPUs. With --max-load the script waits
before each process until the 1-minute load average is below L.

Output in DIR: one CSV and one log per process (STATE-VARIANT-pNN), runs.csv (the order,
times, exit codes and load), variants.txt (the names, baseline first), command.txt, summary.md and summary.csv. --resume skips the processes
whose CSV is complete. --summarize recomputes the summary from DIR.

The summary compares, per state, kind, length, input mode and library, the medians of the
per-process times (the column median_ns): the ratio variant / baseline, a 95% bootstrap
interval of that ratio (processes resampled, 2000 times, fixed seed), the chance that a
process of the variant is faster than one of the baseline, and the spread of each variant
(slowest / fastest process), and the processes per variant an interval of about
+-gain/2 would need, estimated from the spread of the log times. Verdict, with the keep rule's limits (--gain 0.05, --loss 0.03):

  faster   the interval is below 1 and the ratio at most 1 - gain
  slower   the interval is above 1 and the ratio at least 1 + loss
  same     the interval lies within (1 - gain, 1 + loss)
  unclear  anything else: more processes needed, or no difference that matters

A last table gives the geometric mean of the ratios over the states.
"""
import argparse
import csv
import math
import os
import random
import shlex
import statistics
import subprocess
import sys
import time
from collections import defaultdict

STATES = ("none", "scatter", "contiguous", "fragment")
RESERVED = ("--csv", "--scatter", "--fragment", "--contiguous")
BOOTSTRAP = 2000


def state_args(state, gib):
    if state == "scatter":
        return ["--scatter", str(gib)]
    if state == "fragment":
        return ["--fragment", str(gib)]
    if state == "contiguous":
        return ["--contiguous"]
    return []


def run_name(state, variant, process):
    return f"{state}-{variant}-p{process:02d}"


def parse_variant(text):
    name, sep, command = text.partition("=")
    if not sep or not name or not command.strip():
        raise argparse.ArgumentTypeError(f"--variant needs NAME=COMMAND, got {text!r}")
    if not name.replace("_", "").replace(".", "").isalnum():
        raise argparse.ArgumentTypeError(f"variant name {name!r}: letters, digits, '_' and '.' only")
    return name, shlex.split(command)


def load_average():
    try:
        return os.getloadavg()[0]
    except OSError:
        return float("nan")


def complete(csv_path):
    """A CSV is complete when it has a header and at least one row (otfft_bench writes it at the end)."""
    try:
        with open(csv_path, newline="") as f:
            return sum(1 for _ in f) >= 2
    except OSError:
        return False


def plan(args):
    """The list of (round, state, variant name, command) in run order."""
    rng = random.Random(args.seed)
    order = []
    for k in range(1, args.processes + 1):
        for state in args.states:
            variants = list(args.variant)
            rng.shuffle(variants)
            for name, command in variants:
                order.append((k, state, name, command))
    return order


def run(args):
    order = plan(args)
    if args.dry_run:
        for k, state, name, command in order:
            full = list(command) + args.bench_args + ["--csv", os.path.join(args.out, run_name(state, name, k) + ".csv")]
            full += state_args(state, args.layout_gib)
            print(" ".join(shlex.quote(a) for a in (["taskset", "-c", args.pin] if args.pin else []) + full))
        return 0
    os.makedirs(args.out, exist_ok=True)
    names = [name for name, _ in args.variant]
    variants_file = os.path.join(args.out, "variants.txt")
    if os.path.exists(variants_file):
        with open(variants_file) as f:
            if f.read().split() != names:
                sys.exit(f"{variants_file}: other variants or another order; use a new --out")
    with open(variants_file, "w") as f:
        f.write("\n".join(names) + "\n")
    manifest = os.path.join(args.out, "runs.csv")
    new_manifest = not os.path.exists(manifest)
    with open(os.path.join(args.out, "command.txt"), "w") as f:
        f.write(" ".join(shlex.quote(a) for a in sys.argv) + "\n")
    durations = []
    with open(manifest, "a", newline="") as mf:
        writer = csv.writer(mf)
        if new_manifest:
            writer.writerow(["index", "round", "state", "variant", "start", "seconds", "exit", "load_before"])
        for index, (k, state, name, command) in enumerate(order, 1):
            base = os.path.join(args.out, run_name(state, name, k))
            csv_path, log_path = base + ".csv", base + ".log"
            if args.resume and complete(csv_path):
                continue
            full = list(command) + args.bench_args + ["--csv", csv_path] + state_args(state, args.layout_gib)
            if args.pin:
                full = ["taskset", "-c", args.pin] + full
            if args.max_load > 0:
                waited = False
                while load_average() >= args.max_load:
                    if not waited:
                        print(f"# load {load_average():.2f} >= {args.max_load}: waiting", flush=True)
                        waited = True
                    time.sleep(30)
            load = load_average()
            start = time.time()
            with open(log_path, "w") as log:
                code = subprocess.call(full, stdout=log, stderr=subprocess.STDOUT)
            seconds = time.time() - start
            durations.append(seconds)
            writer.writerow([index, k, state, name, time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start)),
                             f"{seconds:.1f}", code, f"{load:.2f}"])
            mf.flush()
            left = (len(order) - index) * statistics.mean(durations)
            print(f"[{index}/{len(order)}] {state} {name} round {k}: {seconds:.0f} s, exit {code}, "
                  f"about {left / 60:.0f} min left", flush=True)
            if code != 0:
                print(f"# {log_path}: exit code {code}", file=sys.stderr)
    summarize(args.out, names, args)


# ---------------------------------------------------------------------------------------------
# summary

def read_runs(directory):
    """(state, variant, round) -> list of CSV rows, for the processes that ended with exit code 0."""
    runs = {}
    with open(os.path.join(directory, "runs.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if r["exit"] != "0":
                continue
            key = (r["state"], r["variant"], int(r["round"]))
            path = os.path.join(directory, run_name(*key) + ".csv")
            if not complete(path):
                continue
            with open(path, newline="") as g:
                runs[key] = list(csv.DictReader(g))
    return runs


def median_of_ratio(a, b):
    return statistics.median(a) / statistics.median(b)


def bootstrap(a, b, rng):
    ratios = sorted(median_of_ratio([rng.choice(a) for _ in a], [rng.choice(b) for _ in b])
                    for _ in range(BOOTSTRAP))
    return ratios[int(0.025 * BOOTSTRAP)], ratios[int(0.975 * BOOTSTRAP) - 1]


def chance_faster(a, b):
    """The chance that a process of a is faster than one of b (ties count half)."""
    wins = sum(1.0 if x < y else 0.5 if x == y else 0.0 for x in a for y in b)
    return wins / (len(a) * len(b))


def processes_needed(a, b, gain):
    """Processes per variant for a 95% interval of about +-gain/2 around the ratio, from the spread
    of the log times (the median of K values has about 1.25 times the standard error of their mean)."""
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    la, lb = [math.log(x) for x in a], [math.log(x) for x in b]
    s = math.sqrt((statistics.variance(la) * (len(la) - 1) + statistics.variance(lb) * (len(lb) - 1))
                  / (len(la) + len(lb) - 2))
    return max(2, math.ceil(2 * (1.96 * 1.2533 * s / (gain / 2)) ** 2))


def verdict(ratio, lo, hi, gain, loss):
    if hi < 1 and ratio <= 1 - gain:
        return "faster"
    if lo > 1 and ratio >= 1 + loss:
        return "slower"
    if lo > 1 - gain and hi < 1 + loss:
        return "same"
    return "unclear"


def summarize(directory, variants, args):
    runs = read_runs(directory)
    if not variants:
        # the order of the --variant options; the first is the baseline
        with open(os.path.join(directory, "variants.txt")) as f:
            variants = f.read().split()
    if len(variants) < 2:
        sys.exit("need at least two variants with results")
    states = [s for s in STATES if any(k[0] == s for k in runs)]
    # (state, kind, n, input, library) -> variant -> per-process median_ns
    times = defaultdict(lambda: defaultdict(list))
    for (state, variant, _), rows in runs.items():
        for r in rows:
            if r["status"] != "ok":
                continue
            if args.library and r["library"] != args.library:
                continue
            key = (state, r["kind"], int(r["n"]), r.get("input") or "", r["library"])
            times[key][variant].append(float(r["median_ns"]))
    base = variants[0]
    rng = random.Random(1)
    table = []
    for key in sorted(times, key=lambda k: (STATES.index(k[0]), k[1], k[2], k[3], k[4])):
        per = times[key]
        if base not in per:
            continue
        for v in variants[1:]:
            if v not in per:
                continue
            a, b = per[v], per[base]
            ratio = median_of_ratio(a, b)
            lo, hi = bootstrap(a, b, rng)
            table.append({
                "state": key[0], "kind": key[1], "n": key[2], "input": key[3], "library": key[4],
                "variant": v, "processes": f"{len(a)}/{len(b)}",
                "base_ms": statistics.median(b) / 1e6, "variant_ms": statistics.median(a) / 1e6,
                "base_spread": max(b) / min(b), "variant_spread": max(a) / min(a),
                "ratio": ratio, "ci_lo": lo, "ci_hi": hi, "p_faster": chance_faster(a, b),
                "needed": processes_needed(a, b, args.gain),
                "verdict": verdict(ratio, lo, hi, args.gain, args.loss),
            })
    write_csv(os.path.join(directory, "summary.csv"), table)
    md = markdown(table, states, base, args)
    with open(os.path.join(directory, "summary.md"), "w") as f:
        f.write(md)
    print(md)


def write_csv(path, table):
    fields = ["state", "kind", "n", "input", "library", "variant", "processes", "base_ms", "variant_ms",
              "base_spread", "variant_spread", "ratio", "ci_lo", "ci_hi", "p_faster", "needed", "verdict"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in table:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in row.items()})


def markdown(table, states, base, args):
    out = [f"Baseline: {base}. Ratio = median time of the variant / median time of the baseline, over the "
           f"processes; interval: 95% bootstrap; P(faster): chance that a process of the variant is faster "
           f"than one of the baseline; spread: slowest / fastest process; needed: processes per variant for "
           f"an interval of about +-{args.gain / 2:.3f}. Verdict limits: "
           f"{1 - args.gain:.2f} and {1 + args.loss:.2f}.", ""]
    few = [r for r in table if min(int(x) for x in r["processes"].split("/")) < 5]
    if few:
        out += ["Fewer than 5 processes on one side in some rows: the intervals there are rough.", ""]
    header = ("| kind | n | input | library | variant | processes | baseline ms (spread) | variant ms (spread) "
              "| ratio | 95% interval | P(faster) | needed | verdict |")
    rule = "|" + "---|" * 13
    for state in states:
        rows = [r for r in table if r["state"] == state]
        if not rows:
            continue
        out += [f"State: {state}", "", header, rule]
        for r in rows:
            out.append(f"| {r['kind']} | {r['n']} | {r['input']} | {r['library']} | {r['variant']} "
                       f"| {r['processes']} | {r['base_ms']:.2f} ({r['base_spread']:.2f}) "
                       f"| {r['variant_ms']:.2f} ({r['variant_spread']:.2f}) | {r['ratio']:.3f} "
                       f"| {r['ci_lo']:.3f} - {r['ci_hi']:.3f} | {r['p_faster']:.2f} | {r['needed']} | {r['verdict']} |")
        out.append("")
    if len(states) > 1:
        groups = defaultdict(list)
        for r in table:
            groups[(r["kind"], r["n"], r["input"], r["library"], r["variant"])].append(r)
        out += ["Over the states (geometric mean of the ratios; the verdicts per state)", "",
                "| kind | n | input | library | variant | geometric mean | verdicts |", "|" + "---|" * 7]
        for key in sorted(groups):
            rs = groups[key]
            gm = math.exp(sum(math.log(r["ratio"]) for r in rs) / len(rs))
            verdicts = ", ".join(f"{r['state']} {r['verdict']}" for r in rs)
            out.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {key[4]} | {gm:.3f} | {verdicts} |")
        out.append("")
    return "\n".join(out)


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--variant", action="append", type=parse_variant, default=[])
    p.add_argument("--out")
    p.add_argument("--processes", type=int, default=10)
    p.add_argument("--states", default="none")
    p.add_argument("--layout-gib", type=float, default=8.0)
    p.add_argument("--pin", default="")
    p.add_argument("--max-load", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summarize", metavar="DIR")
    p.add_argument("--library", default="", help="summarize only this library (exact name)")
    p.add_argument("--gain", type=float, default=0.05)
    p.add_argument("--loss", type=float, default=0.03)
    if "--" in argv:
        cut = argv.index("--")
        own, bench_args = argv[:cut], argv[cut + 1:]
    else:
        own, bench_args = argv, []
    args = p.parse_args(own)
    args.bench_args = bench_args
    if args.summarize:
        summarize(args.summarize, [], args)
        return 0
    if len(args.variant) < 2:
        p.error("give at least two --variant")
    if len({n for n, _ in args.variant}) != len(args.variant):
        p.error("variant names must differ")
    if not args.out:
        p.error("--out is required")
    if args.processes < 1:
        p.error("--processes must be at least 1")
    args.states = [s for s in args.states.split(",") if s]
    unknown = [s for s in args.states if s not in STATES]
    if unknown or not args.states:
        p.error(f"--states: choose from {', '.join(STATES)}")
    clash = [a for a in bench_args if a in RESERVED]
    clash += [a for _, c in args.variant for a in c if a in RESERVED]
    if clash:
        p.error(f"{', '.join(sorted(set(clash)))}: set by the script (--out, --states)")
    return run(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)
