import subprocess, statistics, sys, csv
lens = [8, 64, 256, 1000, 1024, 4096, 10080, 16384, 65536, 262144, 1048576]
rows = []
for th in (1, 12):
    for kind in ('i', 'e'):
        for n in lens:
            t = {'master': [], 'new': []}
            for r in range(10):
                for v in (('master', 'new') if r % 2 == 0 else ('new', 'master')):
                    cmd = ['./p2-' + v, kind, str(n), '0.2', str(th)]
                    if th == 1: cmd = ['taskset', '-c', '4'] + cmd
                    out = subprocess.run(cmd, capture_output=True, text=True, env={'LC_ALL': 'C'}).stdout.split()
                    t[v].append(float(out[2]))
            ratios = sorted(b / a for a, b in zip(t['master'], t['new']))
            mm, mn = statistics.median(t['master']), statistics.median(t['new'])
            rows.append((th, kind, n, mm, mn, mn / mm, ratios[1], ratios[-2]))
            print(f"t{th:<2} {'real' if kind=='i' else 'dct '} {n:>8} master {mm:10.4f} new {mn:10.4f} ratio {mn/mm:.3f}  (pairs 2nd-9th {ratios[1]:.3f}-{ratios[-2]:.3f})", flush=True)
with open('ab-inv.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['threads', 'kind', 'n', 'master_us', 'new_us', 'ratio_median', 'ratio_lo', 'ratio_hi']); w.writerows(rows)
