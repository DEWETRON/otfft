import csv,sys,statistics as st
def load(p):
    d={}
    for r in csv.DictReader(open(p)):
        if r['status']=='ok' and r['library'].startswith('OTFFT'): d[(r['kind'],int(r['n']),r['input'])]=float(r['median_ns'])
    return d
base=[load(f) for f in sys.argv[1].split(',')]; new=[load(f) for f in sys.argv[2].split(',')]
for k in sorted(base[0]):
    b=st.median([x[k] for x in base if k in x]); n=st.median([x[k] for x in new if k in x])
    print(f"{k[0]:5} {k[1]:>9} {k[2]:9} base {b/1e3:10.1f}us new {n/1e3:10.1f}us new/base {n/b:.3f}  [{' '.join(f'{x[k]/1e3:.0f}' for x in base)} | {' '.join(f'{x[k]/1e3:.0f}' for x in new)}]")
