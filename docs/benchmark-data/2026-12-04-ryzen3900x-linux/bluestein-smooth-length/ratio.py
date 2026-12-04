import csv,sys
a,b=sys.argv[1],sys.argv[2]
def load(p):
    d={}
    for r in csv.DictReader(open(p)):
        if r['status']=='ok' and (r['library'].startswith('OTFFT') or r['library'].startswith('FFTW')): d[(r['kind'],int(r['n']),r['input'])]=float(r['median_ns'])
    return d
A,Bd=load(a),load(b)
for k in sorted(A):
    if k in Bd: print(f"{k[0]:8} {k[1]:>9} {k[2]:9} otfft {A[k]/1e3:10.1f}us fftw {Bd[k]/1e3:10.1f}us ratio {A[k]/Bd[k]:.2f}")
