import csv,statistics as st
L='OTFFT-avx2'
def load(v):
    d={}
    for r in (1,2):
        for x in csv.DictReader(open(f'ab_{v}_{r}.csv')):
            if x['library']==L: d.setdefault((x['kind'],int(x['n']),x['input']),[]).append(float(x['median_ns']))
    return d
f={}
for x in csv.DictReader(open('fftw.csv')):
    if x['library']=='FFTW-measure': f[(int(x['n']),x['input'])]=float(x['median_ns'])
b,n=load('base'),load('d43')
for k in sorted(b):
    bb,nn=st.median(b[k]),st.median(n[k])
    fr=f"  vs FFTW {bb/f[(k[1],k[2])]:.2f} -> {nn/f[(k[1],k[2])]:.2f}" if k[0]=='complex' and (k[1],k[2]) in f else ''
    print(f"{k[0]:7} {k[1]:>9} {k[2]:9} {bb/1e3:9.0f} -> {nn/1e3:9.0f} us  new/base {nn/bb:.3f}  rounds {' '.join(f'{x/y:.2f}' for x,y in zip(n[k],b[k]))}{fr}")
