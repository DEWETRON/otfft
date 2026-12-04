import csv,statistics as st,glob,sys
pre=sys.argv[1]; new=sys.argv[2]; ts=sys.argv[3].split(',')
def load(v,t):
    d={}
    for f in sorted(glob.glob(f'{pre}_{v}_t{t}_*.csv')):
        for x in csv.DictReader(open(f)):
            if x['library']=='OTFFT-avx2' and x['status']=='ok': d.setdefault((x['kind'],int(x['n']),x['input']),[]).append(float(x['median_ns']))
    return d
for t in ts:
    b,n=load('base',t),load(new,t)
    print('threads',t)
    for k in sorted(b):
        if k not in n: continue
        r=st.median(n[k])/st.median(b[k]); per=' '.join(f'{x/y:.2f}' for x,y in zip(n[k],b[k]))
        flag=' <<' if r>1.03 else (' **' if r<0.95 else '')
        print(f"  {k[0]:4} {k[1]:>9} {k[2]:8} {st.median(b[k])/1e3:9.1f} -> {st.median(n[k])/1e3:9.1f} us {r:.3f} [{per}]{flag}")
