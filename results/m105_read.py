"""python results/m105_read.py <run dir> [base]: gain of every variant over the base, plain and per scenario, with the comfort part."""
import glob,os,sys,numpy as np
R=sys.argv[1]; b=sys.argv[2] if len(sys.argv)>2 else 'base'
def load(v): return {os.path.basename(f)[9:-4]:np.load(f) for f in glob.glob(f'{R}/WarmupHBD@{v}/*.npz')}
B=load(b)
for d in sorted(glob.glob(f'{R}/WarmupHBD@*')):
    v=d.split('@')[1]
    if v==b: continue
    A=load(v); K=sorted(set(A)&set(B))
    if not K: continue
    x=np.array([-B[k]['reward'].astype(float).sum() for k in K]); y=np.array([-A[k]['reward'].astype(float).sum() for k in K])
    c=np.array([(A[k]['comfort'].astype(float).sum()-B[k]['comfort'].astype(float).sum()) for k in K]); g=100*(1-y/x)
    print(f"{v:8s} n={len(K):2d} plain {100*(1-y.sum()/x.sum()):+.2f}% (comfort {100*c.sum()/x.sum():+.2f}) mean {g.mean():+.2f} better/worse {(g>.02).sum()}/{(g<-.02).sum()} | "+' '.join(f'{k.split("__")[0]}:{q:+.2f}' for k,q in zip(K,g)))
