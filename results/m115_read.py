"""New empty-day rule against p23, day by day: false alarms avoided, empty days, everything else."""
import glob,numpy as np
from pathlib import Path
KT=1624.0; tot={}
def pair(f):
    n=Path(f).name
    if '/kit/' in f: return f'results/m108_kit/WarmupHBD@obsH/{n}' if any(k in n for k in('__fairbanks_1.','__fairbanks_2.','__fairbanks_8.')) else f'results/m103_d10/WarmupHBD@d10/{n}'
    return f.replace('@em6','@obsH')
for grp in('kit','seed202','seed303'):
    X=Y=0; S=np.zeros(3); g=[]
    for f in sorted(glob.glob(f'results/m115_empty/{grp}/WarmupHBD@em6/*.npz')):
        if not Path(pair(f)).exists(): continue
        b,z=np.load(pair(f)),np.load(f); u,v=-b['reward'].astype(float),-z['reward'].astype(float); X+=u.sum(); Y+=v.sum(); day=(np.arange(8640)+72)//288; q=np.zeros(3)
        for d in range(1,31):
            m=day==d; o=b['occupancy'][m]; h=b['local_hour'][m]; i=int(np.argmax(h>=6-1e-6)); k=1 if o.max()==0 else 0 if o[i:i+3].max()==0 else 2; q[k]+=(u-v)[m].sum()
        S+=q; g.append((Path(f).stem[15:],100*(1-v.sum()/u.sum()),100*q/u.sum()))
    if X:
        print(f"{grp}: plain {100*(1-Y/X):+.2f}%, better/worse {sum(x[1]>.02 for x in g)}/{sum(x[1]<-.02 for x in g)}; from late-first-arrival days {100*S[0]/X:+.2f}, empty days {100*S[1]/X:+.2f}, all other {100*S[2]/X:+.2f}"+(f"; on the whole kit {100*(X-Y)/KT:+.3f}%" if grp=='kit' else ''))
        for n,a,q in g: print(f"    {n:16s} {a:+.2f}%  ({q[0]:+.2f} {q[1]:+.2f} {q[2]:+.2f})")
