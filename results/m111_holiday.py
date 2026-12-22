"""Dec 22: gains split into days with people and empty workdays (holidays), % of the scenario's whole window. The day after a holiday is shown apart: it repays what the holiday saved."""
import glob,os,numpy as np
def split(fa,fb,first=None):
    A,B=np.load(fa),np.load(fb); N=min(len(A['reward']),len(B['reward'])); a,b=A['reward'][:N].astype(float),B['reward'][:N].astype(float); t=np.arange(N)
    day=(t+73+60)//288; u=-b.sum(); o=[0,0,0]; prev=False
    for k in range(day.max()+1):
        m=day==k
        if k%7 in(0,6): prev=False if k%7==6 else prev; o[0]+=(a-b)[m].sum(); continue
        noon=m&(B['local_hour'][:N]>12)
        if not noon.any(): o[0]+=(a-b)[m].sum(); continue
        e=B['occupancy'][:N][m].max()==0; o[1 if e else 2 if prev else 0]+=(a-b)[m].sum(); prev=e
    return u,o
def rep(name,pairs):
    T=0;S=np.zeros(3);g=[]
    for n,fa,fb in pairs:
        u,o=split(fa,fb); T+=u;S+=o;g.append((o[0]+o[2])/u*100)
        if o[1] or name.startswith('cmild'): print(f'   {n:34s} normal {100*o[0]/u:+.2f}  empty day {100*o[1]/u:+.2f}  day after {100*o[2]/u:+.2f}')
    print(f'{name:24s} plain: normal {100*S[0]/T:+.2f}  empty {100*S[1]/T:+.2f}  after {100*S[2]/T:+.2f}  total {100*S.sum()/T:+.2f} | without the empty days better/worse {sum(x>.02 for x in g)}/{sum(x<-.02 for x in g)}')
def run(r,v,b): return [(os.path.basename(f)[9:-4],f.replace('@'+b,'@'+v),f) for f in sorted(glob.glob(f'results/{r}/WarmupHBD@{b}/*.npz')) if os.path.exists(f.replace('@'+b,'@'+v))]
rep('cmild tune',run('m105_cold','cmild','base'))
for r in('m105_cold','m106_val','m106_test'): rep('p23 '+r,run(r,'obsH','base'))
rep('p23 kit 30 d (3 cold)',[(os.path.basename(f)[9:-4],f,'results/m103_d10/WarmupHBD@d10/'+os.path.basename(f)) for f in sorted(glob.glob('results/m108_kit/WarmupHBD@obsH/*.npz'))])
