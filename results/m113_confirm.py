"""Dec 22: does the tuned deep-cold set beat p23 on buildings the tuning never saw?   python results/m113_confirm.py <params.json> --workers 14
Pass mark, fixed before any tuning result was seen: normal days (no holiday, no day after) at least +0.3% plain over val + test together, not negative in
either, and no scenario worse than -1.5%. Only then the 30-day kit (--kit), where the overall plain gain must be positive."""
import argparse,json,multiprocessing as mp,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,'results')
import m112_tune as T
from sbx import paths
from sbx.evaluate import run_job
VAL=['building_1063/fairbanks_1119','building_1026/fairbanks_1119','building_1035/fairbanks_1119','building_1050/fairbanks_1119','building_1004/fairbanks_0129','building_1009/fairbanks_0129']
TEST=[f'building_{b}/fairbanks_{w}' for b,w in((1055,'0205'),(1012,'0205'),(1027,'0205'),(1040,'0205'),(1040,'1126'),(1005,'1126'),(1055,'1126'),(1065,'1126'))]
KIT=['building_train_1/fairbanks_1','building_train_2/fairbanks_2','building_train_8/fairbanks_8']
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('params',type=Path); a.add_argument('--workers',type=int,default=14); a.add_argument('--kit',action='store_true'); a=a.parse_args()
    O=Path('results/m113_confirm').resolve()/a.params.stem; O.mkdir(parents=True,exist_ok=True); n=lambda s:s.replace('/','__')
    sets={'kit':KIT} if a.kit else {'val':VAL,'test':TEST}; steps=8640 if a.kit else 1308
    root=lambda s:(paths.TRAINING_SCENARIOS if 'train' in s else Path('data/scenarios'))/s
    J=[s for q in sets.values() for s in q if not (O/(n(s)+'.npz')).exists()]
    with mp.get_context('spawn').Pool(min(a.workers,max(len(J),1)),maxtasksperchild=6) as p:
        for r in p.imap_unordered(T.job,[(str(root(s).resolve()),T.C+str(a.params.resolve()),steps,str(O/(n(s)+'.json')),str(paths.KIT)) for s in J]):
            if 'error' in r: print(r['error'])
    X=Y=0; W=[]
    for k,q in sets.items():
        x=y=ax=ay=0; g=[]
        for s in q:
            b=np.load({'val':'results/m106_val','test':'results/m106_test','kit':'results/m108_kit'}[k]+'/WarmupHBD@obsH/'+n(s)+'.npz'); c=np.load(O/(n(s)+'.npz')); assert len(b['reward'])==len(c['reward'])==steps
            m=np.ones(steps,bool) if a.kit else T.keep(b); u,v=(-z['reward'].astype(float) for z in(b,c)); x+=u[m].sum(); y+=v[m].sum(); ax+=u.sum(); ay+=v.sum(); g.append(100*(1-v[m].sum()/u[m].sum()))
        X+=x; Y+=y; W+=g; print(f"{k}: plain {100*(1-y/x):+.2f}% (all days {100*(1-ay/ax):+.2f}) better/worse {sum(i>.02 for i in g)}/{sum(i<-.02 for i in g)} | "+' '.join(f'{s.split("_",1)[1]}:{i:+.2f}' for s,i in zip(q,g)))
    if not a.kit: print(f"together {100*(1-Y/X):+.2f}%, worst {min(W):+.2f}%")
