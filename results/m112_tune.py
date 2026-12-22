"""Dec 22: joint CMA-ES of the deep-cold constants, starting from p23, with every current layer in place. Tune split only.

Objective: mean over 8 deep-cold weeks (Sunday to Thursday 19:00) of the % change of the loss against p23, each clipped to +-4%, holidays and the
day after left out. Every rollout is stored, so a stopped run resumes where it was.   python results/m112_tune.py --hours 3 --workers 10"""
import argparse,copy,hashlib,json,multiprocessing as mp,os,time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ.setdefault(v,"1")
from pathlib import Path
import numpy as np
from sbx import paths
from sbx.evaluate import run_job
O=Path('results/m112_tune').resolve(); C='sbx.analytical.controller.hbd_warmup:WarmupHBD@'
SC=['building_1001/fairbanks_0108','building_1006/fairbanks_0108','building_1066/fairbanks_0108','building_1070/fairbanks_0108',
    'building_1031/fairbanks_0115','building_1047/fairbanks_0115','building_1061/fairbanks_0115','building_1018/fairbanks_0122']
# name: (low, high, log)
P={'ZONE_J_PER_M2K':(2000,6000,1),'MASS_W_PER_M2K':(3,20,1),'MASS_RATE':(.01,.15,1),'DISTURBANCE_RATE':(.4,1.,0),'GAIN_RATE':(1e-4,.05,1),
   'MARGIN_SIGMA':(0,4,0),'COMFORT_W_PER_K':(1e4,1e5,1),'LEAD_HOURS_PER_K':(.03,.25,1)}
BASE=json.loads(Path('results/m105_cold/params/obsH.json').read_text())['params']
def enc(c): return np.array([(np.log(c[k]/a)/np.log(b/a)) if g else (c[k]-a)/(b-a) for k,(a,b,g) in P.items()])
def dec(x): return {k:float(a*(b/a)**u if g else a+u*(b-a)) for u,(k,(a,b,g)) in zip(np.clip(x,0,1),P.items())}
def spec(c):
    p=copy.deepcopy(BASE); p['cold'].update(c); t=json.dumps({'params':p},sort_keys=True); h='base' if not c else hashlib.sha1(t.encode()).hexdigest()[:10]
    f=O/'params'/f'{h}.json'; f.parent.mkdir(parents=True,exist_ok=True); f.write_text(t); return h
def keep(z):
    N=len(z['reward']); day=(np.arange(N)+133)//288; m=np.ones(N,bool); prev=False
    for k in range(1,6):
        d=day==k; e=bool(d.any()) and z['occupancy'][d].max()==0
        if e or prev: m&=~d
        prev=e
    return m
def job(a): return run_job(*a)   # with mp.Pool: ProcessPoolExecutor(max_tasks_per_child) hangs on Python 3.12
def restore(pop):
    """The optimizer is deterministic for its seed: replay the log, checking that every generation asks for the same candidates."""
    import cma
    es=cma.CMAEvolutionStrategy(enc(BASE['cold']),.1,{'popsize':pop,'bounds':[0,1],'seed':12,'verbose':-9}); f=O/'log.jsonl'
    R=[json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
    for i in range(0,len(R),pop):
        X=es.ask(); assert [spec(dec(x)) for x in X]==[r['h'] for r in R[i:i+pop]],'log does not match the optimizer'
        es.tell(X,[r['loss'] for r in R[i:i+pop]])
    return es
def main():
    a=argparse.ArgumentParser(); a.add_argument('--hours',type=float,default=3); a.add_argument('--workers',type=int,default=10); a.add_argument('--pop',type=int,default=10); a=a.parse_args()
    t0=time.time(); es=restore(a.pop)
    pool=mp.get_context('spawn').Pool(a.workers,maxtasksperchild=6)
    def run(hs):
        J=[(h,s) for h in hs for s in SC if not (O/h/(s.replace('/','__')+'.npz')).exists()]
        for h in hs: (O/h).mkdir(exist_ok=True)
        F=[(str((Path('data/scenarios')/s).resolve()),C+str(O/'params'/f'{h}.json'),1308,str(O/h/(s.replace('/','__')+'.json')),str(paths.KIT)) for h,s in J]
        for r in pool.imap_unordered(job,F):
            if 'error' in r: print(r['error'],flush=True)
    def loss(h):
        g=[]
        for s in SC:
            n=s.replace('/','__')+'.npz'; b=np.load(O/'base'/n); m=keep(b)
            if not (O/h/n).exists(): return 10.,[]
            u=-b['reward'][m].astype(float).sum(); g.append(100*(-np.load(O/h/n)['reward'][m].astype(float).sum()/u-1))
        return float(np.mean(np.clip(g,-4,4))),g
    spec({}); run(['base'])
    while time.time()-t0<a.hours*3600:
        t=time.time(); X=es.ask(); H=[spec(dec(x)) for x in X]; run(H); L=[loss(h) for h in H]; es.tell(X,[l[0] for l in L])
        i=int(np.argmin([l[0] for l in L])); (O/'mean.json').write_text(json.dumps(dec(es.mean)))
        with open(O/'log.jsonl','a') as f:
            for h,x,l in zip(H,X,L): f.write(json.dumps({'gen':es.countiter,'h':h,'loss':l[0],'g':l[1],'c':dec(x)})+'\n')
        print(f"gen {es.countiter:2d} median gain {-np.median([l[0] for l in L]):+.2f}% best {-L[i][0]:+.2f}% ({H[i]}) sigma {es.sigma:.3f} {(time.time()-t)/60:.1f} min | mean "+' '.join(f'{k[:9]}={v:.4g}' for k,v in dec(es.mean).items()),flush=True)
        if (O/'STOP').exists(): break
if __name__=='__main__': main()
