"""Dec 25: confirmation of a new normal-weather set against p23.   python results/m117_confirm.py <stage> <file of results/m117_confirm/params> ... --workers 16
Stages, in this order; only `other` may be used to choose between candidates, the rest judge one:
  other  the 10 tune buildings m116 did not use, two weeks each (4 working days)       gain > 0, 2/3 better
  deep   8 deep-cold tune weeks (m105): cooler hot water in the deep-cold set                same rule as `other`
  chill  8 cold tune weeks (24 h average about -10..6 C) with p23 runs from the stages above: one constant at a time. To choose, never to confirm
  chill2 every other cold tune week plus unused heating-season ones: the check of what `chill` picks (plain gain > 0, 2/3 better, worst > -1.5%)
  fresh  48 tune weeks no candidate was chosen on, two per building of all 24 (4 working days)   same marks as val
  val    all 56 val weeks (4 working days)                                             >= +0.3% plain, 2/3 of the changed weeks better, none worse than -1.5%
  seeds  6 kit buildings x 14 scenarios on two other occupancy draws (4 working days)   both draws positive
  kit    30 kit scenarios, 30 days                                                      positive, no scenario worse than -1.5%"""
import argparse,json,multiprocessing as mp,sys
sys.path.insert(0,'results')
from pathlib import Path
import numpy as np
import m116_mild as M
from sbx import paths
from sbx.scenarios import load_manifest,scenario_dir
R=M.R; O=R/'results/m117_confirm'; P23=R/'results/m105_cold/params/obsH.json'
def job(a):
    from sbx.evaluate import run_job
    d,spec,steps,out=a; return run_job(d,spec,steps,out,str(paths.KIT)).get('error')
def quiet(d):
    '''The 24 h outdoor average stays below 4 C all month, so R1 (which starts at 5 C) is p23 step for step and need not be run.'''
    from sbx.scenarios import regime_cold_share
    return regime_cold_share(d,threshold_c=4.,hysteresis_k=0.,tau_hours=24.)==1.
def scen(stage):
    S=load_manifest()['scenarios']
    if stage=='other':
        _,bl=M.weeks(); rng=np.random.default_rng(117); L=[]
        for b in bl[14:]:
            q=[s for s in S if s['building']==b and s['split']=='tune' and s['climate']!='deep_cold']; h=[s for s in q if s['climate']=='hot']; o=[s for s in q if s['climate']!='hot']
            for z in (h,o):
                if z: L.append(z[rng.integers(len(z))])
        return [(f"{s['building']}__{s['weather']}",s['climate'],scenario_dir(s)) for s in L]
    if stage=='deep': return [(k.replace('/','__'),k[-4:],M.R/'data/scenarios'/k) for k in ('building_1001/fairbanks_0108 building_1006/fairbanks_0108 building_1066/fairbanks_0108 building_1070/fairbanks_0108 '
        'building_1031/fairbanks_0115 building_1047/fairbanks_0115 building_1061/fairbanks_0115 building_1018/fairbanks_0122').split()]
    if stage in('chill','chill2'):
        one=[('1066','denver_0122'),('1056','denver_0108'),('1007','denver_0212'),('1073','minneapolis_0226'),('1030','minneapolis_0212'),('1043','minneapolis_0305'),('1015','denver_0326'),('1023','denver_0305')]
        if stage=='chill': L=[next(s for s in S if s['building']=='building_'+b and s['weather']==w) for b,w in one]
        else:
            W,_=M.weeks(); used={f"{s['building']}__{s['weather']}" for s in W}|{k for t in('other','fresh') for k,_,_ in scen(t)}
            L=[s for s in S if s['split']=='tune' and f"{s['building']}__{s['weather']}" not in used and (s['climate']=='cold' or (s['climate']=='mild' and s['weather'][:-5] in('denver','minneapolis','atlanta') and s['weather'][-4:-2] in('11','12','01','02','03')))]
        return [(f"{s['building']}__{s['weather']}",s['climate'],scenario_dir(s)) for s in L]
    if stage=='fresh':
        W,bl=M.weeks(); used={(s['building'],s['weather']) for s in W}|{tuple(k.split('__')) for k,_,_ in scen('other')}; rng=np.random.default_rng(118); L=[]
        for b in sorted(bl):
            q=[s for s in S if s['building']==b and s['split']=='tune' and s['climate']!='deep_cold' and (b,s['weather']) not in used]; h=[s for s in q if s['climate']=='hot']; o=[s for s in q if s['climate']!='hot']
            for z in (h,o):
                if z: L.append(z[rng.integers(len(z))])
        return [(f"{s['building']}__{s['weather']}",s['climate'],scenario_dir(s)) for s in L]
    if stage=='val': return [(f"{s['building']}__{s['weather']}",s['climate'],scenario_dir(s)) for s in S if s['split']=='val']
    root=[(q,R/f'results/seed{q}/scenarios') for q in(202,303)] if stage=='seeds' else [('',paths.TRAINING_SCENARIOS)]
    return [(f'{q}{d.parent.name}__{d.name}',q or 'kit',d) for q,r in root for d in sorted(r.glob('building_*/*')) if (d/'config.gin').exists()]
def base(stage,k):
    if stage!='kit': return O/stage/'p23'/f'{k}.npz'
    return R/('results/m108_kit/WarmupHBD@obsH' if k.endswith(('__fairbanks_1','__fairbanks_2','__fairbanks_8')) else 'results/m103_d10/WarmupHBD@d10')/f'{k}.npz'
def report(stage,arms,S):
    for a in arms:
        g=[]
        for k,c,d in S:
            f=O/stage/a/f'{k}.npz'
            if a=='R1' and not f.exists() and quiet(d): f=base(stage,k)
            if f.exists() and base(stage,k).exists():
                u,v=np.load(base(stage,k)),np.load(f); g.append((k,c,-u['reward'].astype(float).sum(),-v['reward'].astype(float).sum(),abs(u['comfort']).sum()-abs(v['comfort']).sum()))
        if not g: continue
        x=np.array([100*(1-v/u) for _,_,u,v,_ in g]); U=sum(q[2] for q in g); up,dn=(x>.02).sum(),(x<-.02).sum(); o=np.argsort(x)
        print(f"{stage} {a}: plain {100*(1-sum(q[3] for q in g)/U):+.2f}% (comfort part {100*sum(q[4] for q in g)/U:+.2f}), mean {x.mean():+.2f}% (se {x.std(ddof=1)/len(x)**.5:.2f}), better/worse {up}/{dn} of {len(x)}")
        for c in dict.fromkeys(q[1] for q in g):
            i=[j for j,q in enumerate(g) if q[1]==c]; print(f"     {str(c):10s} plain {100*(1-sum(g[j][3] for j in i)/sum(g[j][2] for j in i)):+.2f}% mean {x[i].mean():+.2f} better/worse {(x[i]>.02).sum()}/{(x[i]<-.02).sum()}")
        print('     worst',', '.join(f'{g[j][0].replace("building_","")} {x[j]:+.2f}' for j in o[:5]),'| best',', '.join(f'{g[j][0].replace("building_","")} {x[j]:+.2f}' for j in o[::-1][:3]))
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('stage'); a.add_argument('arms',nargs='+'); a.add_argument('--workers',type=int,default=16); a.add_argument('--read',action='store_true'); a=a.parse_args(); S=scen(a.stage); J=[]
    for n in dict.fromkeys(a.arms+([] if a.stage=='kit' else ['p23'])):
        (O/a.stage/n).mkdir(parents=True,exist_ok=True); f=P23 if n=='p23' else O/'params'/f'{n}.json'
        J+=[(str(d),('sbx.analytical.controller.hbd_warmup:WarmupHBD' if n=='p23' else 'sbx.analytical.controller.hbd_season:SeasonHBD')+f'@{f}',8640 if a.stage=='kit' else 1308,str(O/a.stage/n/f'{k}.json')) for k,_,d in S if n!='R1' or not quiet(d)]
    if a.stage=='fresh':           # weeks the outdoor average never leaves the cold end: identical to p23 at every step under R1, so also under its variants
        same={k for k,_,_ in S if all((O/'fresh'/n/f'{k}.npz').exists() for n in('p23','R1')) and np.array_equal(np.load(O/'fresh/p23'/f'{k}.npz')['reward'],np.load(O/'fresh/R1'/f'{k}.npz')['reward'])}
        for n in a.arms:
            for k in same:
                f=O/'fresh'/n/f'{k}.npz'
                if not f.exists(): f.write_bytes((O/'fresh/p23'/f'{k}.npz').read_bytes())
        print(len(same),'weeks identical to p23',flush=True)
    J=[j for j in J if not Path(j[3]).with_suffix('.npz').exists()]
    if not a.read and J:
        print(len(S),'scenarios,',len(J),'runs',flush=True)
        with mp.get_context('spawn').Pool(a.workers,maxtasksperchild=4) as p:
            for i,e in enumerate(p.imap_unordered(job,J),1):
                if e or i%20==0: print(e or f'{i}/{len(J)}',flush=True)
    report(a.stage,a.arms,S)
