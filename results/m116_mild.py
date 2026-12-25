"""Dec 25: is p23's normal-weather (mild) set still right? It dates from Dec 9, before the tracker, flush and warm-up layers.

Each constant is moved up and down on its own, one holiday-free tune week per building, Sunday to Thursday 19:00, against p23. No optimizer: a
constant counts only if it helps most buildings.   python results/m116_mild.py run --workers 5 | read
Next steps, set before any result: 1. candidates = moves with a plain gain, a mean gain above 2 standard errors, and at least 2/3 of the changed buildings
better; 2. combined, on the tune buildings not used here; 3. pass mark on val (mild and hot weeks): >= +0.3% plain, 2/3 better, no week worse than -1.5%;
4. 30-day kit and the two other occupancy draws, both positive. Only then a build."""
import argparse,copy,datetime,json,multiprocessing as mp,os,sys
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ.setdefault(v,"1")
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R)); O=R/'results/m116_mild'
M=json.loads((R/'results/m105_cold/params/obsH.json').read_text())['params']; B=M['mild']; X=lambda k,f:(B[k]*f)
ARMS={'EW-':{'ELECTRIC_WEIGHT':1.9},'EW+':{'ELECTRIC_WEIGHT':2.45},'CW-':{'COMFORT_W_PER_K':X('COMFORT_W_PER_K',1/1.4)},'CW+':{'COMFORT_W_PER_K':X('COMFORT_W_PER_K',1.4)},
 'ZJ-':{'ZONE_J_PER_M2K':X('ZONE_J_PER_M2K',.8)},'ZJ+':{'ZONE_J_PER_M2K':X('ZONE_J_PER_M2K',1.25)},'MW-':{'MASS_W_PER_M2K':X('MASS_W_PER_M2K',1/1.4)},'MW+':{'MASS_W_PER_M2K':X('MASS_W_PER_M2K',1.4)},
 'MR-':{'MASS_RATE':X('MASS_RATE',1/1.6)},'MR+':{'MASS_RATE':X('MASS_RATE',1.6)},'DR-':{'DISTURBANCE_RATE':.8},'DR+':{'DISTURBANCE_RATE':1.0},'GR-':{'GAIN_RATE':X('GAIN_RATE',.4)},'GR+':{'GAIN_RATE':X('GAIN_RATE',2.5)},
 'BM-':{'BASE_MARGIN':.01},'BM+':{'BASE_MARGIN':.07},'MS+':{'MARGIN_SIGMA':.6},'SW-':{'SETBACK_WARM':8.},'SW+':{'SETBACK_WARM':14.},'LM-':{'LEAD_MIN_HOURS':.66},'LM+':{'LEAD_MIN_HOURS':1.0},
 'RW-':{'OCC_RELEASE_WARM':7.5},'RW+':{'OCC_RELEASE_WARM':12.}}
HEAT={'SC-':{'SETBACK_COLD':12.},'SC+':{'SETBACK_COLD':18.5},'HA-':{'HOT_WATER_ACTIVE':317.},'HA+':{'HOT_WATER_ACTIVE':326.},'HI-':{'HOT_WATER_IDLE':311.},'HI+':{'HOT_WATER_IDLE':318.},'RC-':{'OCC_RELEASE_COLD':5.},'RC+':{'OCC_RELEASE_COLD':8.5}}
# Second round (Dec 25, after 7 buildings: MW-, MR+, HA- stood out, LM- less so): larger moves and combinations, all 14 buildings.
mw,mr=(lambda f:{'MASS_W_PER_M2K':X('MASS_W_PER_M2K',f)}),(lambda f:{'MASS_RATE':X('MASS_RATE',f)}); ha=lambda t:{'HOT_WATER_ACTIVE':t}
TWO={'MW-':mw(1/1.4),'MR+':mr(1.6),'LM-':ARMS['LM-'],'MW--':mw(1/2.2),'MR++':mr(2.6),'C1':{**mw(1/1.4),**mr(1.6),**ha(317.)},'C2':{**mw(1/2.2),**mr(1.6),**ha(314.)},'C3':{**mw(1/1.4),**mr(2.6),**ha(314.)},'C1L':{**mw(1/1.4),**mr(1.6),**ha(317.),**ARMS['LM-']}}
TWOH={'HA-':ha(317.),'HA--':ha(314.),'HA3':ha(311.)}
def weeks():
    import holidays
    from sbx.scenarios import load_manifest,scenario_dir,regime_cold_share
    H=holidays.US(years=[2023,2024]); S=[]
    for s in load_manifest()['scenarios']:
        d=s['weather'][-4:]; d=datetime.date(2023,int(d[:2]),int(d[2:]))
        if s['split']=='tune' and s['climate']!='deep_cold' and not any(d+datetime.timedelta(i) in H for i in range(1,5)) and regime_cold_share(scenario_dir(s),threshold_c=-16.,hysteresis_k=4.,tau_hours=24.)==0: S.append(s)
    bl=sorted({s['building'] for s in S}); rng=np.random.default_rng(116); rng.shuffle(bl); want=['hot','mild']*len(bl); P=[]
    for b,c in zip(bl[:14],want):          # half hot, half heating or mixed weeks; a different building each
        q=[s for s in S if s['building']==b and (s['climate']=='hot')==(c=='hot')] or [s for s in S if s['building']==b]; P.append(q[rng.integers(len(q))])
    return P,bl
def job(a):
    from sbx.evaluate import run_job
    from sbx import paths
    d,spec,out=a; r=run_job(d,spec,1308,out,str(paths.KIT)); return r.get('error')
def files(arms,S,heat=HEAT):
    from sbx.scenarios import scenario_dir
    J=[]
    for s in S:
        for n in ['base',*arms,*([] if s['climate']=='hot' else heat)]:
            c={**ARMS,**HEAT,**TWO,**TWOH}.get(n,{}); p=copy.deepcopy(M); p['mild'].update(c); f=O/'params'/f'{n}.json'; f.parent.mkdir(exist_ok=True)
            if not f.exists(): f.write_text(json.dumps({'params':p}))
            (O/n).mkdir(exist_ok=True); J.append((str(scenario_dir(s)),f'sbx.analytical.controller.hbd_warmup:WarmupHBD@{f}',str(O/n/f"{s['building']}__{s['weather']}.json")))
    return J
def read(S):
    L=lambda n,k:-np.load(O/n/f'{k}.npz')['reward'].astype(float).sum(); K={f"{s['building']}__{s['weather']}":s['climate'] for s in S}
    for n in dict.fromkeys([*ARMS,*HEAT,*TWO,*TWOH]):
        g,u,v={},0,0
        for k in K:
            if (O/n/f'{k}.npz').exists() and (O/'base'/f'{k}.npz').exists(): a,b=L('base',k),L(n,k); g[k]=100*(1-b/a);u+=a;v+=b
        if len(g)<3: continue
        x=np.array(list(g.values())); hot=[g[k] for k in g if K[k]=='hot']; o=[g[k] for k in g if K[k]!='hot']; se=x.std(ddof=1)/len(x)**.5; up,dn=(x>.02).sum(),(x<-.02).sum()
        print(f"{n:4s} plain {100*(1-v/u):+.2f}% mean {x.mean():+.2f} (se {se:.2f}) better/worse {up}/{dn} of {len(x)} | hot {np.mean(hot) if hot else 0:+.2f} other {np.mean(o) if o else 0:+.2f} | worst {x.min():+.2f} best {x.max():+.2f}"+('  <-- candidate' if v<u and x.mean()>2*se and up>=2*dn and up+dn>=3 else ''))
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('cmd'); a.add_argument('--workers',type=int,default=5); a=a.parse_args(); S,bl=weeks()
    if a.cmd in('run','run2'):
        J=[j for j in (files(ARMS,S) if a.cmd=='run' else files(TWO,S,TWOH)) if not Path(j[2]).with_suffix('.npz').exists()]; print(len(J),'runs to do',flush=True)
        with mp.get_context('spawn').Pool(a.workers,maxtasksperchild=8) as p:
            for i,e in enumerate(p.imap_unordered(job,J),1):
                if e or i%20==0: print(e or f'{i}/{len(J)}',flush=True)
    elif a.cmd=='weeks': print([(s['building'][9:],s['weather'],s['climate']) for s in S],'| other buildings',[b[9:] for b in bl[14:]],'| runs',len(files(ARMS,S)))
    read(S)
