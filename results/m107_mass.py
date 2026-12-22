"""Dec 22, offline study: what are the right thermal-mass constants worth? (T* arms read them from the scenario config: a ceiling, never a submission.)

    python results/m107_mass.py --out results/m105_cold --scenarios building_1001/fairbanks_0108 ... --arms T1 T2 gr0 mr06 --workers 6

The simulator gives every room an interior mass of its own capacity C (30-120 kJ/m2K by building) coupled at 5 W/m2K (15 W/mK over 3 m).
T1: obsH + coupling 5 + true rate; T2: obsH + true rate. Other arms: a params file of results/m105_cold/params. Suffix 'm': the same change in the mild set."""
import argparse,copy,json,os,re
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ.setdefault(v,"1")
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from sbx import paths
from sbx.evaluate import run_job
OBS=['ZONE_J_PER_M2K','MASS_W_PER_M2K','MASS_RATE','GAIN_STEP_W_PER_M2','DISTURBANCE_RATE','GAIN_RATE']
PD=Path('results/m105_cold/params'); C='sbx.analytical.controller.hbd_warmup:WarmupHBD@'
def q(t,k): return float(re.search(rf'^{k} = ([\d.]+)',t,re.M)[1])
def where(s): return Path('data/scenarios')/s if (Path('data/scenarios')/s).exists() else paths.TRAINING_SCENARIOS/s
def spec(arm,s):
    if not arm.startswith('T'): return C+str(PD/f'{arm}.json')
    t=(where(s)/'config.gin').read_text(); cap=q(t,'interior_mass_cv_density')*q(t,'interior_mass_cv_heat_capacity')*q(t,'floor_height_cm')/100
    p=copy.deepcopy(json.loads((PD/'obsH.json').read_text())['params'])
    for k in (['cold','mild'] if arm.endswith('m') else ['cold']):
        p[k].update({o:p['cold'][o] for o in OBS}); p[k]['MASS_RATE']=min(max(5/(cap/300+5),.005),.1)
        if arm[1]=='1': p[k]['MASS_W_PER_M2K']=5.0
    f=PD/'true'/f"{arm}_{s.split('/')[0]}.json"; f.parent.mkdir(exist_ok=True); f.write_text(json.dumps({'params':p})); return C+str(f)
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--out',type=Path,required=True); a.add_argument('--scenarios',nargs='+',required=True); a.add_argument('--arms',nargs='+',required=True)
    a.add_argument('--workers',type=int,default=6); a.add_argument('--steps',type=int,default=1308); a=a.parse_args(); J=[]
    for arm in a.arms:
        d=(a.out/f'WarmupHBD@{arm}').resolve(); d.mkdir(parents=True,exist_ok=True)
        for s in a.scenarios:
            f=d/(s.replace('/','__')+'.json')
            if not f.exists() or 'error' in json.loads(f.read_text()): J.append((str(where(s).resolve()),spec(arm,s),a.steps,str(f),str(paths.KIT)))
    with ProcessPoolExecutor(a.workers) as p:
        for i,x in enumerate(as_completed([p.submit(run_job,*j) for j in J]),1):
            r=x.result(); print(f"[{i}/{len(J)}]",Path(r['policy']).stem,r['scenario'],r.get('score') or r['error'],flush=True)
