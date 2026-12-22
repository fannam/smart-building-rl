"""Dec 22, no simulation: what separates deep-cold building-days that gain from a shorter warm-up from those that lose? Day = 19:00 to 19:00, % of the scenario's window."""
import glob,os,re,numpy as np,pandas as pd
from pathlib import Path
from sbx import paths
def q(t,k): return float(re.search(rf'^{k} = ([\d.]+)',t,re.M)[1])
W={}
def feats(n):
    b,w=n.split('__'); d=Path('data/scenarios')/b/w; d=d if d.exists() else paths.TRAINING_SCENARIOS/b/w; t=(d/'config.gin').read_text()
    z=np.load(d/'zone_map.npy'); from scipy.ndimage import label
    L,k=label(z==0); a=np.sort(np.bincount(L.ravel())[1:]*.04); csv=re.search(r"weather_csv_path = '([^']+)'",t)[1]; s=pd.Timestamp(re.search(r"start_timestamp = '([^']+)'",t)[1])
    if csv not in W: x=pd.read_csv(paths.KIT/csv); W[csv]=pd.Series(x['TempC'].values,pd.to_datetime(x['Time'],format='%Y%m%d-%H%M'))
    return dict(amax=a[-1],a90=np.quantile(a,.9),amed=np.median(a),cap=q(t,'interior_mass_cv_density')*q(t,'interior_mass_cv_heat_capacity')*3e-3,ext=q(t,'exterior_cv_conductivity'),occ=q(t,'work_occupancy')),W[csv],s
R=[]
for run,base,arms in(('m105_cold','base',['cmild']),('m104_kit','base',['x07','x05','x03']),('m104_val','base',['x07','x05','x03'])):
    for f in sorted(glob.glob(f'results/{run}/WarmupHBD@{base}/*.npz')):
        n=os.path.basename(f)[:-4]; F,T,s=feats(n); B=np.load(f); r=B['reward'].astype(float); N=len(r); t=np.arange(N); day=(t+73+60)//288; h=B['local_hour']; g=-(B['gas_cost']+B['gas_carbon']).astype(float)
        for v in arms:
            p=f.replace('@'+base,'@'+v)
            if not os.path.exists(p): continue
            A=np.load(p); ra=A['reward'].astype(float)
            for k in range(1,5):
                m=day==k; pre=m&((h<=6)|(h>19)); t0=s.normalize()+pd.Timedelta(days=k)
                R.append(dict(arm=v,sc=n[9:],day='SMTWT'[k],gain=100*(ra-r)[m].sum()/-r[m].sum(),comf=100*(A['comfort'].astype(float)-B['comfort'])[m].sum()/-r[m].sum(),bcomf=-100*B['comfort'].astype(float)[m].sum()/-r[m].sum(),
                  tout=T[t0:t0+pd.Timedelta(hours=9)].mean(),peak=g[m].max(),late=g[m&(h>8)&(h<=10)].mean()/g[m].max(),lead=(g[pre]>.2*g[m].max()).sum()/12,**F))
D=pd.DataFrame(R); D.to_csv('results/m111_signal.csv',index=False); pd.set_option('display.width',220); pd.set_option('display.max_rows',99)
print(D[D.arm=='cmild'].round(2).to_string(index=False)); print()
fs=['amax','a90','amed','cap','ext','occ','tout','peak','late','lead','bcomf']
for v in('cmild','x05','x03'):
    d=D[D.arm==v]; print(v,len(d),'mean day gain %.2f'%d.gain.mean(),{k:round(d[k].rank().corr(d.gain.rank()),2) for k in fs})
