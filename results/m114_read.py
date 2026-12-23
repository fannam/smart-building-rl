import sys,glob,numpy as np
from pathlib import Path
d=Path(sys.argv[1]); base={Path(f).stem:np.load(f) for f in glob.glob(str(d/'WarmupHBD@obsH/*.npz'))}
for a in sorted(p.name.split('@')[1] for p in d.glob('WarmupHBD@*') if not p.name.endswith('obsH')):
    g,x,y,cx,cy={},0,0,0,0
    for k,b in base.items():
        f=d/f'WarmupHBD@{a}/{k}.npz'
        if not f.exists(): continue
        z=np.load(f); u,v=-b['reward'].astype(float).sum(),-z['reward'].astype(float).sum(); x+=u;y+=v; g[k[9:]]=100*(1-v/u); cx+=abs(b['comfort']).sum(); cy+=abs(z['comfort']).sum()
    if g: print(f"{a}: plain {100*(1-y/x):+.2f}% (comfort part {100*(cx-cy)/x:+.2f}) better/worse {sum(i>.02 for i in g.values())}/{sum(i<-.02 for i in g.values())} | "+' '.join(f'{k}:{i:+.2f}' for k,i in g.items()))
