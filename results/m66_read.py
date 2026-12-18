"""Pulse tests (PLAN.md, Dec 17): gain vs the base arm, total and by hour, comfort part. python results/m66_read.py [run]"""
import glob, os, sys
import numpy as np
R = "results/" + (sys.argv[1] if len(sys.argv) > 1 else "m66_pulse") + "/"
D = {os.path.basename(d).split("@")[-1]: {os.path.basename(f)[:-4]: np.load(f) for f in glob.glob(d + "/*.npz")} for d in sorted(glob.glob(R + "*")) if glob.glob(d + "/*.npz")}
base = D.pop("base")
for d, X in D.items():
    G, sa, sb = [], 0, 0
    for k, z in sorted(X.items()):
        a = base.get(k)
        if a is None: continue
        S, e, h = -a["reward"].sum(), z["reward"] - a["reward"], a["local_hour"]
        G.append(100 * e.sum() / S); sa += S; sb -= z["reward"].sum()
        print(f"{d:6s} {k.replace('building_', ''):26s} {G[-1]:+6.2f}%  comfort {100 * (z['comfort'] - a['comfort']).sum() / S:+6.2f} ", {f"{x}-{y}": round(float(100 * e[(h >= x) & (h < y)].sum() / S), 2) for x, y in ((0, 6), (6, 13), (13, 16), (16, 19))})
    print(f"{d:6s} n={len(G)} plain {100 * (1 - sb / sa):+.2f} mean {np.mean(G):+.2f} better {sum(g > .02 for g in G)} worse {sum(g < -.02 for g in G)}")
