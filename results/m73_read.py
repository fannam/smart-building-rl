"""Outdoor limit of the easy-morning lead (PLAN.md, Dec 18): eb = 0 C, eo_m10 = -10 C, eo_none = no limit, all with the hold,
against d6 (no easy rule). Validation only: cold months in fairbanks/minneapolis (m73), denver/atlanta (m69)."""
import glob, json
import numpy as np
def L(run, name):
    return {r["scenario"]: r["score"] for r in (json.load(open(f)) for f in glob.glob(f"results/{run}/WarmupHBD@{name}/*.json"))
            if isinstance(r, dict) and r.get("steps") == 2016 and "score" in r}
for run in ("m73_easyout", "m69_easy"):
    base = L(run, "d6")
    for name in ("eb", "eo_m10", "eo_none"):
        b = L(run, name); k = sorted(set(base) & set(b))
        if not k: continue
        x, y = np.array([base[i] for i in k]), np.array([b[i] for i in k]); g = 100 * (1 - y / x); o = np.argsort(g)
        print(f"{run:12s} {name:8s} n={len(k):2d} plain {100*(1-y.sum()/x.sum()):+.2f} mean {g.mean():+.2f} better {(g>.02).sum():2d} worse {(g<-.02).sum():2d}"
              f"  worst {[(k[i][9:], round(float(g[i]), 2)) for i in o[:3]]}")
