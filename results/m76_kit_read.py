"""p19's settings (h1000) vs built p18 on the 30-day kit (heating from m74_p18_kit, hot climates from m70_p17_kit = p18 by construction)."""
import glob, json
import numpy as np
def L(d):
    return {r["scenario"]: r["score"] for r in (json.load(open(f)) for f in glob.glob(f"results/{d}/*.json")) if isinstance(r, dict) and r.get("steps") == 8640 and "score" in r}
base = {**L("m70_p17_kit/SafePolicy"), **L("m74_p18_kit/SafePolicy")}; new = L("m76_kit/WarmupHBD@h1000"); k = sorted(set(base) & set(new))
x, y = np.array([base[i] for i in k]), np.array([new[i] for i in k]); g = 100 * (1 - y / x); o = np.argsort(g)
print(f"kit 30 d, p19 vs p18 n={len(k)} plain {100*(1-y.sum()/x.sum()):+.2f} mean {g.mean():+.2f} better {(g>.02).sum()} worse {(g<-.02).sum()}")
print("   worst", [(k[i][9:], round(float(g[i]), 2)) for i in o[:4]], " best", [(k[i][9:], round(float(g[i]), 2)) for i in o[::-1][:4]])
