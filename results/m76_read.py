"""Zone models started from typical values (heat_prior) vs p18's settings (PLAN.md, Dec 18)."""
import glob, json, sys
import numpy as np
def L(d, steps):
    return {r["scenario"]: r["score"] for r in (json.load(open(f)) for f in glob.glob(f"results/{d}/*.json")) if isinstance(r, dict) and r.get("steps") == steps and "score" in r}
for run, steps, a, b in (("m76_prior", 1152, "w7", "h1000"), ("m76_test", 2016, "w7", "h1000")):
    base = L(f"{run}/WarmupHBD@{a}", steps) if run == "m76_prior" else L("m74_p18_test/SafePolicy", 2016) | L("m70_p17_test/SafePolicy", 2016)
    new = L(f"{run}/WarmupHBD@{b}", steps); k = sorted(set(base) & set(new))
    if not k: print(run, "no runs yet"); continue
    x, y = np.array([base[i] for i in k]), np.array([new[i] for i in k]); g = 100 * (1 - y / x); o = np.argsort(g)
    print(f"{run:10s} {b} vs {a if run == 'm76_prior' else 'p18'} n={len(k)} plain {100*(1-y.sum()/x.sum()):+.2f} mean {g.mean():+.2f} better {(g>.02).sum()} worse {(g<-.02).sum()}")
    print("   worst", [(k[i][9:], round(float(g[i]), 2)) for i in o[:5]], " best", [(k[i][9:], round(float(g[i]), 2)) for i in o[::-1][:5]])
