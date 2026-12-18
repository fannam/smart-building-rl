"""w2 (neighbour-aware tracker, also in deep cold) vs p16 (PLAN.md, Dec 17): 30-day kit, then the unseen test split."""
import glob, json
import numpy as np
def L(p, steps):
    o = {}
    for f in glob.glob(p + "/*.json"):
        r = json.load(open(f))
        if isinstance(r, dict) and r.get("steps", 0) >= steps and "score" in r: o[r["scenario"]] = r["score"]
    return o
def show(name, a, b, detail=True):
    k = sorted(set(a) & set(b)); x, y = np.array([a[i] for i in k]), np.array([b[i] for i in k]); g = 100 * (1 - y / x)
    print(f"{name:24s} n={len(k)} {x.mean():.6f} -> {y.mean():.6f} plain {100 * (1 - y.mean() / x.mean()):+.2f} mean {g.mean():+.2f} better {(g > .02).sum()} worse {(g < -.02).sum()}")
    if detail:
        o = np.argsort(g); print("   worst", [(k[i][9:], round(g[i], 2)) for i in o[:5]]); print("   best ", [(k[i][9:], round(g[i], 2)) for i in o[::-1][:7]])
R = "results/m7_30d/"
p16 = {**L(R + "WarmupHBD@s1", 8600), **L(R + "WarmupHBD@d6", 8600)}
p14 = L(R + "FlushHBD@flush_f3", 8600); w = L(R + "WarmupHBD@w2", 8600)
show("kit 30 d, w2 vs p16", p16, w); show("kit 30 d, w2 vs p14", p14, w, False)
show("test 7 d, w5 vs p16", L("results/m53_test/WarmupHBD@s1", 2000), L("results/m53_test/WarmupHBD@w5", 2000))
