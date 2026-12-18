"""Built p17 vs built p16 / p14 on the unseen test split (7 d) and on the kit (30 d), and built p17 vs the evaluated class (PLAN.md, Dec 17)."""
import glob, json
import numpy as np
def L(d, steps):
    return {r["scenario"]: r["score"] for r in (json.load(open(f)) for f in glob.glob(f"results/{d}/*.json")) if isinstance(r, dict) and r.get("steps") == steps and "score" in r}
def c(n, a, b):
    k = sorted(set(a) & set(b))
    if not k: return print(n, "no common runs yet")
    x, y = np.array([a[i] for i in k]), np.array([b[i] for i in k]); g = 100 * (1 - y / x); o = np.argsort(g)
    keep = o[:-3]
    print(f"{n:26s} n={len(k)} {x.mean():.6f} -> {y.mean():.6f} plain {100*(1-y.sum()/x.sum()):+.2f} (without its 3 best {100*(1-y[keep].sum()/x[keep].sum()):+.2f}) mean {g.mean():+.2f} better {(g>.02).sum()} worse {(g<-.02).sum()}")
    print("    worst", [(k[i][9:], round(float(g[i]), 2)) for i in o[:5]], " best", [(k[i][9:], round(float(g[i]), 2)) for i in o[::-1][:5]])
T = 2016; K = 8640
p17, w5 = L("m70_p17_test/SafePolicy", T), L("m53_test/WarmupHBD@w5", T)
c("test p16 -> p17", L("m63_p16/SafePolicy", T), p17); c("test p14 -> p17", L("m53_test/FlushHBD@flush_f3", T), p17); c("test class w5 -> built", w5, p17)
k17, p16 = L("m70_p17_kit/SafePolicy", K), {**L("m7_30d/WarmupHBD@s1", K), **L("m7_30d/WarmupHBD@d6", K), **L("m61_p16/SafePolicy", K)}
c("kit p16 -> p17", p16, k17); c("kit p14 -> p17", L("m7_30d/FlushHBD@flush_f3", K), k17); c("kit p16 -> w2 (no easy)", p16, L("m7_30d/WarmupHBD@w2", K)); c("kit w2 -> p17", L("m7_30d/WarmupHBD@w2", K), k17)
