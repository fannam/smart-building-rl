"""Built p18 vs built p17 (and p16) on the heating scenarios (PLAN.md, Dec 18)."""
import glob, json
import numpy as np
def L(d, steps):
    return {r["scenario"]: r["score"] for r in (json.load(open(f)) for f in glob.glob(f"results/{d}/*.json")) if isinstance(r, dict) and r.get("steps") == steps and "score" in r}
def c(n, a, b):
    k = sorted(set(a) & set(b))
    if not k: return print(n, "no common runs yet")
    x, y = np.array([a[i] for i in k]), np.array([b[i] for i in k]); g = 100 * (1 - y / x); o = np.argsort(g)
    print(f"{n:18s} n={len(k):2d} plain {100*(1-y.sum()/x.sum()):+.2f} mean {g.mean():+.2f} better {(g>.02).sum():2d} worse {(g<-.02).sum():2d} "
          f"worst {[(k[i][9:], round(float(g[i]), 2)) for i in o[:3]]} best {[(k[i][9:], round(float(g[i]), 2)) for i in o[::-1][:3]]}")
t18, k18 = L("m74_p18_test/SafePolicy", 2016), L("m74_p18_kit/SafePolicy", 8640)
c("test p17 -> p18", L("m70_p17_test/SafePolicy", 2016), t18); c("test p16 -> p18", L("m63_p16/SafePolicy", 2016), t18)
c("kit p17 -> p18", L("m70_p17_kit/SafePolicy", 8640), k18)
