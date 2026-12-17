"""p12 -> p14 -> p15 -> p16 on the 30-day kit, and p14 / p15 / p16 on the test split (PLAN.md, Dec 16-17)."""
import glob
import json

import numpy as np


def load(d, steps):
    r = [json.load(open(f)) for f in glob.glob(f"results/{d}/*.json")]
    return {x["scenario"]: x["score"] for x in r if x.get("steps") == steps}


def compare(name, a, b):
    k = sorted(set(a) & set(b))
    x, y = np.array([a[i] for i in k]), np.array([b[i] for i in k])
    g = 100 * (1 - y / x)
    print(f"{name:34s} n={len(k)} {x.mean():.6f} -> {y.mean():.6f} plain {100 * (1 - y.mean() / x.mean()):+.2f}% mean {g.mean():+.2f}% "
          f"better {(g > .005).sum()} worse {(g < -.005).sum()} worst {g.min():+.2f} {k[g.argmin()]}")


p12 = {**load("m7_30d/TrackedRegimeHBD@tracked_mht4_ka_w200", 8640), **load("m7_30d/TrackedRegimeHBD@tracked_mht5_m10", 8640)}
p14, s1, d6 = (load(f"m7_30d/{n}", 8640) for n in ("FlushHBD@flush_f3", "WarmupHBD@s1", "WarmupHBD@d6"))
built = load("m61_p16/SafePolicy", 8640)
p16 = {**d6, **built}
print("kit 30 d; p16 known for", len(p16), "of 30; missing", sorted(set(p14) - set(p16)))
p16 = {**s1, **p16}
for n, a, b in (("p14 vs p12", p12, p14), ("p15 vs p14", p14, s1), ("p16 vs p15", s1, p16), ("p16 vs p14", p14, p16), ("p16 vs p12", p12, p16)):
    compare(n, a, b)
both = set(built) & set(s1)
print("built p16 vs s1, max relative difference:", max([abs(built[k] / s1[k] - 1) for k in both], default=None), "on", len(both))
t14, t15, t16 = (load(f"{n}", 2016) for n in ("m53_test/FlushHBD@flush_f3", "m53_test/WarmupHBD@s1", "m63_p16/SafePolicy"))
print("test split 7 d")
for n, a, b in (("p15 vs p14", t14, t15), ("p16 vs p15", t15, t16), ("p16 vs p14", t14, t16)):
    if set(a) & set(b):
        compare(n, a, b)
print("test split, 12 d, cold strips")
compare("deep rule vs s1", load("m60_deep/WarmupHBD@s1", 3456), load("m60_deep/WarmupHBD@d6", 3456))
