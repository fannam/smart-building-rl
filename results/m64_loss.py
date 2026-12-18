"""Where p16 still loses on the 30-day kit (PLAN.md, Dec 17)."""
import glob, os
import numpy as np
T = ("comfort", "elec_cost", "elec_carbon", "gas_cost", "gas_carbon")
R = "results/m7_30d/"
rows = {}
for f in sorted(glob.glob(R + "WarmupHBD@s1/*.npz")):
    g = f.replace("@s1", "@d6")
    rows[os.path.basename(f)[15:-4]] = np.load(g if os.path.exists(g) else f)
tot = sum(-z["reward"].sum() for z in rows.values())
acc = {}
def add(k, v): acc[k] = acc.get(k, 0.0) + 100 * v / tot
for n, z in rows.items():
    r, h, wd, occ = -z["reward"], z["local_hour"], z["weekday"], z["occupancy"]
    L = len(r)
    day = ((np.arange(L) + 72) // 288)           # calendar days: the episode starts at 06:00
    hol = np.zeros(L, bool)
    for d in np.unique(day):
        m = day == d
        if wd[m][0] < 5 and m.sum() == 288 and occ[m].max() == 0: hol |= m
    z0 = {t: -z[t] for t in T}
    gas = z0["gas_cost"] + z0["gas_carbon"]; el = z0["elec_cost"] + z0["elec_carbon"]
    add("term comfort", z0["comfort"].sum()); add("term gas", gas.sum()); add("term elec", el.sum())
    for lab, m in (("00-06", h < 6), ("06-09", (h >= 6) & (h < 9)), ("09-13", (h >= 9) & (h < 13)), ("13-19", (h >= 13) & (h < 19)), ("19-24", h >= 19)): add("hour " + lab, r[m].sum())
    for lab, m in (("holiday", hol), ("Monday", (wd == 0) & ~hol), ("Tue-Fri", (wd > 0) & (wd < 5) & ~hol), ("weekend", wd >= 5)): add("day " + lab, r[m].sum())
    share = gas.sum() / r.sum()
    add("type " + ("gas>70%" if share > .7 else "mixed" if share > .15 else "cooling"), r.sum())
    rows[n] = (r.sum() / L, 100 * r.sum() / tot, share, 100 * z0["comfort"].sum() / r.sum(), 100 * r[hol].sum() / r.sum(), int(hol.sum() // 288), 100 * r[(wd == 0) & ~hol].sum() / r.sum())
for k in sorted(acc): print(f"{k:16s} {acc[k]:5.1f}%")
print("scenario        score  share gas% comfort% holiday%(days) monday%")
for n, v in sorted(rows.items(), key=lambda t: -t[1][0]): print(f"{n:16s} {v[0]:.5f} {v[1]:4.1f} {100*v[2]:4.0f} {v[3]:5.1f} {v[4]:5.1f} ({v[5]}) {v[6]:5.1f}")
print("holiday cost, plain share", round(sum(v[1] * v[4] / 100 for v in rows.values()), 2))
