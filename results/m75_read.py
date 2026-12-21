"""Where perfect occupancy sensing beats p18 (PLAN.md, Dec 18): gain by hour, and zone-steps released late, never or wrongly."""
import glob, os
import numpy as np
for f in sorted(glob.glob("results/m75_occgap/*.npz")):
    d = np.load(f); occ = d["occ"] > 0; n = len(d["reward_base"]); S = -d["reward_base"].sum()
    gain = 100 * (d["reward_past"] - d["reward_base"]) / S
    hour = ((np.arange(n) + 72) % 288) / 12; day = (np.arange(n) + 72) // 288; wd = day % 7
    rb, rp = d["released_base"][:n], d["released_past"][:n]
    work = (wd >= 1) & (wd <= 5)
    print(os.path.basename(f)[15:-4], "total %+.2f" % gain.sum(), "| by hour:", {f"{h}-{h+2}": round(float(gain[(hour >= h) & (hour < h + 2)].sum()), 2) for h in range(4, 20, 2)})
    print("    by working day:", [round(float(gain[day == q].sum()), 2) for q in range(1, 11)])
    both = work[:, None] & (hour[:, None] >= 7) & (hour[:, None] < 19)
    late = (rp & ~rb & both).sum(); wrong = (rb & occ & both).sum(); ok = (rb & rp & both).sum()
    never = rp & ~rb & both
    # zone-steps released by the oracle only: split into zones nobody entered that day vs zones whose occupants left
    entered = np.zeros_like(occ)
    for q in np.unique(day):
        m = day == q; entered[m] = occ[m].any(axis=0)
    print(f"    zone-steps 07-19 h on workdays: both release {ok}, oracle only {late} (of them nobody came today {(never & ~entered).sum()}, "
          f"people had left {(never & entered).sum()}), p18 releases an occupied zone {wrong}")

print("\nafter the last occupant leaves a zone (workdays, departures before 18:30): how long until p18 releases it")
for f in sorted(glob.glob("results/m75_occgap/*.npz")):
    d = np.load(f); occ = d["occ"] > 0; n = len(d["reward_base"]); rb = d["released_base"][:n]
    day = (np.arange(n) + 72) // 288; wd = day % 7; hour = ((np.arange(n) + 72) % 288) / 12
    delays, never, early_day = [], 0, []
    for q in np.unique(day):
        if not 1 <= q % 7 <= 5: continue
        idx = np.flatnonzero(day == q)
        for z in range(occ.shape[1]):
            o = occ[idx, z]
            if not o.any(): continue
            last = idx[np.flatnonzero(o)[-1]] + 1
            if last >= n or hour[last] >= 18.5: continue
            after = np.flatnonzero(rb[last:idx[-1] + 1, z])
            if len(after): delays.append(after[0] / 12)
            else: never += 1; early_day.append(int(q))
    dl = np.array(delays)
    print(f"  {os.path.basename(f)[15:-4]:14s} departures {len(dl) + never:4d}: never released {never:3d}"
          f" ({100 * never / max(len(dl) + never, 1):.0f}%), delay median {np.median(dl):.2f} h, 90% {np.quantile(dl, .9):.2f} h;"
          f" never-released by day {np.bincount(early_day, minlength=11)[1:11].tolist()}")
