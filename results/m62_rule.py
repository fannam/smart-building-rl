"""Which switching rule separates normal from modified plants? Reads results/m62_bank/ (PLAN.md, Dec 17)."""
import glob
import os

import numpy as np

D = []
for f in sorted(glob.glob("results/m62_bank/*.npz")):
    z = np.load(f)
    if len(z["rows"]):
        D.append((os.path.basename(f)[:-4], z["rows"], z["scales"]))
print("normal", sum(n.startswith(("normal", "base")) for n, *_ in D), "modified", sum(n.startswith("wat") for n, *_ in D))
true = {"wat05": 0.5, "wat06": 0.6, "wat2": 2.0}
for heat in (50, 200, 500, 1000):
    for N in (12, 24, 36, 48):
        lo, hits = [], []
        for n, r, s in D:
            q = r[r[:, 1] >= heat]
            u = int(np.argmin(abs(s - 1)))
            e = np.cumsum(q[:, 3:], axis=0)[N - 1:]
            if not len(e):
                if n.startswith("wat"):
                    hits.append((n, None, None))
                continue
            ratio = e.min(1) / e[:, u]
            if n.startswith(("normal", "base")):
                lo.append((round(float(ratio.min()), 2), n))
            else:
                hits.append((n, round(float(ratio[0]), 2), round(float(s[e[0].argmin()]), 2)))
        print(f"heat>={heat} N={N}: lowest normal {sorted(lo)[:3]} | modified at N: {[(h[0].split('__')[0] + h[0][-11:], h[1], h[2]) for h in hits]}")

print("\nfading error: e <- decay * e + err; ratio = best / nominal, from step N on")
for heat in (200, 1000):
    for decay in (0.9, 0.95, 0.97):
        for N in (24, 36, 60):
            lo, hits = [], []
            for n, r, s in D:
                q = r[r[:, 1] >= heat]
                u = int(np.argmin(abs(s - 1)))
                e, E = np.zeros(len(s)), []
                for row in q:
                    e = decay * e + row[3:]
                    E.append(e)
                E = np.array(E[N - 1:])
                if len(E):
                    ratio = E.min(1) / E[:, u]
                    (lo if n.startswith(("normal", "base")) else hits).append((float(ratio.min()), n, ratio, E, s))
                elif n.startswith("wat"):
                    hits.append((9, n, np.array([9.0]), None, s))
            lo.sort(key=lambda t: t[0])
            thr = lo[0][0]
            det = []
            for _, n, ratio, E, s in hits:
                i = np.nonzero(ratio < thr * 0.9)[0]
                det.append((n.split("__")[0] + n[-4:], int(i[0]) + N, round(float(s[E[i[0]].argmin()]), 2)) if len(i) else (n.split("__")[0] + n[-4:], None))
            print(f"heat>={heat} decay {decay} N={N}: lowest normal {[(round(a[0], 2), a[1][-14:]) for a in lo[:3]]}; detection step at 0.9 x that: {det}")
