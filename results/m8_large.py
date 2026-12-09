import numpy as np, glob, os, sys
run = sys.argv[1] if len(sys.argv) > 1 else "results/m8_large_cold"
pols = sorted(p for p in os.listdir(run) if os.path.isdir(f"{run}/{p}"))
print("scenario".ljust(30), " | ".join(f"{p[:22]:>22s} score  comf%" for p in pols))
agg = {p: [0, 0] for p in pols}; hours = {p: np.zeros(24) for p in pols}
files = sorted(glob.glob(f"{run}/{pols[0]}/*.npz"))
for f in files:
    k = os.path.basename(f); row = []
    for p in pols:
        z = np.load(f"{run}/{p}/{k}"); r = z["reward"]; c = z["comfort"]
        s = abs(r.mean()); cs = abs(c.mean()) / s
        row.append(f"{s:22.5f} {100*cs:6.1f}"); agg[p][0] += s; agg[p][1] += abs(c.mean())
        h = z["local_hour"].astype(int)
        for i in range(24): hours[p][i] += -c[h == i].sum() / len(c)
    print(k[:-4][:30].ljust(30), " | ".join(row))
n = len(files)
for p in pols: print(f"{p[:30]:30s} mean score {agg[p][0]/n:.5f}  comfort share {100*agg[p][1]/agg[p][0]:.1f}%")
for p in pols: print(p[:20], "comfort by hour (% of comfort):", " ".join(f"{h}:{100*v/hours[p].sum():.0f}" for h, v in enumerate(hours[p]) if v > 0.01*hours[p].sum()))
