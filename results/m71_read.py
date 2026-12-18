"""Easy-morning lead (0.55 x when the median heating gap < 5 K): gain per working day against the outdoor temperature at 05:00,
validation buildings only (PLAN.md, Dec 17)."""
import glob, os, re, sys
import numpy as np, pandas as pd
CSV = sys.argv[1]
rows = []
for run in ("m69_easy", "m71_easycold"):
    for f in sorted(glob.glob(f"results/{run}/WarmupHBD@e55/*.npz")):
        k = os.path.basename(f); fa = f"results/{run}/WarmupHBD@d6/{k}"
        if not os.path.exists(fa): continue
        a, b = np.load(fa), np.load(f); n = min(len(a["reward"]), len(b["reward"]), 2016)
        gin = open(f"data/scenarios/{k[:-4].replace('__', '/')}/config.gin").read()
        start = pd.Timestamp(re.search(r"start_timestamp\w*\s*=\s*'([^']+)'", gin).group(1))
        st = re.search(r"csv/(\w+)\.csv", gin).group(1)
        w = pd.read_csv(f"{CSV}/{st}.csv"); t = pd.to_datetime(w["Time"], format="%Y%m%d-%H%M", utc=True); temp = pd.Series(w["TempC"].to_numpy(float), index=t).sort_index()
        S = -a["reward"][:n].sum() / 5; h = a["local_hour"][:n]; d = 100 * (b["reward"] - a["reward"])[:n] / S
        t0 = start if start.tzinfo else start.tz_localize("UTC")
        day = (np.arange(n) + int(round(h[0] * 12))) // 288
        for q in np.unique(day):
            m = day == q
            if np.abs(d[m]).sum() < .02: continue
            i = np.flatnonzero(m & (h >= 5) & (h < 5.1)); 
            if not len(i): continue
            when = t0 + pd.Timedelta(minutes=5 * int(i[0])); o = np.interp(when.value, temp.index.as_unit("ns").asi8, temp.to_numpy())
            rows.append((o, d[m].sum(), k[9:-4], int(q)))
rows.sort(); R = np.array([r[:2] for r in rows])
for lo, hi in ((-50, -15), (-15, -10), (-10, -5), (-5, 0), (0, 5), (5, 10), (10, 30)):
    m = (R[:, 0] >= lo) & (R[:, 0] < hi)
    if m.any(): print(f"{lo:4d}..{hi:3d} C  days {m.sum():3d}  mean gain of a day {R[m,1].mean():+.2f}%  worst {R[m,1].min():+.2f}  share better {np.mean(R[m,1]>0):.2f}")
print("worst days", [(f"{o:.0f}C", round(float(g), 2), k, q) for o, g, k, q in sorted(rows, key=lambda r: r[1])[:8]])
