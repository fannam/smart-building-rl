"""Dec 19, offline: is running a handler on/off (steady pattern) cheaper than leaving it on? Per handler and hour, from p20's own loads (m81)
and the simulator's exact temperature responses (m84). Every zone with people stays inside the band at the end of EVERY step, off steps too."""
import glob, os, sys, numpy as np
from collections import defaultdict
from scipy.optimize import linprog
AW, FL, CAP = 1207.2, 1207.2 * .2 * np.sqrt(.1), 1207.2 * 2 * np.sqrt(.1); HOLD = int(sys.argv[1]) if len(sys.argv) > 1 else 72
PAT = {'on': (1,), '2on1off': (1, 1, 0), '1on1off': (1, 0), '1on2off': (1, 0, 0), '1on3off': (1, 0, 0, 0)}
for f in sorted(glob.glob('results/m84/*_2.npz')):
    tag = os.path.basename(f)[:-6]; z = np.load(f); d = np.load(f'results/m81_ledger/{tag}.npz'); G3 = z['G'].astype(float); n = 288
    g = np.zeros_like(G3); p1 = G3[n - 1] / 3; p2 = p1.copy()
    for k in range(n): g[k] = G3[k] - p1 - p2; p2, p1 = p1, g[k]
    g = g[:HOLD]; E = float(d['elec']); lo, hi = d['comfort'].astype(float); fan = E * 200 / .9 * 1.3 / AW
    tot, best, pick, bh = 0., 0., defaultdict(int), defaultdict(lambda: [0., 0.]); fixed = defaultdict(float)
    hr = d['hour']; now = d['now'].astype(bool)
    for day in (1, 2, 3, 4):
        for h in range(8, 19):
            s = day * 288 + (h - 6) * 12 - (0 if day else 0); sl = slice(s, s + 12)
            if s + 12 > len(hr) or not now[sl].all(): continue
            T = d['est'][sl].mean(0).astype(float); G = d['g'][sl].astype(float); Q = (G * (d['supply'][sl] - d['est'][sl]) + d['coil'][sl]).mean(0); out = d['out'][sl].mean() + 273.15; rel = d['released'][sl][6].astype(bool)
            for i, m in enumerate(d['members']):
                m = m[m >= 0]; nm = len(m); Sall = g[:, m][:, :, m]; y = T[m] - Sall.sum(0) @ Q[m]; mix = .7 * T[m].mean() + .3 * out; res = {}
                for name, pat in PAT.items():
                    P = len(pat); S = [Sall[r::P].sum(0) for r in range(P)]; on = [j for j in range(P) if pat[j]]; bst = None
                    for sup in (min(mix, 285.), min(mix, 289.), min(mix, 294.)) if mix > 285 else (mix,):
                        nv = nm * len(on); R, b = [], []
                        for j in range(P):
                            row = np.hstack([-(S[(j - i2) % P]) * (T[m] - sup)[None] for i2 in on] + [S[(j - i2) % P] for i2 in on]); k = ~rel[m]
                            R += [row[k], -row[k]]; b += [hi - y[k], y[k] - lo]
                        R.append(np.hstack([-np.eye(nv) * (308.15 - sup), np.eye(nv)])); b.append(np.zeros(nv))
                        # soft band: 60 kW per K and zone, far above any energy saving
                        A = np.vstack(R); nr = len(A) - nv; sl_ = np.vstack([-np.eye(nr), np.zeros((nv, nr))])
                        c = np.concatenate([np.full(nv, E / 3.5 * max(mix - sup, 0) + fan), np.ones(nv), np.full(nr, 2e4)])
                        r = linprog(c, A_ub=np.hstack([A, sl_]), b_ub=np.concatenate(b), bounds=[(FL, CAP)] * nv + [(0, None)] * (nv + nr), method='highs')
                        if r.success and (bst is None or r.fun / P < bst): bst = r.fun / P
                    res[name] = bst if bst is not None else np.inf
                if rel[m].all(): continue
                w = min(res, key=res.get); pick[w] += 1; tot += res['on']; best += res[w]; bh[h][0] += res['on']; bh[h][1] += res[w]
                for q in res: fixed[q] += min(res[q], 1e9)
    print(f"{tag:30s} best pattern saves {100*(1-best/tot):5.2f}% of 8-19 h energy | picks {dict(pick)} | always that pattern: " + ' '.join(f"{q} {100*(1-v/tot):+.1f}" for q, v in fixed.items()) + ' | by hour ' + ' '.join(f"{h}h {100*(1-b/a):.0f}" for h, (a, b) in sorted(bh.items())), flush=True)
