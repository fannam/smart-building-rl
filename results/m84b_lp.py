"""Dec 19, offline study only: the cheapest possible working day with the plant's real limits, against what p20 spent (see PLAN.md).

Variables per zone and 15-minute block: air conductance g and coil heat c; supply air 12 C when cooling, mixed air when heating.
Limits: comfort band 06-19, floor flow (63 l/s a zone) while the handlers run (06-19), discharge <= 35 C, flow <= what 450 Pa gives.
Handlers may be off at any time outside 06-19 and, in `nofloor`, zone by zone at any time (impossible in the plant).
  hold  no zone is ever released      gone  released when its last occupant leaves (perfect sensing)      all  also before its first arrival
"""
import sys, numpy as np
from scipy.optimize import linprog
key, day = sys.argv[1], int(sys.argv[2]); tag = key.replace('/', '__')
z = np.load(f'results/m84/{tag}_{day}.npz'); d = np.load(f'results/m81_ledger/{tag}.npz')
G, y0, occ, out, hour, s0, BL = z['G'].astype(float), z['y0'], z['occ'], z['out'], z['hour'], int(z['s0']), int(z['BL'])
n, nz = y0.shape; nb = n // BL; lo, hi = d['comfort'].astype(float); E = float(d['elec']); hb = hour[::BL]; ob = out.reshape(nb, BL).mean(1)
A = np.zeros((nb, nz, nb, nz))
for a in range(nb): A[:, :, a, :] = G[((np.arange(nb) - a) * BL + BL - 1) % n]
A = A.reshape(nb * nz, nb * nz); y = y0[BL - 1::BL].ravel()
wb = (hb >= 6 - 1e-6) & (hb < 19 - 1e-6); first = np.flatnonzero(wb)[0]; need = wb.copy(); need[first - 1] = True
work = np.repeat(wb, nz); free = y.reshape(nb, nz)[wb].mean(); cooling = free > (lo + hi) / 2; AW = 1207.2
ocb = occ.reshape(nb, BL, nz).max(1) > 0; later = np.array([ocb[b:].any(0) for b in range(nb)]); came = ocb.any(0)
M = {'hold': np.repeat(need[:, None], nz, 1)}; M['gone'] = M['hold'] & np.where(came, later, (hb < 13)[:, None]); M['all'] = ocb.copy(); M['all'][:-1] |= ocb[1:] & need[:-1, None]
fan = lambda P: E * P / .9 * 1.3 / AW
FL, CAP = AW * .1 * 2 * np.sqrt(.1), AW * 2 * np.sqrt(450 / 2000.)
oz = np.repeat(ob, nz); ref = hi if cooling else lo; mix = .7 * ref + .3 * oz
sup = np.minimum(mix, 285.) if cooling else np.minimum(mix, 1e9)
chill = E / 3.5 * np.maximum(mix - sup, 0)
# anchor: the free temperature is what p20's real day implies (its own history and weather), not that of an endlessly repeated day
order = sorted(range(nz), key=lambda i: f'VAV_{i + 1}')
Qp = (d['g'][s0:s0 + n].astype(float) * (d['supply'][s0:s0 + n] - d['est'][s0:s0 + n]) + d['coil'][s0:s0 + n])[:, order].reshape(nb, BL, nz).mean(1)
Tp = d['est'][s0 + BL:s0 + n + 1:BL].astype(float)[:, order]; assert len(Tp) == nb
bias = (y + A @ Qp.ravel()).reshape(nb, nz) - Tp; y = Tp.ravel() - A @ Qp.ravel()
def solve(mask, floor=True):
    # net heat = c - g (T - sup); T linearised: the air term uses T = ref except for the released-zone part, where T only raises it
    nv = nb * nz; B = np.hstack([-A * (ref - sup)[None, :], A])              # temperature = y + B [g, c]
    cost = np.concatenate([chill + fan(200), np.ones(nv)])
    lg = np.where(work & floor, FL, 0.); bounds = [(a, CAP) for a in lg] + [(0, None if not cooling else 0)] * nv
    r = mask.ravel(); rel = work & ~r
    rows = [B[r], -B[r], np.hstack([np.diag(-(308.15 - sup)), np.eye(nv)])]; rhs = [hi - y[r], y[r] - lo, np.zeros(nv)]
    s = linprog(cost, A_ub=np.vstack(rows), b_ub=np.concatenate(rhs), bounds=bounds, method='highs')
    if not s.success:                                                            # let the band's far side go (forced cold or warm air)
        k = 0 if cooling else 1; s = linprog(cost, A_ub=np.vstack([rows[k], rows[2]]), b_ub=np.concatenate([rhs[k], rhs[2]]), bounds=bounds, method='highs'); s.message = 'one-sided'
    return s, B
act = {}; tot_ = np.zeros(n)
for i, m in enumerate(d['members']):
    m = m[m >= 0]; a = d['ahu'][s0:s0 + n, i].astype(float); on = a[:, 0] > 0; g = d['g'][s0:s0 + n][:, m].astype(float); t = d['est'][s0:s0 + n][:, m]; tt = np.maximum(g.sum(1), 1e-9)
    mx = a[:, 3] * (g * t).sum(1) / tt + (1 - a[:, 3]) * out
    tot_ += on * (tt * np.maximum(mx - a[:, 2], 0) / 3.5 * E + tt / AW * np.maximum(a[:, 1], 200) / .9 * (2 - a[:, 3]) * E + d['coil'][s0:s0 + n][:, m].sum(1))
act = tot_.sum(); line = []
hrs = lambda v: [round(float(v[(hb >= a) & (hb < b)].sum() / act * 100), 1) for a, b in ((19, 24), (0, 4), (4, 6), (6, 9), (9, 13), (13, 16), (16, 19))]
print(f"anchored (bias removed {bias.mean():+.2f} K, in the day {bias[wb].mean():+.2f}) {key} day {day}: {'cooling' if cooling else 'heating'}, outside {out.min()-273.15:.0f}..{out.max()-273.15:.0f} C; p20 = 100, by 19-24/0-4/4-6/6-9/9-13/13-16/16-19 h {hrs(tot_.reshape(nb, BL).sum(1))}")
for name, mask, fl in (('hold', M['hold'], True), ('gone', M['gone'], True), ('all', M['all'], True), ('gone nofloor', M['gone'], False)):
    s, B = solve(mask, fl)
    if s.x is None: print('   ', name, s.message); continue
    c = (s.x * np.concatenate([chill + fan(200), np.ones(nb * nz)])).reshape(2, nb, nz).sum((0, 2)) * BL
    print(f"    {name:13s} {100*c.sum()/act:6.1f}  by hour {hrs(c)} {'' if 'one' not in s.message else '(one-sided band)'}", flush=True)
