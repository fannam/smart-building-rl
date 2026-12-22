"""Dec 19, offline study only: the cheapest possible single day (19:00 the evening before to 19:00), Mondays and deep cold included.

Better than m84b_lp.py: the past is fixed (causal response, no repeated day), the air term uses each zone's own temperature (solved
again around the last solution; net zone heat is the variable, so temperatures are exact), discomfort is priced as the reward does (expected share of the people present) for both sides,
and the floor flow applies only where p20's handlers ran. Optimistic for the optimum: fan at 200 Pa, no coil or boiler limit.
  gone  zones released when their last occupant leaves (perfect sensing)      all  also knows each zone's first arrival
    python results/m90_lp.py building_train_8/fairbanks_8 1 8 9
"""
import sys
import numpy as np
import scipy.sparse as sp_
from scipy.optimize import linprog

import os
CAPT = os.environ.get('CAPT')            # hold zones at or below their limit + CAPT K (heating): what sharing heat between zones is worth
key, tag = sys.argv[1], sys.argv[1].replace('/', '__')
z, d = np.load(f'results/m90/resp_{tag}.npz'), np.load(f'results/m90/ledger_{tag}.npz')
kit = np.load(f'results/m76_kit/WarmupHBD@n_eos/{tag}.npz')
G, BL, n, AW = z['G'].astype(float), int(z['BL']), 288, 1207.2
nz = G.shape[1]; nb = n // BL; E = float(d['elec']); lo, hi = d['comfort'].astype(float)
order = sorted(range(nz), key=lambda i: f'VAV_{i + 1}')                      # the simulator sorts zone names as text
assert np.corrcoef(d['area'].astype(float)[order], z['cells'])[0, 1] > .999
assert np.allclose(d['reward'], kit['reward'][:len(d['reward'])], atol=1e-6)     # the trace is the evaluated p20 run
A = np.zeros((nb, nz, nb, nz))
for a in range(nb):
    for b in range(a, nb):
        A[b, :, a, :] = G[(b - a) * BL + BL - 1]
A = A.reshape(nb * nz, nb * nz)
fan200 = E * 200 / .9 * 1.3 / AW
FL, CAP = AW * .2 * np.sqrt(.1), AW * 2.0

for day in map(int, sys.argv[2:]):
    s0 = day * 288 - 132; sl = slice(s0, s0 + n)
    hour = (6 + np.arange(s0, s0 + n) / 12) % 24; hb = hour[::BL]; out = d['out'][sl].astype(float) + 273.15
    To = np.repeat(out.reshape(nb, BL).mean(1), nz)
    g, c, sp, te = (d[k][sl].astype(float) for k in ('g', 'coil', 'supply', 'est'))
    Qp = (g * (sp - te) + c)[:, order].reshape(nb, BL, nz).mean(1)
    Tp = d['est'][s0 + BL:s0 + n + 1:BL].astype(float)[:, order]; y = Tp.ravel() - A @ Qp.ravel()
    # p20's energy (fuel-equivalent W) and its discomfort in the same unit
    en, fan = np.zeros(n), np.zeros(n); on_z = np.zeros((n, nz))
    for i, m in enumerate(d['members']):
        m = m[m >= 0]; a = d['ahu'][sl, i].astype(float); on = a[:, 0] > 0; gg = g[:, m]; tt = np.maximum(gg.sum(1), 1e-9)
        mx = a[:, 3] * (gg * te[:, m]).sum(1) / tt + (1 - a[:, 3]) * out
        f = on * tt / AW * np.maximum(a[:, 1], 200) / .9 * (2 - a[:, 3]) * E
        en += on * (tt * np.maximum(mx - a[:, 2], 0) / 3.5 * E + c[:, m].sum(1)) + f; fan += f; on_z[:, m] = on[:, None]
    comf = -np.abs(kit['comfort'][sl]).astype(float); unit = (-(kit['reward'][sl] - comf)).sum() / en.sum()      # reward per W
    p20 = en.sum() - comf.sum() / unit
    wb = (hb >= 6 - 1e-6) & (hb < 19 - 1e-6); need = wb.copy(); need[np.flatnonzero(wb)[0] - 1] = True; need[np.flatnonzero(wb)[-1]] = False
    occ = z['occ'][sl].reshape(nb, BL, nz).max(1) > 0; later = np.array([occ[b:].any(0) for b in range(nb)]); came = occ.any(0)
    if not came.any():
        print(f'{key} day {day}: nobody came (holiday), skipped'); continue
    M = {'gone': np.repeat(need[:, None], nz, 1) & np.where(came, later, (hb < 13)[:, None])}
    M['all'] = occ & need[:, None]; M['all'][:-1] |= occ[1:] & need[:-1, None]
    floor = (np.repeat(wb, nz) * on_z[:, order].reshape(nb, BL, nz).min(1).ravel()) * FL
    cooling = (Qp[wb].sum() < 0) and c.sum() < 1.0
    hrs = lambda v: [round(float(v[(hb >= p) & (hb < q)].sum() / p20 * 100), 1) for p, q in ((19, 24), (0, 4), (4, 6), (6, 9), (9, 13), (13, 19))]
    per = lambda v: v.reshape(nb, BL).sum(1)
    print(f"{key} day {day} ({'MTWTFSS'[int(kit['weekday'][day * 288 + 60])]}) outside {out.min() - 273.15:.0f}..{out.max() - 273.15:.0f} C, zones at 04:00 {Tp[np.argmin(abs(hb - 4))].mean() - 273.15:.1f} C: "
          f"p20 = 100 (discomfort {-100 * comf.sum() / unit / p20:.1f}, fan {100 * fan.sum() / p20:.1f}); energy by 19-24/0-4/4-6/6-9/9-13/13-19 h {hrs(per(en))}", flush=True)
    KN = np.array([0., 763., 1200., 1700., CAP]); FS = fan200 * (KN[1:] ** 3 - KN[:-1] ** 3) / 763. ** 2 / np.diff(KN); FS[0] = fan200      # fan: pressure rises with flow
    fan_of = lambda g_: fan200 * g_ * np.maximum(1., (g_ / 763.) ** 2)
    def true(q, mask, price_):
        """Exact cost of a net-heat plan: least airflow that delivers it, air at the zones' own temperatures."""
        T = y + A @ q
        if cooling: g_ = np.maximum(floor, np.maximum(-q, 0) / np.maximum(T - 285., .5)); e = g_ * E / 3.5 * np.maximum(.7 * T + .3 * To - 285., 0) + fan_of(g_)
        else:
            v = .3 * np.maximum(T - To, 0); g_ = np.maximum(np.maximum(floor, q / np.maximum(308.15 - T, .5)), np.where(q < -1., -q / np.maximum(v, .3), 0)); e = np.maximum(q + g_ * v, 0) + fan_of(g_)
        dis = (np.maximum(T - hi, 0) if cooling else np.maximum(lo - T, 0)) * mask.ravel() * price_
        big = np.maximum(g_ - CAP, 0).sum() * 100.                              # beyond the plant: never worth it
        return (e.sum() + dis.sum() + big) * BL, T, g_, e, dis
    nv = nb * nz; ni = int(np.flatnonzero(need)[0]); near = np.repeat(np.arange(nb) >= 0, nz)
    for name, mask in M.items():
        if name not in os.environ.get('ONLY', 'gone all'): continue
        price = np.repeat(.12 / np.maximum(mask.sum(1), 1) / unit, nz); r = mask.ravel(); nr = int(r.sum())
        q0 = np.minimum(Qp.ravel(), 0) if cooling else Qp.ravel().copy(); cur = true(q0, mask, price); start = cur[0]; q = q0; D = 3.0; S, I0 = sp_.csr_matrix, sp_.identity; used = 0
        for it in range(14):
            T = cur[1]; ns = len(FS); Z = S((nv, nr)); Gs = [I0(nv)] * ns
            if cooling: air = E / 3.5 * np.maximum(.7 * T + .3 * To - 285., 0); span = np.maximum(T - 285., .5); cq = np.zeros(nv)
            else: air = .3 * np.maximum(T - To, 0); span = np.maximum(308.15 - T, .5); cq = np.ones(nv)
            sg = 1 if cooling else -1
            rows = [sp_.hstack([S(sg * A[r]), S((nr, nv * ns)), -I0(nr)]), sp_.hstack([S(A), S((nv, nv * ns)), Z]), sp_.hstack([S(-A), S((nv, nv * ns)), Z]),
                    sp_.hstack([-sg * I0(nv)] + [-sp_.diags(span)] * ns + [Z])]
            rhs = [(hi - y[r]) if cooling else (y[r] - lo), T + D - y, y - T + D, np.zeros(nv)]
            if CAPT and not cooling:
                top = np.maximum(lo + float(CAPT), np.maximum(Tp.ravel(), y)) - y
                rows.append(sp_.hstack([S(A), S((nv, nv * ns)), Z])); rhs.append(np.maximum(top, T - y))
            if not cooling: rows.append(sp_.hstack([-I0(nv)] + [-sp_.diags(air)] * ns + [Z])); rhs.append(np.zeros(nv))
            bd = [(None, 0 if cooling else None)] * nv + [(f, KN[1]) for f in floor] + [(0, KN[k + 1] - KN[k]) for k in range(1, ns) for _ in range(nv)] + [(0, None)] * nr
            s = linprog(np.concatenate([cq] + [air + f for f in FS] + [price[r]]), A_ub=sp_.vstack(rows).tocsr(), b_ub=np.concatenate(rhs), method='highs', bounds=bd)
            if s.x is None: print('   ', name, s.message, flush=True); break
            new = true(s.x[:nv], mask, price); used += 1
            if new[0] < cur[0]:
                gain = (cur[0] - new[0]) / p20; q, cur = s.x[:nv], new
                if gain < 2e-4: break
            else:
                D *= .4
                if D < .1: break
        t, T, g_, e, dis = cur
        print(f"    {name:5s} p20's own heat plan in this model {100 * start / p20:6.1f} -> best {100 * t / p20:6.1f}  (strategy worth {100 * (1 - t / start):.1f}%; discomfort {100 * dis.sum() * BL / p20:.1f}, fan {100 * fan_of(g_).sum() * BL / p20:.1f})  energy by hour {hrs(e.reshape(nb, nz).sum(1) * BL)}  passes {used}, last window {D:.2f} K", flush=True)
        np.savez(f'results/m90/best_{tag}_{day}_{name}{"_cap" if CAPT else ""}', T=T.reshape(nb, nz), g=g_.reshape(nb, nz), q=q.reshape(nb, nz), hb=hb, Tp=Tp, Qp=Qp, en=per(en), e=e.reshape(nb, nz).sum(1) * BL, mask=mask, p20=p20)
