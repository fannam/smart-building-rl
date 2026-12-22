"""Dec 21, offline study: is it worth heating zones that sit at the airflow floor above their limit, so that heat leaks to zones that
need above-floor (expensive) air? Daytime 06-19 h in hourly blocks, history fixed at p20's, exact heat response; LP free vs capped at limit + 0.1 K.
    python results/m95_share.py building_train_1/fairbanks_1 4 9"""
import sys, time, numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
key, tag = sys.argv[1], sys.argv[1].replace('/', '__')
z, d = np.load(f'results/m90/resp_{tag}.npz'), np.load(f'results/m90/ledger_{tag}.npz')
G, BL = z['G'].astype(float), int(z['BL']); nz = G.shape[1]; lo = float(d['comfort'][0]); FL = 1207.2 * .2 * np.sqrt(.1); H = 12 // BL
order = sorted(range(nz), key=lambda i: f'VAV_{i + 1}')
for day in map(int, sys.argv[2:]):
    t0 = time.time(); s = day * 288; nh = 13                                         # traces start at 06:00
    R = lambda b: G[b * BL + BL - 1]                                                  # temperature b blocks after a 1 W block
    A = np.zeros((nh, nz, nh, nz))
    for a in range(nh):
        for b in range(a, nh): A[b, :, a, :] = sum(R((b - a) * H + H - 1 - j) for j in range(H))
    A = A.reshape(nh * nz, -1); sl = slice(s, s + nh * 12)
    g, c, su, te = (d[k][sl].astype(float) for k in ('g', 'coil', 'supply', 'est'))
    Qp = (g * (su - te) + c)[:, order].reshape(nh, 12, nz).mean(1); Tp = d['est'][s + 12:s + nh * 12 + 1:12].astype(float)[:, order]
    To = d['out'][sl].astype(float).reshape(nh, 12).mean(1).repeat(nz) + 273.15; y = Tp.ravel() - A @ Qp.ravel(); nv = nh * nz
    held = (d['released'][s + 12:s + nh * 12 + 1:12][:, order] < .5).ravel() & np.repeat(np.arange(nh) < nh - 1, nz)
    low = np.where(held, np.minimum(Tp.ravel(), lo + .05), 0) - y                      # as warm as p20 where p20 holds the zone
    vent, span = .3 * (Tp.ravel() - To), 308.15 - Tp.ravel(); I = sp.identity(nv); r = held
    base = None; out = []
    for name, cap in (('capped', .1), ('free', 15.)):
        top = np.maximum(lo + cap, np.maximum(Tp.ravel(), y + A @ (np.zeros(nv)))) - y
        # q net heat, g airflow: cost = coil = q + g vent >= 0;  q <= g span
        M = sp.vstack([sp.hstack([sp.csr_matrix(-A[r]), sp.csr_matrix((r.sum(), nv))]), sp.hstack([sp.csr_matrix(A), sp.csr_matrix((nv, nv))]),
                       sp.hstack([I, -sp.diags(span)]), sp.hstack([-I, -sp.diags(vent)])]).tocsr()
        x = linprog(np.r_[np.ones(nv), vent], A_ub=M, b_ub=np.r_[-low[r], top, np.zeros(2 * nv)], bounds=[(None, None)] * nv + [(FL, 2414.)] * nv, method='highs-ipm')
        if x.x is None: out.append(f'{name}: {x.message[:40]}'); continue
        T = y + A @ x.x[:nv]; ex = (x.x[nv:] > FL * 1.05)
        out.append(f"{name} {x.fun * nh ** 0 / 1e3:.0f} kW-h (zones above floor {100 * ex.mean():.0f}%, mean over limit {np.clip(T - lo, 0, None)[r].mean():.2f} K)")
        if name == 'capped': base = x.fun
        elif base: out.append(f"SHARING WORTH {100 * (1 - x.fun / base):+.2f}% of daytime heat")
    pc = np.where(1, c, 0).sum() / 12 / 1e3
    print(tag[15:], 'day', day, f'out {To.mean() - 273.15:.0f}C p20 {pc:.0f} |', ' | '.join(out), f'{time.time() - t0:.0f}s', flush=True)
