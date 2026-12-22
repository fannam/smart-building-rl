"""Dec 21, offline study (split of the gap to p20): is it worth heating zones that sit at the airflow floor above their limit, so that heat leaks to zones that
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
    # p20's own heat priced by the same model, then the optimum with one freedom at a time
    q0 = Qp.ravel(); g0 = d['g'][sl].astype(float)[:, order].reshape(nh, 12, nz).mean(1).ravel(); c0 = c[:, order].reshape(nh, 12, nz).mean(1).ravel()
    m0 = np.maximum(np.maximum(FL, q0 / span), 0); mod = np.maximum(q0 + m0 * vent, 0); hr = lambda v: np.round(v.reshape(nh, nz).sum(1) / 1e3).astype(int)
    print(tag[15:], 'day', day, f'out {To.mean() - 273.15:.0f}C | p20 coil measured {c0.sum() / 1e3:.0f}, same heat in the model {mod.sum() / 1e3:.0f}')
    res = {}
    for name in ('held', 'released', 'T=p20', 'both', 'lim'):
        bq = [(None, None)] * nv; lw = low.copy()
        if name == 'held': bq = [(None, None) if h else (v, v) for h, v in zip(held, q0)]          # only held zones may change
        if name == 'released': bq = [(v, v) if h else (None, None) for h, v in zip(held, q0)]; lw = np.minimum(low, y * 0 + (Tp.ravel() - y) - .02)
        if name == 'T=p20': lw = np.where(held, Tp.ravel(), 0) - y                                  # held zones exactly as warm as p20's
        if name == 'lim': lw = np.where(held, lo, 0) - y
        M = sp.vstack([sp.hstack([sp.csr_matrix(-A[r]), sp.csr_matrix((r.sum(), nv))]), sp.hstack([I, -sp.diags(span)]), sp.hstack([-I, -sp.diags(vent)])]).tocsr()
        x = linprog(np.r_[np.ones(nv), vent], A_ub=M, b_ub=np.r_[-lw[r], np.zeros(2 * nv)], bounds=bq + [(0 if name == 'released' and h else FL * (g0[k] > 1), 2414.) for k, h in enumerate(held)], method='highs-ipm')
        if x.x is None: print('   ', name, x.message[:50]); continue
        co = x.x[:nv] + x.x[nv:] * vent; res[name] = co
        print(f"    {name:9s} {100 * (1 - co.sum() / mod.sum()):+.1f}% of p20 in the model; saved in held zones {(mod - co)[held].sum() / 1e3:+.0f}, released {(mod - co)[~held].sum() / 1e3:+.0f} kWh; by hour from 06: {hr(mod - co)}")
    print('    p20 above limit, held zones, by hour:', np.round([np.mean((Tp - lo)[k][held.reshape(nh, nz)[k]]) if held.reshape(nh, nz)[k].any() else np.nan for k in range(nh)], 2), ' heat by hour', hr(mod), 'released zones', (~held).reshape(nh, nz).sum(1))
