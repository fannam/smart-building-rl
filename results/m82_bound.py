"""Dec 19, offline study only: lower bound on one working day's energy from the simulator's own heat matrices (linear programme per zone).

Periodic weekday (the logged day repeated), zone heat as free variables, no damper floor: every real controller costs more.
  track   zones held at their limit 06-19 after the best common lead (what HBD does)
  free    any heat at any hour, zones inside the band 06-19 (timing and storage)
  gone    free + a zone is released when its last occupant leaves (perfect sensing)
  all     free + a zone is conditioned only while somebody is in it (knows the future)
"""
import sys, time, numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
from sbx import paths
from sbx.env import load_env
from sbx.analytical.oracle.day import _scenario_path
key, day = sys.argv[1], int(sys.argv[2]); BL = 3           # 15-minute blocks
d = np.load('results/m81_ledger/' + key.replace('/', '__') + '.npz')
env, meta, spec = load_env(_scenario_path(key), paths.KIT); env.reset()
B = next(getattr(env, n) for n in ('building', '_building') if hasattr(env, n)); sim = B.simulator; sol = sim._solver; bld = sim.building
import pandas as pd
ts0 = sim.current_timestamp; h = sim._weather_controller.get_air_convection_coefficient(ts0)
lu = sp.linalg.splu(sol.matrix(h), permc_spec='MMD_AT_PLUS_A'); App = np.asarray(sol._applied.todense()); Sen = np.asarray(sol._sensed.todense())
vavs = sim._coupled_vavs; nz = len(vavs); zones = [sim.hvac.get_zones_for_vav(v)[0] for v in vavs]
amb = sol._dirichlet_conductance + sol.ambient_conductance(h)
pos = {c: i for i, c in enumerate(sol._solved)}; ncol = bld.temp.shape[1]; conv = bld._convection_simulator if hasattr(bld, '_convection_simulator') else bld.convection_simulator
R, Cc, V = [], [], []
for z, cvs in bld.room_dict.items():                         # expected value of the random air swaps
    if z in ('exterior_space', 'interior_wall'): continue
    st = {tuple(c) for c in cvs}; D = conv.distance; off = [(a, b) for a in range(-D, D + 1) for b in range(-D, D + 1) if a * a + b * b <= D * D]
    for r, c in st:
        cand = [(r + a, c + b) for a, b in off if (r + a, c + b) in st]; w = conv.p / len(cand); i = pos[r * ncol + c]
        for q in cand:
            j = pos[q[0] * ncol + q[1]]
            R += [i, j, i, j]; Cc += [j, i, i, j]; V += [w, w, -w, -w]
N = len(sol._solved); Sh = sp.identity(N, format='csr') + sp.csr_matrix((V, (R, Cc)), shape=(N, N))
def step(T, M, f):
    x = lu.solve(sol._capacitance_rate[:, None] * T + sol._mass_coupling[:, None] * M + f); return Sh @ x, sol._mass_retained[:, None] * M + sol._mass_gained[:, None] * x, Sen @ x
DAYS = 12; n = 288
print("matrices", N, nz, flush=True); t0 = time.time(); T = np.zeros((N, nz)); M = np.zeros((N, nz)); G = np.zeros((n, nz, nz))
for k in range(DAYS * n):
    T, M, y = step(T, M, App if k < BL else 0 * App[:, :1]); G[k % n] += y          # one-block pulse of 1 W, periodic sum
print(f"responses {time.time()-t0:.0f}s", flush=True)
# the logged day: step s in the log has hour 6 + s/12; day starts 19:00 the evening before
s0 = day * 288 - 132 - 0; hour = (6 + np.arange(s0, s0 + n) / 12) % 24; out = d['out'][s0:s0 + n].astype(float) + 273.15
area = d['area'].astype(float); occ = np.zeros((n, nz)); info = {}
o = B._occupancy if hasattr(B, '_occupancy') else B.occupancy; zid = {}
for z in B.zones: zid[z.zone_id] = z.zone_id
occall = np.zeros((s0 + n, nz)); dt = pd.Timedelta(300, unit='s')
for k in range(s0 + n):
    for j, z in enumerate(zones): occall[k, j] = o.average_zone_occupancy(z, ts0 + k * dt, ts0 + (k + 1) * dt)
occ = occall[s0:s0 + n]
work = (hour >= 6 - 1e-6) & (hour < 19 - 1e-6); gain = sim._internal_gain_w_per_m2 * np.where(work, 1, sim._internal_gain_standby_fraction)
cells = np.array([sum(len(bld.room_dict[z]) for z in sim.hvac.get_zones_for_vav(v)) for v in vavs]) * (bld.cv_size_cm / 100) ** 2
F = gain[:, None] * cells[None] + 70.0 * occ
T = np.full((N, 1), 296.0); M = T.copy(); y0 = np.zeros((n, nz))
for k in range(DAYS * n):
    i = k % n; T, M, y = step(T, M, (App @ F[i])[:, None] + (amb * out[i])[:, None]); y0[i] = y[:, 0]
print(key, 'day', day, f"setup {time.time()-t0:.0f}s zones {nz} CVs {N}; free zone temperature at 06:00 {y0[work][0].mean()-273.15:.1f}, 15:00 {y0[np.argmin(abs(hour-15))].mean()-273.15:.1f} C, outside {out.min()-273.15:.0f}..{out.max()-273.15:.0f}", flush=True)
lo, hi = d['comfort'].astype(float); E = float(d['elec']); nb = n // BL
cool = y0[work].mean() > (lo + hi) / 2; sgn = -1 if cool else 1; lim = hi if cool else lo
ob = out.reshape(nb, BL).mean(1); hb = hour[::BL]; Tz = lim
cost = (E / 3.5 * np.maximum(.7 * Tz + .3 * ob - 285, 0) / (Tz - 285) + E * 200 / .9 * 1.3 / 1207.2 / (Tz - 285)) if cool else (308.15 - .7 * Tz - .3 * ob) / (308.15 - Tz) + E * 200 / .9 * 1.3 / 1207.2 / (308.15 - Tz)
# block-end temperatures: row (block b, zone z) <- heat (block a, zone x)
K = np.zeros((nb, nz, nb, nz))
for a in range(nb): K[:, :, a, :] = G[((np.arange(nb) - a) * BL + BL - 1) % n]
A = K.reshape(nb * nz, nb * nz); y0b = y0[BL - 1::BL]
wb = (hb >= 6 - 1e-6) & (hb < 19 - 1e-6); start = np.zeros(nb, bool); start[np.flatnonzero(wb)[0] - 1] = True
ocb = occ.reshape(nb, BL, nz).max(1) > 0
seen_later = np.array([[ocb[b:, j].any() for j in range(nz)] for b in range(nb)]); any_day = ocb.any(0); one = hb >= 13
need = wb | start; masks = {'free': np.repeat(need[:, None], nz, 1)}
masks['gone'] = masks['free'] & np.where(any_day[None], seen_later, ~one[:, None] | ~wb[:, None])
nxt = np.vstack([ocb[1:], ocb[:1]]); masks['all'] = ocb | nxt & False
def solve(mask, bounds=None, eq=False):
    rows = mask.ravel(); sg = sgn
    Aub = -sg * sg * A[rows] if False else -A[rows]             # heating: y0 + A q >= lim ; cooling: y0 - A q <= lim
    bub = (y0b.ravel() - lim)[rows] * (1 if not cool else -1) * 1.0
    r = linprog(np.repeat(cost, nz), A_ub=Aub, b_ub=bub, bounds=bounds or (0, None), method='highs'); return r
res = {}
for name in ('free', 'gone', 'all'):
    t0 = time.time(); r = solve(masks[name]); res[name] = r; print(f'   lp {name} {time.time()-t0:.0f}s', flush=True)
best = None
for lead in (0.5, 1, 1.5, 2, 3, 4, 6):                          # track: temperature at the limit all day, heat only from 06 - lead
    can = wb | ((hb >= 6 - lead - 1e-6) & (hb < 6)); ub = np.repeat(np.where(can, None, 0), nz); rows = np.repeat(need[:, None], nz, 1).ravel(); dayrows = np.repeat(wb[:, None], nz, 1).ravel()
    t0 = time.time(); idx = np.flatnonzero(np.repeat(can, nz)); c = np.repeat(cost, nz)[idx]; sub = A[:, idx]; big = 10 * cost.max()
    # penalise going inside the band during the day: minimise cost + big * overshoot is approximated by requiring overshoot <= 0.05 K after 06:30
    late = np.repeat((wb & (hb >= 6.5))[:, None], nz, 1).ravel(); y = y0b.ravel(); sgc = 1 if not cool else -1
    Aub = np.vstack([-sub[rows]]); bub = (sgc * (y - lim))[rows]
    nat = sgc * (y - lim)                                         # where gains alone keep the zone inside, overshoot is allowed
    r = linprog(c, A_ub=Aub, b_ub=bub, bounds=(0, None), method='highs')
    if r.success and (best is None or r.fun < best[0]): best = (r.fun, lead)
    if r.success: print(f"   heat only from 06:00 - {lead} h: {r.fun*BL:.4g}", flush=True)
base = res['free'].fun
q = res['free'].x.reshape(nb, nz).sum(1)
print('   ' + ' | '.join(f"{k} {100*(1-r.fun/best[0]):+.1f}%" if r.success else f"{k} {r.message[:40]}" for k, r in res.items()), f"(saving vs best lead {best[1]} h)")
act = 0.0
for i, m in enumerate(d['members']):
    m = m[m >= 0]; a = d['ahu'][s0:s0 + n, i].astype(float); on = a[:, 0] > 0; g = d['g'][s0:s0 + n][:, m].astype(float); t = d['est'][s0:s0 + n][:, m]; tot = np.maximum(g.sum(1), 1e-9)
    mix = a[:, 3] * (g * t).sum(1) / tot + (1 - a[:, 3]) * out
    act += (on * (tot * np.maximum(mix - a[:, 2], 0) / 3.5 * E + tot / 1207.2 * np.maximum(a[:, 1], 200) / .9 * (2 - a[:, 3]) * E + d['coil'][s0:s0 + n][:, m].sum(1))).sum()
print(f"   p20's own plan that day costs {act:.4g} (free optimum {base*BL:.4g}: {100*(1-base*BL/act):.1f}% below)")
np.savez('results/m82_' + key.replace('/', '__') + f'_{day}.npz', q=res['free'].x.reshape(nb, nz), hb=hb, cost=cost, y=(y0b.ravel() + sgn * A @ res['free'].x).reshape(nb, nz))
