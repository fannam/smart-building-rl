"""Dec 19, offline study only (setup for m90_lp.py; causal 24 h response, no repeated day): lower bound on one working day's energy from the simulator's own heat matrices (linear programme per zone).

Periodic weekday (the logged day repeated), zone heat as free variables, no damper floor: every real controller costs more.
  track   zones held at their limit 06-19 after the best common lead (what HBD does)
  free    any heat at any hour, zones inside the band 06-19 (timing and storage)
  gone    free + a zone is released when its last occupant leaves (perfect sensing)
  all     free + a zone is conditioned only while somebody is in it (knows the future)
"""
import os; os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
import sys, time, numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
from sbx import paths
from sbx.env import load_env
from sbx.analytical.oracle.day import _scenario_path
key, day = sys.argv[1], int(sys.argv[2]); BL = 3           # 15-minute blocks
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
n = 288; T = np.zeros((N, nz)); M = np.zeros((N, nz)); G = np.zeros((n, nz, nz))
for k in range(n):
    T, M, G[k] = step(T, M, App if k < BL else 0 * App[:, :1])            # 1 W for one block, then nothing
o = B._occupancy if hasattr(B, '_occupancy') else B.occupancy; dt = pd.Timedelta(300, unit='s'); K = 2760
occ = np.array([[o.average_zone_occupancy(z, ts0 + k * dt, ts0 + (k + 1) * dt) for z in zones] for k in range(K)])
cells = np.array([sum(len(bld.room_dict[z]) for z in sim.hvac.get_zones_for_vav(v)) for v in vavs]) * (bld.cv_size_cm / 100) ** 2
np.savez('results/m90/resp_' + key.replace('/', '__'), G=G.astype(np.float32), occ=occ.astype(np.float32), cells=cells, BL=BL); print(key, 'done', nz, N)
