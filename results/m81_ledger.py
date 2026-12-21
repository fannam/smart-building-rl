"""Dec 19: full per-zone log of p20 (n_eos) on one scenario: temperatures, limits, flows, coils, supply; for the waste ledger and the optimiser."""
import json, sys, numpy as np
from sbx import paths
from sbx.env import Sanitizer, load_env
from sbx.analytical.controller.hbd_warmup import WarmupHBD
from sbx.analytical.oracle.day import _scenario_path
key, steps = sys.argv[1], int(sys.argv[2])
env, meta, spec = load_env(_scenario_path(key), paths.KIT); obs, _ = env.reset()
p = WarmupHBD(meta, spec, json.load(open('results/m54_warmup/params/n_eos.json'))['params']); san = Sanitizer(spec)
nz, na = p.nz, len(p.members); L = {k: [] for k in ('est','low','high','released','g','coil','supply','ahu','now','out','hour','reward','water')}
cur = {}
ot, od = p._targets, p._dispatch
def tg(o, est, hour, day):
    r = ot(o, est, hour, day); cur.update(est=est.copy(), low=np.array(r[0]), high=np.array(r[1]), now=r[2], hour=hour, g=np.zeros(nz), coil=np.zeros(nz), supply=np.zeros(nz), ahu=np.zeros((na, 4)), out=p._outside_c(o)); return r
def dp(group, temp, low, high, load, mass, outside, water, max_flow, engaged):
    q = od(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
    i = next(j for j, m in enumerate(p.members) if m[0] == group[0]); cur['water'] = water
    if q['run']:
        cur['g'][group] = q['conductance']; cur['coil'][group] = q['coil']; cur['supply'][group] = q['supply']
        cur['ahu'][i] = (1, q['pressure'], q['supply'][0], q['recirc'])
    return q
p._targets, p._dispatch = tg, dp
for t in range(steps):
    a = san(p.get_action(obs)); cur['released'] = np.array(p.released)
    obs, r, *_ = env.step(a); cur['reward'] = r
    for k in L: L[k].append(cur.get(k, 0))
np.savez_compressed('results/m81_ledger/' + key.replace('/', '__'), members=np.array([list(m) + [-1] * (60 - len(m)) for m in p.members]), area=p.area, elec=p.ELECTRIC_WEIGHT, comfort=p.comfort, **{k: np.array(v, dtype=np.float32) for k, v in L.items()})
