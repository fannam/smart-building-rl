"""Why on/off costs more: per handler late in the day, loads, pressures, overshoot and temperature after the off step (phoenix_4)."""
import json, sys, numpy as np
from sbx import paths
from sbx.env import Sanitizer, load_env
from sbx.analytical.controller.hbd_duty import DutyHBD
from sbx.analytical.oracle.day import _scenario_path
key, arm = sys.argv[1], sys.argv[2]
P = json.load(open('results/m86_duty/params/r85.json'))['params']
if arm == 'base': P['duty'] = {'released': 2.0}
env, meta, spec = load_env(_scenario_path(key), paths.KIT); obs, _ = env.reset(); p = DutyHBD(meta, spec, P); san = Sanitizer(spec)
L = []; od = p._dispatch
def dp(group, temp, low, high, load, mass, outside, water, max_flow, engaged):
    q = od(group, temp, low, high, load, mass, outside, water, max_flow, engaged); h = (6 + p.k / 12) % 24
    if 15 <= h < 18.9:
        gone = p.released[group]; g = q['conductance'] * q['run']; Q = g * (temp - q['supply']) - q['coil'] * q['run']
        back = (g * temp).sum() / max(g.sum(), 1e-9); mix = q['recirc'] * back + (1 - q['recirc']) * outside; s = q['supply'][0]
        chill = g.sum() * max(mix - s, 0) / 3.5 * q['run']; fan = g.sum() / 1207.2 * max(q['pressure'], 200) / .9 * (2 - q['recirc']) * q['run']
        L.append((p.k, int(group[0]), q['run'], gone.mean(), q['pressure'], s - 273.15, chill + fan, Q[~gone].sum(), Q[gone].sum(), (high - temp)[~gone].min() if (~gone).any() else np.nan, p.over_high[group][~gone].max() if (~gone).any() else np.nan, (~gone).sum()))
    return q
p._dispatch = dp
for t in range(732):
    obs, *_ = env.step(san(p.get_action(obs)))
np.save(f'results/m87_{arm}.npy', np.array(L, float))
