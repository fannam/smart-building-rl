import json, sys, numpy as np
from sbx import paths
from sbx.env import Sanitizer, load_env
from sbx.analytical.controller.hbd_warmup import WarmupHBD
from sbx.analytical.oracle.day import _scenario_path
env, meta, spec = load_env(_scenario_path(sys.argv[1]), paths.KIT); obs, _ = env.reset()
p = WarmupHBD(meta, spec, json.load(open('results/m54_warmup/params/w7.json'))['params']); san = Sanitizer(spec)
rooms = [z.replace('VAV_', 'room_') for z in p.zones]; occ_l, T_l = [], []
for t in range(int(sys.argv[2])):
    T_l.append(p._zone_temperatures(obs)); a = p.get_action(obs); obs, *_ = env.step(san(a))
    z = env.get_reward_info_and_response()[0].zone_reward_infos; occ_l.append(np.array([z[q].average_occupancy for q in rooms]))
occ, T = np.array(occ_l), np.array(T_l)
dT = np.diff(T, axis=0)                     # dT[i] = T seen at decision i+1 minus at decision i
# For each departure (zone empties during step t), the zone's temperature change seen between decisions i and i+1,
# relative to the median of the other zones, for i = t .. t+4.
res = {L: [] for L in range(0, 5)}
for t in range(1, len(occ) - 6):
    for zz in np.flatnonzero((occ[t - 1] > 0) & (occ[t] == 0)):
        for L in res:
            row = dT[t + L]; res[L].append(row[zz] - np.median(np.delete(row, zz)))
print(sys.argv[1], "departing zone's temperature change vs the others (K), by decisions after the step it emptied:")
for L, v in res.items():
    v = np.array(v); print(f"   change between decision t+{L} and t+{L+1}: mean {v.mean():+.4f}  median {np.median(v):+.4f}  share < 0: {np.mean(v < 0):.2f}  (n={len(v)})")
