import json, sys, numpy as np
from sbx import paths
from sbx.env import Sanitizer, load_env
from sbx.analytical.controller.hbd_warmup import WarmupHBD
from sbx.analytical.oracle.day import _scenario_path
env, meta, spec = load_env(_scenario_path(sys.argv[1]), paths.KIT); obs, _ = env.reset()
p = WarmupHBD(meta, spec, json.load(open('results/m54_warmup/params/w7.json'))['params']); san = Sanitizer(spec)
rooms = [z.replace('VAV_', 'room_') for z in p.zones]; occ_l, cnt_l, rel_l = [], [], []
for t in range(int(sys.argv[2])):
    cnt_l.append(float(obs[p.count_col])); a = p.get_action(obs)
    rel_l.append(p.released.copy() if p.leaving else np.zeros(p.nz, bool))
    obs, *_ = env.step(san(a))
    z = env.get_reward_info_and_response()[0].zone_reward_infos; occ_l.append(np.array([z[q].average_occupancy for q in rooms]))
occ, cnt, rel = np.array(occ_l), np.array(cnt_l), np.array(rel_l)
# occ[t] = during step t; cnt[t] = count the policy saw before deciding step t; rel[t] = released when deciding step t
tot = occ.sum(1); lag = [next((d for d in range(0, 6) if t + d < len(cnt) and cnt[t + d] == tot[t]), None) for t in range(len(tot)) if t and tot[t] != tot[t-1]]
print("steps until the policy's count shows a change in the true total:", np.bincount([l for l in lag if l is not None]).tolist())
d = []
for t in range(1, len(occ)):
    for zz in np.flatnonzero((occ[t - 1] > 0) & (occ[t] == 0)):
        if occ[t:, zz].sum() and occ[t:t + 24, zz].any(): continue           # comes back soon: not a last departure
        r = next((k for k in range(t, min(t + 72, len(rel))) if rel[k, zz]), None)
        d.append(None if r is None else r - t)
print("last departures:", len(d), "release delay in steps (decision step minus the step the zone emptied):", np.bincount([x for x in d if x is not None]).tolist(), "not within 6 h:", sum(x is None for x in d))
