import json, sys, numpy as np, collections
from sbx import paths
from sbx.env import Sanitizer, load_env
from sbx.analytical.controller.hbd_warmup import WarmupHBD
from sbx.analytical.oracle.day import _scenario_path
env, meta, spec = load_env(_scenario_path(sys.argv[1]), paths.KIT); obs, _ = env.reset()
p = WarmupHBD(meta, spec, json.load(open('results/m54_warmup/params/w7.json'))['params']); san = Sanitizer(spec)
rooms = [z.replace('VAV_', 'room_') for z in p.zones]; occ_l, st = [], []
for t in range(int(sys.argv[2])):
    a = p.get_action(obs)
    st.append(dict(rel=p.released.copy() if p.leaving else np.zeros(p.nz, bool), nhat=np.array(getattr(p, 'nhat', np.zeros(p.nz)), float).copy(),
                   blocked=np.array(getattr(p, 'blocked', np.zeros(p.nz, bool))).copy(), suspect=p.suspect.copy(), noisy=p.noisy.copy(),
                   unsure=bool(p.unsure), trusted=bool(p.trusted()), leaving=bool(p.leaving), day_off=bool(p.day_off), dead=bool(p.sense_dead)))
    obs, *_ = env.step(san(a))
    z = env.get_reward_info_and_response()[0].zone_reward_infos; occ_l.append(np.array([z[q].average_occupancy for q in rooms]))
occ = np.array(occ_l); why = collections.Counter(); ex = []
for t in range(1, len(occ) - 4):
    for zz in np.flatnonzero((occ[t - 1] > 0) & (occ[t] == 0)):
        if occ[t:t + 24, zz].any(): continue
        r = next((k for k in range(t, min(t + 72, len(st))) if st[k]['rel'][zz]), 10 ** 9)
        if r - t <= 4: continue
        s = st[t + 4]; h = ((t + 72) % 288) / 12
        key = ("not trusted" if not s['trusted'] else "unsure" if s['unsure'] else "noisy" if s['noisy'][zz] else
               "blocked" if s['blocked'][zz] else "suspect" if s['suspect'][zz] else f"tracker count {s['nhat'][zz]:.0f}")
        why[key] += 1; ex.append((round(h, 2), zz, key, (min(r, 10**6) - t) / 12, s['leaving'], s['dead']))
print(sys.argv[1], "late releases (> 4 steps) by the tracker state 4 steps after the zone emptied:", dict(why)); print("  examples (hour, zone, state, delay h, leaving, dead):", ex[:12])
