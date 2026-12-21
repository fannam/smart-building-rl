import json, sys, numpy as np
from sbx import paths
from sbx.env import Sanitizer, load_env
from sbx.analytical.controller.hbd_warmup import WarmupHBD
from sbx.analytical.oracle.day import _scenario_path
env, meta, spec = load_env(_scenario_path(sys.argv[1]), paths.KIT); obs, _ = env.reset()
p = WarmupHBD(meta, spec, json.load(open('results/m54_warmup/params/w7.json'))['params']); san = Sanitizer(spec)
orig = p._dispatch; rec = []
def disp(group, temp, low, high, load, mass, outside, water, max_flow, engaged):
    plan = orig(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
    if plan["run"]:
        w = p.last_flow[group]; back = float(np.sum(w * temp) / max(np.sum(w), 1e-9))
        air = float(plan["conductance"].sum()); r = plan["recirc"]; s = plan["supply"][0]; mixed = r * back + (1 - r) * outside
        rec.append((p.k, air * max(mixed - back, 0.0), air * max(min(back, mixed) - s, 0.0), air * max(back - mixed, 0.0) * (mixed < back), r, outside - 273.15, back - 273.15, s - 273.15))
    return plan
p._dispatch = disp
for t in range(int(sys.argv[2])):
    obs, *_ = env.step(san(p.get_action(obs)))
R = np.array(rec); h = ((R[:, 0] + 72) % 288) / 12
oa, zone = R[:, 1].sum(), R[:, 2].sum()
print(f"{sys.argv[1]}: chiller heat on outdoor air {100 * oa / (oa + zone):.0f}%, on the zones' own heat {100 * zone / (oa + zone):.0f}%;"
      f" recirculation used: median {np.median(R[:, 4]):.2f}; outside median {np.median(R[:, 5]):.1f} C, return {np.median(R[:, 6]):.1f} C, supply {np.median(R[:, 7]):.1f} C")
for a, b in ((0, 6), (6, 9), (9, 12), (12, 16), (16, 19), (19, 24)):
    m = (h >= a) & (h < b); print(f"   {a:2d}-{b:2d} h: share of chiller heat {100 * (R[m, 1].sum() + R[m, 2].sum()) / (oa + zone):4.1f}%, of which outdoor air {100 * R[m, 1].sum() / max(R[m, 1].sum() + R[m, 2].sum(), 1e-9):.0f}%")
