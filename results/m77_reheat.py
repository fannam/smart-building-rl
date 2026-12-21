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
        w = p.last_flow[group]; back = float(np.sum(w * temp) / max(np.sum(w), 1e-9)); r = plan["recirc"]; s = plan["supply"][0]
        mixed = r * back + (1 - r) * outside; air = plan["conductance"]
        chill = float(air.sum()) * max(mixed - s, 0.0) / p.COOLING_COP
        coil = plan["coil"]; low_s = np.maximum(low - s, 0.0)                     # heat needed only to warm this air to the zone's lower limit
        undo = float(np.sum(np.minimum(coil, air * low_s))) if mixed > s + 0.1 else 0.0
        rec.append((chill * p.ELECTRIC_WEIGHT, float(coil.sum()), undo))
    return plan
p._dispatch = disp
for t in range(int(sys.argv[2])):
    obs, *_ = env.step(san(p.get_action(obs)))
R = np.array(rec).sum(0)
print(f"{sys.argv[1]}: in gas-equivalent W summed over handler-steps: chiller {R[0]:.3g}, reheat {R[1]:.3g}; reheat that only re-warms chilled air {R[2]:.3g} "
      f"= {100 * R[2] / (R[0] + R[1]):.1f}% of chiller + reheat")
