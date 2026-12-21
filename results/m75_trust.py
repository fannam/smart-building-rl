import json, sys, numpy as np
from sbx import paths
from sbx.env import Sanitizer, load_env
from sbx.analytical.controller.hbd_warmup import WarmupHBD
from sbx.analytical.oracle.day import _scenario_path
env, meta, spec = load_env(_scenario_path(sys.argv[1]), paths.KIT); obs, _ = env.reset()
p = WarmupHBD(meta, spec, json.load(open('results/m54_warmup/params/'+sys.argv[3]+'.json'))['params']); san = Sanitizer(spec)
for t in range(int(sys.argv[2])):
    a = p.get_action(obs)
    h = ((t + 72) % 288) / 12
    if t % 12 == 0 and (t + 72) // 288 in (1, 2, 3) and 4 <= h <= 19:
        print(f"day {(t + 72) // 288} h {h:5.2f} trusted {p.trusted()!s:5} rows {p.rows:4d} noise {p.noise_track:.3f} theta0>0 {int((p.theta[:, 0] > 0).sum())}/{p.nz} armed {getattr(p, 'armed', False)} count {p.hist[-1]['count'] if p.hist else None}")
    obs, *_ = env.step(san(a))
