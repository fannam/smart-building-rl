import json, sys, numpy as np
from sbx import paths
from sbx.env import Sanitizer, load_env
from sbx.analytical.controller.hbd_warmup import WarmupHBD
from sbx.analytical.oracle.day import _scenario_path
env, meta, spec = load_env(_scenario_path(sys.argv[1]), paths.KIT); obs, _ = env.reset()
p = WarmupHBD(meta, spec, json.load(open('results/m54_warmup/params/w7.json'))['params']); san = Sanitizer(spec)
for t in range(int(sys.argv[2])):
    obs, *_ = env.step(san(p.get_action(obs)))
    if t in (200, 280, int(sys.argv[2]) - 1):
        th = p.theta; g = p.gain * 1000
        print(f"{sys.argv[1]} step {t}: heat terms lag0/1/2 median {np.median(th[:, 0]):.4f} {np.median(th[:, 1]):.4f} {np.median(th[:, 2]):.4f}; "
              f"lag0 / (gain x 1000) median {np.median(th[:, 0] / g):.2f} (10-90% {np.quantile(th[:, 0] / g, .1):.2f}..{np.quantile(th[:, 0] / g, .9):.2f}); lag0 > 0: {int((th[:, 0] > 0).sum())}/{p.nz}")
