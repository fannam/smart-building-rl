"""Same settings, two paths: record rewards and when on/off switching is active, including 13-15 h."""
import json, sys, numpy as np
from sbx import paths
from sbx.env import Sanitizer, load_env
from sbx.analytical.controller.hbd_duty import DutyHBD
from sbx.analytical.oracle.day import _scenario_path
P = json.load(open('results/m86_duty/params/r85.json'))['params']
if sys.argv[1] == 'base': P['duty'] = {'released': 2.0}
env, meta, spec = load_env(_scenario_path('building_train_8/phoenix_4'), paths.KIT); obs, _ = env.reset(); p = DutyHBD(meta, spec, P); san = Sanitizer(spec)
R, S = [], []
for t in range(576):
    a = p.get_action(obs); S.append([p.released[m].mean() for m in p.members] + [len(p.phase_of), p.dstats['on'], p.dstats['off'], p.day_on]); obs, r, *_ = env.step(san(a)); R.append(r)
np.savez(f'results/m88_{sys.argv[1]}.npz', R=R, S=S)
