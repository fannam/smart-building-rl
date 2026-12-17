"""Evidence of AdaptiveHBD's water check on normal and modified plants, with switching disabled (PLAN.md, Dec 17).
    python results/m62_bank.py -> results/m62_bank/<kind>__<scenario>.npz: cumulative error per candidate, per heating step"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")


def run(kind, scen, steps=1440):
    from sbx import paths
    from sbx.analytical.controller.hbd_adaptive import AdaptiveHBD
    from sbx.env import Sanitizer, load_env
    out = Path("results/m62_bank").resolve() / f"{kind}__{'__'.join(Path(scen).parts[-2:])}.npz"
    if out.exists():
        return
    p = json.loads(Path("results/m54_warmup/params/d6.json").read_text())["params"]
    p["adapt"] = {"ratio": 0.0, "heat_w_per_zone": 0.0, "max_steps": 10**6, "fade": 1.0}
    env, meta, spec = load_env(Path(scen).resolve(), paths.KIT)
    obs, _ = env.reset()
    pol, san, rows = AdaptiveHBD(meta, spec, p), Sanitizer(spec), []
    last = np.zeros(len(pol.SCALES))
    for k in range(steps):
        a = san(pol.get_action(obs))
        if len(pol.hist) >= 2 and np.any(pol.bank_err != last):
            c = pol.hist[-2]
            spread = float(np.mean(np.abs(c["coils"][-3] - c["coils"][2]))) if "coils" in c else 0.0
            rows.append(np.concatenate([[k, float(np.mean(c["coil"])), spread], pol.bank_err - last]))
            last = pol.bank_err.copy()
        obs, *_ = env.step(a)
    np.savez_compressed(out, rows=np.array(rows), scales=pol.SCALES)


if __name__ == "__main__":
    from sbx import paths
    from sbx.scenarios import split_dirs
    T = ["1012/fairbanks_0723", "1020/denver_0430", "1027/denver_1126", "1055/denver_0205", "1065/denver_0903", "1065/fairbanks_0611"]
    jobs = [("normal", str(d)) for d in split_dirs("test") if paths.scenario_key(d).replace("building_", "") in T]
    jobs += [("normal", str(d)) for d in split_dirs("val") if any(s in d.name for s in ("denver", "fairbanks", "minneapolis"))]
    R = Path("results/stress/scenarios")
    for v in ("wat05", "wat06", "wat2", "base"):
        jobs += [(v, str(d)) for b in ("7/atlanta_8", "8/fairbanks_8", "7/fairbanks_7") if (d := R / f"{v}_building_train_{b}").exists()]
    if "fresh" in sys.argv:                   # normal buildings not used to choose the rule: one cold or mild strip each
        seen, jobs = set(), []
        for i, d in enumerate(sorted(split_dirs("tune"), key=lambda d: (d.parent.name, d.name))):
            want = ("denver", "fairbanks", "minneapolis", "atlanta")[len(seen) % 4]
            if d.parent.name not in seen and want in d.name:
                seen.add(d.parent.name)
                jobs.append(("fresh", str(d)))
        jobs += [("fresh", str(paths.TRAINING_SCENARIOS / f"building_train_{k}")) for k in
                 ("1/atlanta_2", "1/denver_7", "2/denver_8", "2/fairbanks_2", "4/denver_2", "4/fairbanks_4", "5/denver_3", "8/atlanta_1")]
    print(len(jobs), "jobs", flush=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run, *zip(*jobs)))
    print("done", flush=True)
