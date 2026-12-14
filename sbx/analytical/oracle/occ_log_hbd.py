"""Log what RegimeHBD sees per step, plus the true per-zone occupancy, for offline occupancy-detector design (Dec 11).

Per step: the zone readings the policy decoded, its applied record (conductance W/K, supply K, coil W, mode flag, mass
estimate K), its innovation and sensitivity, the num_occupants observation, outside temperature, local hour and weekday,
the zones' floor area, and the true per-zone occupancy from the reward info after the step.

    python -m sbx.analytical.oracle.occ_log_hbd --params results/m6_regime/params/regime_h2_mild.json \
        --scenarios building_train_7/denver_5 ... --days 7 --workers 4 --out data/occ_logs_hbd
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sbx import paths
from sbx.analytical.controller.hbd_regime import RegimeHBD


def log_one(scenario: str, params: dict, steps: int, out_dir: str) -> str:
    from sbx.env import Sanitizer, load_env

    env, meta, spec = load_env(paths.TRAINING_SCENARIOS / scenario, paths.KIT)
    obs, _ = env.reset()
    pol, san = RegimeHBD(meta, spec, params), Sanitizer(spec)
    rooms = [z.replace("VAV_", "room_") for z in pol.zones]
    keys = ("R", "G", "S", "Q", "MODE", "MASS", "INNOV", "SENS", "LOAD", "STIFF", "COUNT", "OUT", "HOUR", "DAY", "OCC")
    log = {k: [] for k in keys}
    nan = np.full(pol.nz, np.nan)
    for _ in range(steps):
        o = np.asarray(obs, dtype=float).reshape(-1)
        action = san(pol.get_action(obs))
        g, s, q, mode, mass = pol.applied[-1]
        hour, day = pol._clock(o)
        log["R"].append(pol.seen.copy())
        log["G"].append(np.asarray(g, float))
        log["S"].append(np.asarray(s, float))
        log["Q"].append(np.asarray(q, float))
        log["MODE"].append(float(mode))
        log["MASS"].append(np.asarray(mass, float))
        log["INNOV"].append(pol.innovation.copy() if pol.innovation is not None else nan)
        log["SENS"].append(pol.sensitivity.copy() if pol.sensitivity is not None else nan)
        log["LOAD"].append(np.asarray(pol.load, float).copy())
        log["STIFF"].append((1.0 + pol.gain * (np.asarray(g, float) + pol.coupling)) / pol.gain)
        log["COUNT"].append(float(o[pol.count_col]) if pol.count_col is not None else np.nan)
        log["OUT"].append(float(np.nanmean([o[c] for c in pol.outside_col if c is not None])))
        log["HOUR"].append(hour)
        log["DAY"].append(-1 if day is None else day)
        obs, r, term, trunc, _ = env.step(action)
        info, _ = env.get_reward_info_and_response()
        z = info.zone_reward_infos
        log["OCC"].append([z[q_].average_occupancy if q_ in z else 0.0 for q_ in rooms])
        if term or trunc:
            break
    f = Path(out_dir) / f"{scenario.replace('/', '__')}.npz"
    np.savez_compressed(f, AREA=np.asarray(pol.area), **{k: np.asarray(v) for k, v in log.items()})
    return str(f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--scenarios", nargs="+", required=True)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    params = json.loads(a.params.read_text())
    params = params.get("params", params)
    with ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(log_one, s, params, a.days * 288, str(a.out)) for s in a.scenarios]
        for f in futs:
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
