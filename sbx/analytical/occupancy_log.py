"""Log what a departure detector could see, plus the ground truth, for offline detector design.

Per step (after the policy acted and the simulator stepped): the zone temperatures the policy observes next, the
HVAC heat the policy believes it delivered per zone (W, from its own history), outside air per zone, the raw
`num_occupants` observation, the comfort flags, and the true per-zone occupancy from the reward info.

    python -m sbx.analytical.occupancy_log --days 7 --workers 12 --out data/occupancy_logs
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sbx import paths


def log_one(scenario_dir: str, steps: int, out_dir: str) -> str:
    from smart_buildings.smart_control.utils import conversion_utils

    from sbx.analytical.controller.tunable import TunablePolicy
    from sbx.env import Sanitizer, load_env

    env, meta, spec = load_env(Path(scenario_dir), paths.KIT)
    obs, _ = env.reset()
    pol, san = TunablePolicy(meta, spec), Sanitizer(spec)
    zones = pol.zone_ids
    room = {z: z.replace("VAV_", "room_") for z in zones}
    T, P, OUT, NOBS, NOW, HOUR, OCC, AREA = [], [], [], [], [], [], [], pol.zone_area
    for _ in range(steps):
        o = np.asarray(obs, float).reshape(-1)
        action = san(pol.get_action(obs))
        h = pol.history[-1]
        # Heat into each zone this step as the policy's own model computes it (W): air term + reheat.
        P.append(h["conductance"] * (h["supply"] - pol.previous_observed) + h["reheat"])
        OUT.append(h["outside"])
        T.append(pol.previous_observed.copy())
        NOBS.append(float(o[pol.occupancy_index]) if pol.occupancy_index is not None else np.nan)
        NOW.append(float(o[pol.comfort_now_index]) if pol.comfort_now_index is not None else np.nan)
        HOUR.append(pol._hour(o))
        obs, r, term, trunc, _ = env.step(action)
        info, _ = env.get_reward_info_and_response()
        OCC.append([info.zone_reward_infos[room[z]].average_occupancy if room[z] in info.zone_reward_infos else 0.0
                    for z in zones])
        if term or trunc:
            break
    key = paths.scenario_key(Path(scenario_dir)).replace("/", "__")
    f = Path(out_dir) / f"{key}.npz"
    np.savez_compressed(f, T=np.array(T), P=np.array(P), OUT=np.array(OUT), NOBS=np.array(NOBS),
                        NOW=np.array(NOW), HOUR=np.array(HOUR), OCC=np.array(OCC), AREA=np.asarray(AREA),
                        GAIN=pol.theta[:, 5].copy(),
                        occ_norm=float(env.occupancy_normalization_constant))
    return str(f)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, default=paths.ROOT / "data" / "occupancy_logs")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    dirs = [str(d) for d in paths.discover()]
    with ProcessPoolExecutor(a.workers) as pool:
        for f in pool.map(log_one, dirs, [a.days * 288] * len(dirs), [str(a.out)] * len(dirs)):
            print(f, flush=True)


if __name__ == "__main__":
    main()
