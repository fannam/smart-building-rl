"""Ceiling of holiday awareness: HolidayTrackedHBD told each scenario's true start date (PLAN.md, Dec 12).
    python -m sbx.analytical.oracle.holiday_run --params results/m6_regime/params/tracked_never13_short.json \
        --scenarios 'building_train_*/*' --workers 15 --out results/m36_holiday
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import datetime
import glob
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sbx import paths
from sbx.analytical.controller.hbd_holiday import HolidayTrackedHBD, is_work_day


def start_date(scenario: str) -> datetime.date:
    text = (paths.TRAINING_SCENARIOS / scenario / "config.gin").read_text()
    return datetime.date.fromisoformat(re.search(r"start_timestamp = '([^']+)'", text).group(1)[:10])


def run(scenario: str, params: dict, steps: int, out_dir: str) -> dict:
    from sbx.env import Sanitizer, load_env
    env, meta, spec = load_env(paths.TRAINING_SCENARIOS / scenario, paths.KIT)
    obs, _ = env.reset()
    cls = type("DatedHBD", (HolidayTrackedHBD,), {"start_date": start_date(scenario)})
    pol, san = cls(meta, spec, params), Sanitizer(spec)
    total, rewards, t0 = 0.0, [], time.time()
    for _ in range(steps):
        obs, r, term, trunc, _ = env.step(san(pol.get_action(obs)))
        total += r
        rewards.append(float(r))
        if term or trunc:
            break
    res = {"scenario": scenario, "steps": len(rewards), "score": abs(total / paths.FULL_STEPS),
           "seconds": round(time.time() - t0)}
    name = scenario.replace("/", "__")
    (Path(out_dir) / f"{name}.json").write_text(json.dumps(res))
    np.save(Path(out_dir) / f"{name}.reward.npy", np.asarray(rewards))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--scenarios", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=paths.FULL_STEPS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    params = json.loads(a.params.read_text())["params"]
    scen = sorted({str(Path(p).relative_to(paths.TRAINING_SCENARIOS)) for pat in a.scenarios
                   for p in glob.glob(str(paths.TRAINING_SCENARIOS / pat))})
    # only scenarios with a weekday holiday in the window: the rest are identical to the plain policy
    jobs = [s for s in scen if any(not is_work_day(start_date(s) + datetime.timedelta(days=i))
                                   and (start_date(s) + datetime.timedelta(days=i)).weekday() < 5 for i in range(31))]
    jobs = [s for s in jobs if not (a.out / f"{s.replace('/', '__')}.json").exists()]
    print(f"{len(jobs)} jobs -> {a.out}", flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for res in pool.map(run, jobs, [params] * len(jobs), [a.steps] * len(jobs), [str(a.out)] * len(jobs)):
            print(res["scenario"], f"score {res['score']:.5f}", f"{res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
