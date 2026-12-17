"""Whole-day clairvoyant oracle over WarmupHBD: what is choosing each night's plan with a full day of lookahead worth?

The earlier oracles (planner.py, wide.py) held one decision for an hour and looked 6 h ahead, so anything that stores
heat or cold across hours was scored before it paid back, and neither had an outside-air arm. Here the decision is
made once, at `--hour` on the evening before each working day, held for 24 h, and scored on the real simulator until
`--lookahead-hours` later (bit-exact copies, sbx.analytical.oracle.branch). The best arm is applied to the real run.

Arms change only the night plan (warm-up lead, night floor, outside air); the rest is the controller as is.

    python -m sbx.analytical.oracle.day --params results/m54_warmup/params/s1.json --days 12 --workers 3 \
        --scenarios building_train_1/fairbanks_1 --out results/m57_day
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sbx import paths
from sbx.analytical.controller.hbd_warmup import WarmupHBD
from sbx.analytical.oracle.wide import _name, _scenario_path

ARMS: dict[str, dict] = {
    "base": {},
    "lead0.7": {"lead": 0.7},
    "lead1.5": {"lead": 1.5},
    "lead2.5": {"lead": 2.5},
    "lead4": {"lead": 4.0},
    "floor12": {"floor": 285.15},
    "floor16": {"floor": 289.15},
    "noflush": {"flush": "off"},
    "flush": {"flush": "on"},          # ignore the heating-season gate
    "flush2": {"flush": "on", "price": 2.0},
}


class DayHBD(WarmupHBD):
    """WarmupHBD with a switchable night plan (`self.arm`, one of ARMS' values)."""

    arm: dict = {}

    def _targets(self, obs, estimate, hour, day):
        a = self.arm
        wu, fl, season = self.wu, self.fl, self.heating_season
        if a:
            self.wu = {**wu, "lead": wu["lead"] * a.get("lead", 1.0)}
            self.fl = {**fl, "price": fl["price"] * a.get("price", 1.0)}
            if "flush" in a:
                self.heating_season = a["flush"] == "off"
        forced = self.heating_season
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if "flush" in a and self.heating_season == forced:     # unless the evening update just set it
            self.heating_season = season
        self.wu, self.fl = wu, fl
        if "floor" in a and not now and not engaged and self._hours_to_start(hour, day) < 24.0:
            low, engaged = np.maximum(low, a["floor"]), True
        return low, high, now, engaged


def _roll(env, pol, san, obs, n):
    out = []
    for _ in range(n):
        obs, r, term, trunc, _ = env.step(san(pol.get_action(obs)))
        out.append(r)
        if term or trunc:
            return obs, out, True
    return obs, out, False


def plan(scenario, days, at, look_h, arms, params, out_dir):
    from sbx.analytical.oracle.branch import Branch
    from sbx.env import Sanitizer, load_env

    look, total, t0 = int(round(look_h * 12)), days * 288, time.time()

    def fresh():
        env, meta, spec = load_env(_scenario_path(scenario), paths.KIT)
        obs, _ = env.reset()
        return env, obs, DayHBD(meta, spec, copy.deepcopy(params)), Sanitizer(spec)

    env, obs, pol, san = fresh()
    _, base, _ = _roll(env, pol, san, obs, total)
    env, obs, pol, san = fresh()
    rewards, decisions, done = [], [], False
    while len(rewards) < total and not done:
        hour, day = pol._clock(np.asarray(obs, dtype=float).reshape(-1))
        if abs(hour - at) < 0.04 and pol._hours_to_start(hour, day) < 24.0 and len(rewards) + look <= total:
            branch, values = Branch.take(env), {}
            for name in arms:
                p = copy.deepcopy(pol)
                p.arm = ARMS[name]
                values[name] = float(sum(_roll(branch.spawn(), p, san, obs, look)[1]))
            branch.rng.restore()
            best = max(arms, key=lambda n: (values[n], n == "base"))
            pol.arm = ARMS[best]
            decisions.append({"step": len(rewards), "day": int(day), "ema": float(pol.outside_ema - 273.15), "best": best,
                              "base": values["base"], "values": {k: round(v - values["base"], 6) for k, v in values.items()}})
        obs, r, done = _roll(env, pol, san, obs, 1)
        rewards += r
    n = min(len(rewards), len(base))
    b, o = float(-np.mean(base[:n])), float(-np.mean(rewards[:n]))
    res = {"scenario": scenario, "steps": n, "base_score": b, "oracle_score": o, "gain_pct": 100 * (b - o) / b,
           "seconds": round(time.time() - t0), "decisions": decisions}
    (Path(out_dir) / f"{_name(scenario)}.json").write_text(json.dumps(res))
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--days", type=int, default=12)
    ap.add_argument("--hour", type=float, default=21.0)
    ap.add_argument("--lookahead-hours", type=float, default=24.0)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    assert "base" in a.arms and all(x in ARMS for x in a.arms)
    a.out.mkdir(parents=True, exist_ok=True)
    params = json.loads(a.params.read_text())
    params = params.get("params", params)
    todo = [s for s in a.scenarios if not (a.out / f"{_name(s)}.json").exists()]
    with ProcessPoolExecutor(a.workers) as pool:
        for f in [pool.submit(plan, s, a.days, a.hour, a.lookahead_hours, a.arms, params, str(a.out)) for s in todo]:
            r = f.result()
            print(f"{r['scenario'][-40:]:40s} base {r['base_score']:.5f} oracle {r['oracle_score']:.5f} gain "
                  f"{r['gain_pct']:+.2f}%  {[d['best'] for d in r['decisions']]}  {r['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
