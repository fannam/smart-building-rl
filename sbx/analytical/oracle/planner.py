"""Clairvoyant supervisory oracle (PLAN.md M5): how much is better long-horizon decision making worth?

Every `--decision-hours`, the real simulator is copied bit-exactly (sbx.analytical.oracle.branch) and each candidate *band
shift* (K added to every zone's low and high comfort target of TunablePolicy) is held for one decision period,
after which the controller returns to normal; each arm is scored by the summed reward over `--lookahead-hours`.
The best arm is applied to the real environment (same global RNG, so the first period reproduces the branch
exactly). Because branches run the true simulator, the oracle sees future weather and occupancy: the result is a
ceiling on what a supervisory layer over the controller could gain, and the chosen shifts show where it comes from.

    python -m sbx.analytical.oracle.planner --scenarios building_train_1/fairbanks_1 ... --days 7 --workers 6 \
        --out results/m5_oracle/run1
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
from sbx.analytical.controller.tunable import TunablePolicy

STEPS_PER_HOUR = 12


class ShiftPolicy(TunablePolicy):
    """TunablePolicy whose whole comfort target band can be shifted by `self.shift` K."""

    shift = 0.0

    def _band(self, obs, temperature):
        low, high, mode = super()._band(obs, temperature)
        if self.shift:
            low, high = low + self.shift, high + self.shift
        return low, high, mode


def _hour_day(env, info):
    from sbx.env import step_context

    hour, weekday, occ = step_context(env, info)
    return hour, weekday, occ


def plan(scenario: str, days: int, decision_hours: float, lookahead_hours: float, shifts: list[float],
         params: dict | None, out_dir: str) -> dict:
    from sbx.env import Sanitizer, load_env
    from sbx.analytical.oracle.branch import Branch

    env, meta, spec = load_env(paths.TRAINING_SCENARIOS / scenario, paths.KIT)
    obs, _ = env.reset()
    pol, san = ShiftPolicy(meta, spec, params), Sanitizer(spec)
    period, look = int(round(decision_hours * STEPS_PER_HOUR)), int(round(lookahead_hours * STEPS_PER_HOUR))
    total = days * 24 * STEPS_PER_HOUR
    rewards, decisions, t0 = [], [], time.time()
    while len(rewards) < total:
        branch = Branch.take(env)
        base_pol, base_obs = copy.deepcopy(pol), obs
        arm_value = {}
        for s in shifts:
            e, p, o, acc = branch.spawn(), copy.deepcopy(base_pol), base_obs, 0.0
            p.shift = s
            for k in range(look):
                if k == period:
                    p.shift = 0.0
                o, r, term, trunc, _ = e.step(san(p.get_action(o)))
                acc += r
                if term or trunc:
                    break
            arm_value[s] = acc
        best = max(shifts, key=lambda s: (arm_value[s], -abs(s)))  # ties -> smallest shift
        branch.rng.restore()
        pol.shift = best
        for _ in range(min(period, total - len(rewards))):
            obs, r, term, trunc, _ = env.step(san(pol.get_action(obs)))
            rewards.append(r)
        info, _ = env.get_reward_info_and_response()
        hour, weekday, occ = _hour_day(env, info)
        decisions.append({"step": len(rewards), "hour": hour, "weekday": weekday, "shift": best,
                          "gain_vs_zero": arm_value[best] - arm_value[0.0]})
        if term or trunc:
            break
    pol.shift = 0.0
    res = {"scenario": scenario, "steps": len(rewards), "score": float(-np.mean(rewards)),
           "seconds": round(time.time() - t0), "decisions": decisions}
    f = Path(out_dir) / f"{scenario.replace('/', '__')}.json"
    f.write_text(json.dumps(res))
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", required=True)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--decision-hours", type=float, default=1.0)
    ap.add_argument("--lookahead-hours", type=float, default=6.0)
    ap.add_argument("--shifts", type=float, nargs="+", default=[-1.0, -0.5, 0.0, 0.5, 1.0])
    ap.add_argument("--params", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    assert 0.0 in a.shifts
    a.out.mkdir(parents=True, exist_ok=True)
    params = None
    if a.params:
        params = json.loads(a.params.read_text())
        params = params.get("params", params)
    todo = [s for s in a.scenarios if not (a.out / f"{s.replace('/', '__')}.json").exists()]
    n = len(todo)
    with ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(plan, s, a.days, a.decision_hours, a.lookahead_hours, a.shifts, params, str(a.out))
                for s in todo]
        for f in futs:
            r = f.result()
            print(f"{r['scenario']:34s} oracle {r['score']:.5f}  {r['seconds']}s", flush=True)
    print(f"{n} scenarios done -> {a.out}")


if __name__ == "__main__":
    main()
