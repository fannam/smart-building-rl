"""Whole-day clairvoyant oracle over WarmupHBD: what is choosing each night's plan with a full day of lookahead worth?

The earlier oracles (planner.py, wide.py) held one decision for an hour and looked 6 h ahead, so anything that stores
heat or cold across hours was scored before it paid back, and neither had an outside-air arm. Here the decision is
made once, at `--hour` on the evening before each working day, held for 24 h, and scored on the real simulator until
`--lookahead-hours` later (bit-exact copies, sbx.analytical.oracle.branch). The best arm is applied to the real run.

Arms change the night plan (warm-up lead, night floor, outside air) or the next day (band by time of day, dispatch
weights, supply air, outside-air share, hot water). Use a lookahead that ends on the evening of the following working day
(46 h from 21:00), so an arm that leaves the building warmer or colder pays for it.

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
    # daytime arms (Dec 17): `band` = (K towards the middle of the comfort band, from hour, to hour)
    "am_in1": {"band": (1.0, 6, 10)},
    "noon_in1": {"band": (1.0, 10, 14)},
    "day_in.5": {"band": (0.5, 6, 19)},
    "day_out.3": {"band": (-0.3, 6, 19)},
    "late_out.5": {"band": (-0.5, 17, 19)},
    "late_out2": {"band": (-2.0, 17, 19)},
    "cw.4": {"cw": 0.4},
    "cw2.5": {"cw": 2.5},
    "ew.6": {"ew": 0.6},
    "ew1.6": {"ew": 1.6},
    "sat289": {"sat": 289.0},               # no supply air below 289 K
    "rec.5": {"rec": 0.5},                  # at least half outside air
    "night_ac": {"night_ac": (2.0, 3.0)},   # chiller from 3 h before the start, 2 K below the upper limit
    "hw315": {"hw": 315.0},
    "hw345": {"hw": 345.0},
    "rate.3": {"rate": 0.3},                # staggered warm-up: each zone starts on its own gap, K per step
    "rate.7": {"rate": 0.7},
}


class DayHBD(WarmupHBD):
    """WarmupHBD with a switchable night plan (`self.arm`, one of ARMS' values)."""

    arm: dict = {}

    def _targets(self, obs, estimate, hour, day):
        a = self.arm
        wu, fl, season = self.wu, self.fl, self.heating_season
        if a:
            self.wu = {**wu, "lead": wu["lead"] * a.get("lead", 1.0), "rate": a.get("rate", wu["rate"])}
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
        if "band" in a and now and engaged and a["band"][1] <= hour < a["band"][2]:
            on = ~self.released if self.leaving else np.ones(self.nz, dtype=bool)      # released zones stay released
            low, high = np.where(on, low + a["band"][0], low), np.where(on, high - a["band"][0], high)
        if "night_ac" in a and not now and self._hours_to_start(hour, day) <= a["night_ac"][1]:
            high, engaged = np.full(self.nz, self.comfort[1] - a["night_ac"][0]), True
        return low, high, now, engaged

    def _dispatch(self, *args):
        a = self.arm
        keep = (self.COMFORT_W_PER_K, self.ELECTRIC_WEIGHT, self.grid_p, self.grid_s, self.grid_r)
        if not a:
            return super()._dispatch(*args)
        own = {k: vars(self)[k] for k in ("COMFORT_W_PER_K", "ELECTRIC_WEIGHT") if k in vars(self)}
        try:
            self.COMFORT_W_PER_K, self.ELECTRIC_WEIGHT = keep[0] * a.get("cw", 1.0), keep[1] * a.get("ew", 1.0)
            ok = (self.grid_s >= a.get("sat", 0.0)) & (self.grid_r <= a.get("rec", 1.0))
            self.grid_p, self.grid_s, self.grid_r = self.grid_p[ok], self.grid_s[ok], self.grid_r[ok]
            return super()._dispatch(*args)
        finally:
            for k in ("COMFORT_W_PER_K", "ELECTRIC_WEIGHT"):
                vars(self).pop(k, None)
            vars(self).update(own)
            self.grid_p, self.grid_s, self.grid_r = keep[2:]

    def _decide(self, obs):
        action = super()._decide(obs)
        if "hw" in self.arm and self.water_slot and self.heat_clock < 24:
            action["continuous_action"][self.water_slot[0]] = self._encode("supply_water_temperature_setpoint",
                                                                            self.arm["hw"], 310.0, 350.0)
        return action


def _roll(env, pol, san, obs, n):
    out = []
    for _ in range(n):
        obs, r, term, trunc, _ = env.step(san(pol.get_action(obs)))
        out.append(r)
        if term or trunc:
            return obs, out, True
    return obs, out, False


def plan(scenario, days, at, look_h, arms, params, out_dir, hold=288):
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
    rewards, decisions, done, until = [], [], False, 0
    while len(rewards) < total and not done:
        hour, day = pol._clock(np.asarray(obs, dtype=float).reshape(-1))
        if abs(hour - at) < 0.04 and pol._hours_to_start(hour, day) < 24.0 and len(rewards) + look <= total:
            pol.arm = {}
            branch, values = Branch.take(env), {}
            for name in arms:
                p = copy.deepcopy(pol)
                p.arm = ARMS[name]
                e = branch.spawn()
                o, first, _ = _roll(e, p, san, obs, min(hold, look))
                p.arm = {}                              # the plan is for one day; then the plain controller
                values[name] = float(sum(first) + sum(_roll(e, p, san, o, max(look - hold, 0))[1]))
            branch.rng.restore()
            best = max(arms, key=lambda n: (values[n], n == "base"))
            pol.arm, until = ARMS[best], len(rewards) + hold
            decisions.append({"step": len(rewards), "day": int(day), "ema": float(pol.outside_ema - 273.15), "best": best,
                              "base": values["base"], "values": {k: round(v - values["base"], 6) for k, v in values.items()}})
        if len(rewards) >= until:
            pol.arm = {}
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
            print(f"{str(r['scenario'])[-40:]:40s} base {r['base_score']:.5f} oracle {r['oracle_score']:.5f} gain "
                  f"{r['gain_pct']:+.2f}%  {[d['best'] for d in r['decisions']]}  {r['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
