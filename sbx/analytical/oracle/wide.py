"""Wide clairvoyant oracle over RegimeHBD: is there a >= 5% structural gain, and what kind of decision is it?

The M5 oracle (sbx.analytical.oracle.planner) only tried building-wide band shifts and found ~1%. This one tries a wider set of
operating modes ("arms"). Every `--decision-hours` on weekdays between `--first-hour` and `--last-hour` (local), the real
simulator is copied bit-exactly (sbx.analytical.oracle.branch). Each arm overrides the controller for one decision period, then the
controller runs normally. Each arm is scored by the summed reward over `--lookahead-hours`, and the best arm is applied
to the real environment. Branches run the true simulator, so the oracle sees future weather and occupancy: the result is
a ceiling on what a smarter controller of each kind could gain. The per-arm win log shows where any gain comes from.

Arms (each is held for one decision period):
  base          the controller as is
  shift-/+      comfort targets −0.5 / +0.5 K while occupied
  hw320/hw350   hot-water supply setpoint forced to 320 / 350 K
  cw0.3/cw3     comfort weight in the dispatcher ×0.3 / ×3 (trade comfort for energy or the reverse)
  ew0.5/ew2     electricity weight ×0.5 / ×2 (fan + chiller vs gas)
  coast         every air handler off, no reheat (ride on stored heat / coolth)
  preheat       outside comfort hours: condition to the comfort band now (earlier warm-up)
  floor15       outside comfort hours: hold zones at >= 15 C

    python -m sbx.analytical.oracle.wide --params results/m6_regime/params/regime_h2_mild.json \
        --scenarios building_train_1/fairbanks_1 --days 7 --workers 8 --out results/m11_wide/run1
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
from sbx.analytical.controller.hbd_regime import RegimeHBD

STEPS_PER_HOUR = 12

ARMS: dict[str, dict] = {
    "base": {},
    "shift-": {"shift": -0.5},
    "shift+": {"shift": 0.5},
    "hw320": {"hw": 320.0},
    "hw350": {"hw": 350.0},
    "cw0.3": {"cw": 0.3},
    "cw3": {"cw": 3.0},
    "ew0.5": {"ew": 0.5},
    "ew2": {"ew": 2.0},
    "coast": {"coast": True},
    "preheat": {"preheat": True},
    "floor15": {"floor": 288.15},
}


class WideHBD(RegimeHBD):
    """RegimeHBD with a switchable override (`self.arm`, one of ARMS' values)."""

    arm: dict = {}

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        a = self.arm
        if not a:
            return low, high, now, engaged
        if "shift" in a and now and engaged:
            low, high = low + a["shift"], high + a["shift"]
        if not now:
            if a.get("preheat"):
                low = np.full(self.nz, self.comfort[0] + self.BASE_MARGIN)
                high = np.full(self.nz, self.comfort[1] - self.BASE_MARGIN)
                engaged = True
            elif "floor" in a:
                low = np.maximum(low, a["floor"])
                engaged = True
        return low, high, now, engaged

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        if self.arm.get("coast"):
            engaged = False
        return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)

    def _decide(self, obs):
        a = self.arm
        scaled = {}
        if "cw" in a:
            scaled["COMFORT_W_PER_K"] = self.COMFORT_W_PER_K * a["cw"]
        if "ew" in a:
            scaled["ELECTRIC_WEIGHT"] = self.ELECTRIC_WEIGHT * a["ew"]
        saved = {k: vars(self).get(k, _MISSING) for k in scaled}
        switches = self.switches
        for k, v in scaled.items():
            setattr(self, k, v)
        try:
            action = super()._decide(obs)
        finally:
            if self.switches == switches:  # a regime switch already reset the constants
                for k, v in saved.items():
                    if v is _MISSING:
                        if k in vars(self):
                            delattr(self, k)
                    else:
                        setattr(self, k, v)
        if "hw" in a and self.water_slot:
            action["continuous_action"][self.water_slot[0]] = self._encode(
                "supply_water_temperature_setpoint", a["hw"], 310.0, 350.0)
        return action


_MISSING = object()


def _name(scenario: str) -> str:
    """building__weather, also for a full scenario path."""
    return "__".join(Path(scenario).parts[-2:])


def _scenario_path(s: str) -> Path:
    p = Path(s)
    if p.exists():
        return p.resolve()  # load_env changes into the kit, so a relative path would break
    return paths.TRAINING_SCENARIOS / s


def plan(scenario: str, days: int, decision_hours: float, lookahead_hours: float, arms: list[str], params: dict,
         first_hour: float, last_hour: float, out_dir: str) -> dict:
    from sbx.env import Sanitizer, load_env
    from sbx.analytical.oracle.branch import Branch

    period, look = int(round(decision_hours * STEPS_PER_HOUR)), int(round(lookahead_hours * STEPS_PER_HOUR))
    total = days * 24 * STEPS_PER_HOUR
    t0 = time.time()

    # Reference: the plain controller over the same steps.
    env, meta, spec = load_env(_scenario_path(scenario), paths.KIT)
    obs, _ = env.reset()
    pol, san = WideHBD(meta, spec, params), Sanitizer(spec)
    base_rewards = []
    for _ in range(total):
        obs, r, term, trunc, _ = env.step(san(pol.get_action(obs)))
        base_rewards.append(r)
        if term or trunc:
            break

    env, meta, spec = load_env(_scenario_path(scenario), paths.KIT)
    obs, _ = env.reset()
    pol, san = WideHBD(meta, spec, params), Sanitizer(spec)
    rewards, decisions = [], []
    done = False
    while len(rewards) < total and not done:
        hour, day = pol._clock(np.asarray(obs, dtype=float).reshape(-1))
        weekday = day is None or int(day) < 5
        active = weekday and first_hour <= hour < last_hour and len(rewards) + look <= total
        best = "base"
        values = {}
        if active:
            branch = Branch.take(env)
            base_pol, base_obs = copy.deepcopy(pol), obs
            for name in arms:
                e, p, o, acc = branch.spawn(), copy.deepcopy(base_pol), base_obs, 0.0
                p.arm = ARMS[name]
                for k in range(look):
                    if k == period:
                        p.arm = {}
                    o, r, term, trunc, _ = e.step(san(p.get_action(o)))
                    acc += r
                    if term or trunc:
                        break
                values[name] = acc
            best = max(arms, key=lambda n: (values[n], n == "base"))
            branch.rng.restore()
        pol.arm = ARMS[best]
        for _ in range(min(period, total - len(rewards))):
            obs, r, term, trunc, _ = env.step(san(pol.get_action(obs)))
            rewards.append(r)
            if term or trunc:
                done = True
                break
        pol.arm = {}
        if active:
            decisions.append({"step": len(rewards), "hour": round(float(hour), 2), "day": -1 if day is None else int(day), "best": best,
                              "gain": values[best] - values["base"],
                              "values": {k: round(v - values["base"], 6) for k, v in values.items()}})
            # Checkpoint, so a job stopped at its time limit still leaves the decisions made so far.
            k = len(rewards)
            part = {"scenario": scenario, "steps": k, "base_score": float(-np.mean(base_rewards[:k])),
                    "oracle_score": float(-np.mean(rewards)), "seconds": round(time.time() - t0),
                    "decisions": decisions}
            (Path(out_dir) / f"{_name(scenario)}.partial.json").write_text(json.dumps(part))
            print(f"{_name(scenario)} day {part['decisions'][-1]['day']} h {hour:5.2f} best {best:8s} "
                  f"gain {values[best] - values['base']:+.5f}  {part['seconds']}s", flush=True)
    n = len(rewards)
    base_score = float(-np.mean(base_rewards[:n])) if n else 0.0
    score = float(-np.mean(rewards)) if n else 0.0
    wins: dict[str, int] = {}
    for d in decisions:
        wins[d["best"]] = wins.get(d["best"], 0) + 1
    res = {"scenario": scenario, "steps": n, "base_score": base_score, "oracle_score": score,
           "gain_pct": 100.0 * (base_score - score) / base_score if base_score else 0.0,
           "wins": wins, "seconds": round(time.time() - t0), "decisions": decisions}
    f = Path(out_dir) / f"{_name(scenario)}.json"
    f.write_text(json.dumps(res))
    (Path(out_dir) / f"{_name(scenario)}.partial.json").unlink(missing_ok=True)
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--decision-hours", type=float, default=1.0)
    ap.add_argument("--lookahead-hours", type=float, default=8.0)
    ap.add_argument("--first-hour", type=float, default=2.0)
    ap.add_argument("--last-hour", type=float, default=19.0)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    assert "base" in a.arms and all(x in ARMS for x in a.arms)
    a.out.mkdir(parents=True, exist_ok=True)
    params = json.loads(a.params.read_text())
    params = params.get("params", params)
    todo = [s for s in a.scenarios if not (a.out / f"{_name(s)}.json").exists()]
    with ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(plan, s, a.days, a.decision_hours, a.lookahead_hours, a.arms, params, a.first_hour,
                            a.last_hour, str(a.out)) for s in todo]
        for f in futs:
            r = f.result()
            print(f"{r['scenario']:34s} base {r['base_score']:.5f} oracle {r['oracle_score']:.5f} "
                  f"gain {r['gain_pct']:+.2f}%  wins {r['wins']}  {r['seconds']}s", flush=True)
    print(f"{len(todo)} scenarios done -> {a.out}")


if __name__ == "__main__":
    main()
