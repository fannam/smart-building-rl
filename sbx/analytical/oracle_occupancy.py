"""Upper bound on per-zone occupancy awareness (research experiment, not a submission).

The simulator's occupants arrive in [06:00, 13:00) and leave in [13:00, 19:00) and never return the same day, and
comfort counts only in proportion to each zone's occupancy. The controller only sees the building total, so it
keeps every zone in the comfort band all day. Here the policy is handed the true per-zone occupancy of the
*previous* step (the delay a real detector would have, at best) and:

  * afternoon (mode "pm"): after 13:00, a zone that was occupied earlier today and is now empty is set back to the
    standby band for the rest of the day;
  * morning (mode "am+pm"): additionally, before its first arrival a zone's lower limit is lowered by `am_drop_k`.

    python -m sbx.analytical.oracle_occupancy --days 7 --workers 12 --out results/oracle_occupancy/run.json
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
from sbx.analytical.controller.tunable import TunablePolicy


class OccupancyOraclePolicy(TunablePolicy):
    def __init__(self, meta, spec, params=None, mode: str = "pm", am_drop_k: float = 1.0, accuracy: float = 1.0,
                 seed: int = 0):
        super().__init__(meta, spec, params)
        self.mode, self.am_drop_k, self.accuracy = mode, am_drop_k, accuracy
        self.rng = np.random.default_rng(seed)
        self.flagged = np.zeros(self.n_zones, bool)  # zones the (noisy) detector believes emptied for the day
        self.zone_occ = np.zeros(self.n_zones)
        self.seen_today = np.zeros(self.n_zones, bool)
        self._day = None

    def observe_occupancy(self, occ_by_zone: dict[str, float], day) -> None:
        if day != self._day:
            self._day, self.seen_today = day, np.zeros(self.n_zones, bool)
            self.flagged = np.zeros(self.n_zones, bool)
        before = self.zone_occ.copy()
        for name, v in occ_by_zone.items():
            i = self.zone_number.get(str(name).replace("room_", "VAV_"))
            if i is not None:
                self.zone_occ[i] = v
        self.seen_today |= self.zone_occ > 0
        # Noisy detector: each zone that truly empties now is flagged correctly with probability `accuracy`,
        # otherwise a random unflagged zone (possibly still occupied) is flagged instead.
        for i in np.flatnonzero((before > 0) & (self.zone_occ <= 0)):
            if self.rng.random() < self.accuracy:
                self.flagged[i] = True
            else:
                pool = np.flatnonzero(~self.flagged & (np.arange(self.n_zones) != i))
                if pool.size:
                    self.flagged[self.rng.choice(pool)] = True

    def _band(self, obs, temperature):
        low, high, mode = super()._band(obs, temperature)
        now = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else mode
        if not now:
            return low, high, mode
        hour = self._hour(obs)
        empty = self.zone_occ <= 0
        low, high = low.copy(), high.copy()
        if hour >= 13.0:
            gone = self.flagged if self.mode == "noisy" else (empty & self.seen_today)
            low[gone] = np.minimum(low[gone], self.parameters["standby_minimum"])
            high[gone] = np.maximum(high[gone], self.parameters["standby_maximum"])
        if self.mode == "am+pm" and hour < 13.0:
            waiting = empty & ~self.seen_today
            low[waiting] -= self.am_drop_k
        return low, high, mode


def run(scenario_dir: str, mode: str, steps: int, am_drop_k: float, accuracy: float = 1.0) -> dict:
    from smart_buildings.smart_control.utils import conversion_utils
    from sbx.env import Sanitizer, load_env

    env, meta, spec = load_env(Path(scenario_dir), paths.KIT)
    obs, _ = env.reset()
    pol = TunablePolicy(meta, spec) if mode == "none" else OccupancyOraclePolicy(meta, spec, mode=mode,
                                                                                    am_drop_k=am_drop_k,
                                                                                    accuracy=accuracy)
    san, rewards, comfort = Sanitizer(spec), [], []
    for _ in range(steps):
        obs, r, term, trunc, _ = env.step(san(pol.get_action(obs)))
        info, resp = env.get_reward_info_and_response()
        if mode != "none":
            pol.observe_occupancy({z: zi.average_occupancy for z, zi in info.zone_reward_infos.items()},
                                  conversion_utils.proto_to_pandas_timestamp(info.start_timestamp).tz_localize(None).date())
        rewards.append(r)
        comfort.append(resp.normalized_productivity_regret)
        if term or trunc:
            break
    return {"scenario": paths.scenario_key(Path(scenario_dir)), "mode": mode, "accuracy": accuracy,
            "steps": len(rewards),
            "score": float(-np.mean(rewards)), "comfort_regret": float(-np.mean(comfort))}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--modes", nargs="+", default=["pm", "am+pm"])
    ap.add_argument("--am-drop-k", type=float, default=1.0)
    ap.add_argument("--accuracy", type=float, nargs="+", default=[1.0], help="noisy mode: detector accuracies")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    dirs = [str(d) for d in paths.discover()]
    jobs = [(d, m, acc) for m in a.modes for acc in (a.accuracy if m == "noisy" else [1.0]) for d in dirs]
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(run, [d for d, _, _ in jobs], [m for _, m, _ in jobs], [a.days * 288] * len(jobs),
                            [a.am_drop_k] * len(jobs), [acc for _, _, acc in jobs]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))

    from sbx.scenarios import scenario_info, weights
    base = {json.load(open(f))["scenario"]: json.load(open(f))["score"]
            for f in (paths.RESULTS / "m3_probe" / "TunablePolicy@default").glob("*.json")}
    info = scenario_info()
    for m, acc in sorted({(r["mode"], r["accuracy"]) for r in res}):
        rs = {r["scenario"]: r for r in res if r["mode"] == m and r["accuracy"] == acc}
        keys = sorted(set(rs) & set(base))
        w = weights(keys, info)
        b = np.array([base[k] for k in keys]); s = np.array([rs[k]["score"] for k in keys])
        cold = np.array([info[k]["climate"] == "deep_cold" for k in keys])
        print(f"{m:6s} acc {acc:.2f} cold-weighted {w @ b:.5f} -> {w @ s:.5f} ({1 - (w @ s) / (w @ b):+.1%})  "
              f"deep cold {1 - s[cold].mean() / b[cold].mean():+.1%}  others {1 - s[~cold].mean() / b[~cold].mean():+.1%}"
              f"  better {(s < b).sum()}/{len(keys)}")


if __name__ == "__main__":
    main()
