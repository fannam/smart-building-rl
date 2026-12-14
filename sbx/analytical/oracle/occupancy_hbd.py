"""Ceiling of better per-zone occupancy sensing for RegimeHBD (PLAN.md, Dec 11).

RegimeHBD already releases zones whose occupants it believes have left for the day (the notebook's thermal occupancy
sensing). Here its estimate is replaced by the truth, one step late (what a perfect detector could know): a zone is
released once everyone in it has left after having been in today ("gone"), and optionally also once the arrival window
has closed with nobody having arrived ("never", from `never_hour` local time). The score gap to plain RegimeHBD is
what a better detector could be worth. Not a policy for submission: it reads the simulator's occupancy.

    python -m sbx.analytical.oracle.occupancy_hbd --params results/m6_regime/params/regime_h2_mild.json \
        --scenarios 'building_train_7/*' 'building_train_8/*' 'building_train_1/*' --workers 15 --out results/m17_occ
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sbx import paths
from sbx.analytical.controller.hbd_regime import RegimeHBD


class OracleOccHBD(RegimeHBD):
    mode = "gone"          # "gone", "gone+never", or "vacant" (every currently empty zone)
    never_hour = 12.0
    true_occ = None        # per-zone occupancy of the previous step, set by the harness

    def reset(self):
        super().reset()
        self._occ_seen = np.zeros(self.nz, dtype=bool)
        self.last_hour = None

    pre_depth = None       # K: zones nobody has entered yet today are held this far outside comfort (morning)

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if self.pre_depth is not None and engaged and day is not None and day <= 4 and self.true_occ is not None:
            pre = ~self._occ_seen
            low = np.where(pre, np.minimum(low, self.comfort[0] - self.pre_depth), low)
            high = np.where(pre, np.maximum(high, self.comfort[1] + self.pre_depth), high)
        return low, high, now, engaged

    def _sense(self, obs):
        super()._sense(obs)
        if self.true_occ is None:
            return
        hour, _ = self._clock(np.asarray(obs, dtype=float).reshape(-1))
        if self.last_hour is not None and hour < self.last_hour:   # new day
            self._occ_seen[:] = False
        self.last_hour = hour
        occ = self.true_occ > 1e-9
        self._occ_seen |= occ
        gone = self._occ_seen & ~occ
        if self.mode == "gone+never" and hour >= self.never_hour:
            gone |= ~self._occ_seen
        if self.mode == "vacant":                 # every zone empty right now, before arrival as well as after departure
            gone = ~occ
        self.released = gone
        self.leaving = bool(gone.any())
        self.day_off = False
        self.sense_dead = False


def run(scenario: str, params: dict, mode: str, steps: int, out_dir: str) -> dict:
    from sbx.env import Sanitizer, load_env

    env, meta, spec = load_env(paths.TRAINING_SCENARIOS / scenario, paths.KIT)
    obs, _ = env.reset()
    pol, san = OracleOccHBD(meta, spec, params), Sanitizer(spec)
    # Mode spec: "<mode>[@<never hour>][~<extra delay in steps>][%<pre-arrival depth K>]", e.g. "gone+never@13~2%1.5".
    mode_spec, pre = (mode.split("%") + [None])[:2]
    if pre is not None:
        pol.pre_depth = float(pre)
    base, delay = (mode_spec.split("~") + ["0"])[:2]
    base, hour = (base.split("@") + [None])[:2]
    pol.mode = base
    if hour is not None:
        pol.never_hour = float(hour)
    delay = int(delay)
    past = []
    rooms = [z.replace("VAV_", "room_") for z in pol.zones]
    total, n, t0 = 0.0, 0, time.time()
    rewards = []
    for _ in range(steps):
        obs, r, term, trunc, _ = env.step(san(pol.get_action(obs)))
        total += r
        n += 1
        rewards.append(float(r))
        info, _ = env.get_reward_info_and_response()
        z = info.zone_reward_infos
        past.append(np.array([z[q].average_occupancy if q in z else 0.0 for q in rooms]))
        if len(past) > delay:
            pol.true_occ = past.pop(0)
        if term or trunc:
            break
    res = {"scenario": scenario, "mode": mode, "steps": n, "score": abs(total / paths.FULL_STEPS),
           "seconds": round(time.time() - t0)}
    (Path(out_dir) / f"{mode}__{scenario.replace('/', '__')}.json").write_text(json.dumps(res))
    np.save(Path(out_dir) / f"{mode}__{scenario.replace('/', '__')}.reward.npy", np.asarray(rewards))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--scenarios", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", default=["gone", "gone+never"])
    ap.add_argument("--steps", type=int, default=paths.FULL_STEPS + 1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    params = json.loads(a.params.read_text())
    params = params.get("params", params)
    scen = sorted({str(p.relative_to(paths.TRAINING_SCENARIOS)) for g in a.scenarios
                   for p in paths.TRAINING_SCENARIOS.glob(g)})
    jobs = [(s, m) for m in a.modes for s in scen
            if not (a.out / f"{m}__{s.replace('/', '__')}.reward.npy").exists()]
    with ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(run, s, params, m, a.steps, str(a.out)) for s, m in jobs]
        for f in futs:
            r = f.result()
            print(f"{r['mode']:11s} {r['scenario']:32s} score {r['score']:.5f}  {r['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
