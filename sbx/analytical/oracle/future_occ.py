"""What knowing the occupancy is worth to the current best controller (PLAN.md, Dec 17). Offline study only.

Reads the simulator's per-zone occupancy, so nothing here may go into a submission. Arms:
  base       the controller as it is
  past       a zone is released once its last occupant has left, or at 13:00 if nobody came (perfect sensing, no foresight)
  future:L   also knows each zone's first arrival in advance: conditions it only from L hours before that

    python -m sbx.analytical.oracle.future_occ --params results/m54_warmup/params/d6.json --scenarios building_train_8/phoenix_4 \
        --arms past future:1 --steps 1440 --workers 4 --out results/m67_future
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sbx import paths
from sbx.analytical.controller.hbd_tracked import TrackedRegimeHBD
from sbx.analytical.controller.hbd_warmup import WarmupHBD
from sbx.analytical.oracle.day import _name, _scenario_path


class KnownOccHBD(WarmupHBD):
    occ = None            # (steps, zones) true occupancy, row t = during step t
    lead_h = None         # None: "past"
    DAY0 = 72             # the episode starts at 06:00

    def _day(self):
        d = (self.k + self.DAY0) // 288
        a, b = max(d * 288 - self.DAY0, 0), min((d + 1) * 288 - self.DAY0, len(self.occ))
        here = self.occ[a:b] > 0
        some = here.any(axis=0)
        first = np.where(some, a + here.argmax(axis=0), 10 ** 9)
        last = np.where(some, b - 1 - here[::-1].argmax(axis=0), -1)
        return first, last, (a + (13 * 12 if a else 13 * 12 - self.DAY0))

    def _sense(self, obs):
        super()._sense(obs)
        if self.occ is None:
            return
        first, last, one_pm = self._day()
        k = self.k - 1                                         # perfect sensing sees the step that just ended
        gone = (k > last) & (last >= 0) | (last < 0) & (k >= one_pm)
        self.released, self.leaving, self.day_off, self.sense_dead = gone, bool(gone.any()), False, False

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if self.occ is None or self.lead_h is None or day is None or day > 4:
            return low, high, now, engaged
        first, last, _ = self._day()
        k = self.k
        margin = self.BASE_MARGIN + np.minimum(self.MARGIN_SIGMA * self.noise, self.MAX_MARGIN)
        lo, hi = self.comfort[0] + margin, self.comfort[1] - margin
        left = first - 1 - k                                   # steps until the zone must be ready
        held, ramp = (left <= 0) & (k <= last), (left > 0) & (left <= self.lead_h * 12)
        n = np.maximum(left, 1)
        up = np.where(estimate < lo, estimate + (lo - estimate) / n, lo)
        dn = np.where(estimate > hi, estimate - (estimate - hi) / n, hi)
        low = np.where(held, lo, np.where(ramp, np.minimum(up, lo), self.comfort[0] - self.SETBACK_COLD))
        high = np.where(held, hi, np.where(ramp, np.maximum(dn, hi), self.comfort[1] + self.SETBACK_WARM))
        return low, high, now, bool((held | ramp).any())


def run(scenario, arms, params, steps, out):
    from sbx.env import Sanitizer, load_env

    res, occ, trace = {}, None, {}
    for arm in ["base"] + list(arms):
        env, meta, spec = load_env(_scenario_path(scenario), paths.KIT)
        obs, _ = env.reset()
        pol, san = KnownOccHBD(meta, spec, copy.deepcopy(params)), Sanitizer(spec)
        if arm != "base":
            pol.occ, pol.lead_h = occ, (float(arm.split(":")[1]) if ":" in arm else None)
        rooms, rows, total, comfort = [z.replace("VAV_", "room_") for z in pol.zones], [], 0.0, 0.0
        rew, rel = [], []
        for _ in range(steps):
            obs, r, term, trunc, _ = env.step(san(pol.get_action(obs)))
            total += r
            rew.append(r)
            rel.append(pol.released.copy() if pol.leaving and not pol.day_off else np.zeros(pol.nz, dtype=bool))
            info, resp = env.get_reward_info_and_response()
            comfort += 0.6 * resp.normalized_productivity_regret
            if arm == "base":
                z = info.zone_reward_infos
                rows.append([z[q].average_occupancy for q in rooms])
            if term or trunc:
                break
        if arm == "base":
            occ = np.array(rows)
        trace[f"reward_{arm}"], trace[f"released_{arm}"] = np.array(rew), np.array(rel)
        res[arm] = {"score": -total / steps, "comfort": -comfort / steps, "errors": pol.stats.get("guarded_steps", 0)}
    np.savez_compressed(Path(out) / f"{_name(scenario)}.npz", occ=occ, **trace)
    (Path(out) / f"{_name(scenario)}.json").write_text(json.dumps({"scenario": scenario, "steps": steps, "arms": res}))
    b = res["base"]["score"]
    return f"{str(scenario)[-34:]:34s} base {b:.5f} (comfort {100 * res['base']['comfort'] / b:.1f}%)  " + "  ".join(
        f"{a} {100 * (1 - v['score'] / b):+.2f}% (c {100 * v['comfort'] / b:.1f}%{' ERR' if v['errors'] else ''})" for a, v in res.items() if a != "base")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--scenarios", nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", default=["past", "future:1"])
    ap.add_argument("--steps", type=int, default=1440)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    P = json.loads(a.params.read_text())["params"]
    with ProcessPoolExecutor(a.workers) as pool:
        for f in [pool.submit(run, s, a.arms, P, a.steps, str(a.out)) for s in a.scenarios]:
            print(f.result(), flush=True)
