"""Warm-up shape on top of FlushHBD (p14): experiments on the hours before the start (PLAN.md, Dec 16).

HBD raises every zone along a ramp that ends `slack` = 3 steps before the start, after a lead chosen for the building.

params["warmup"] = {"slack": 3,      # steps before the start at which the ramp ends
                    "lead": 1.0,     # multiplies the lead time
                    "push": 1.0,     # > 1 front-loads the ramp, < 1 back-loads it (share of the linear step)
                    "rate": 0.0,     # K per step: each zone starts only when its own gap needs it (0: all together)
                    "slack_high": 3, # the same slack for the cooling ramp down to the upper limit
                    "deep_k": 0.0,   # hours of lead per kelvin by which the median zone's gap exceeds `deep_from`
                    "deep_from": 12.0, "deep_max": 12.0}
`deep_*` is for mornings after a cold weekend (PLAN.md, Dec 16: whole-day oracle): the building mass has cooled with the
air, and HBD's lead (50 min in the mild set, at most 3 h in the cold one) leaves zones cold for hours after the start.
The gap is the largest seen since the last closing, so the lead does not shrink as the zones warm.
With the defaults the policy is exactly FlushHBD.
"""
from __future__ import annotations

import numpy as np

from sbx.analytical.controller.hbd_flush import FlushHBD

LEADS = ("LEAD_BASE_HOURS", "LEAD_HOURS_PER_K", "LEAD_MIN_HOURS", "LEAD_MAX_HOURS")


class WarmupHBD(FlushHBD):
    WARMUP = {"slack": 3.0, "lead": 1.0, "push": 1.0, "rate": 0.0, "slack_high": 3.0,
              "deep_k": 0.0, "deep_from": 12.0, "deep_max": 12.0}

    def __init__(self, meta, spec, params=None):
        params = dict(params or {})
        self.wu = {**self.WARMUP, **(params.pop("warmup", None) or {})}
        super().__init__(meta, spec, params)

    def reset(self):
        super().reset()
        self.deep_gap = 0.0

    def _targets(self, obs, estimate, hour, day):
        keep = {k: getattr(self, k) for k in LEADS}
        for k, v in keep.items():
            setattr(self, k, v * float(self.wu["lead"]))
        if self.wu["deep_k"]:
            idle = obs[self.now_col] <= 0.5 if self.now_col is not None else not self.day_start <= hour < self.day_end
            self.deep_gap = max(self.deep_gap, float(np.median(self.comfort[0] - estimate))) if idle else 0.0
            need = min(float(self.wu["deep_k"]) * (self.deep_gap - float(self.wu["deep_from"])), float(self.wu["deep_max"]))
            if need > 0.0:
                self.LEAD_MIN_HOURS = max(self.LEAD_MIN_HOURS, need)
                self.LEAD_MAX_HOURS = max(self.LEAD_MAX_HOURS, need)
        try:
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        finally:
            for k, v in keep.items():
                setattr(self, k, v)
        rate = float(self.wu["rate"])
        if rate and not now:
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
            goal = self.comfort[0] + margin
            gap = np.maximum(goal - estimate, 0.0)
            steps = max(1.0, self._hours_to_start(hour, day) * 12.0 - float(self.wu["slack"]))
            start = gap >= rate * (steps - 1.0)          # at `rate` K per step it would only just arrive
            idle = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
            low = np.where(start, np.minimum(estimate + gap / steps, goal), idle)
            return low, high, now, bool(engaged or (start & (gap > 0)).any())
        if engaged and not now and float(self.wu["slack_high"]) != 3.0:
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
            top = self.comfort[1] - margin
            steps = max(1.0, self._hours_to_start(hour, day) * 12.0 - float(self.wu["slack_high"]))
            high = np.where(estimate > top, estimate - (estimate - top) / steps, top)
        if engaged and not now:
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
            goal = self.comfort[0] + margin
            steps = max(1.0, self._hours_to_start(hour, day) * 12.0 - float(self.wu["slack"]))
            share = min(1.0, float(self.wu["push"]) / steps) if steps > 1.0 else 1.0
            low = np.minimum(np.where(estimate < goal, estimate + (goal - estimate) * share, goal), goal)
        return low, high, now, engaged
