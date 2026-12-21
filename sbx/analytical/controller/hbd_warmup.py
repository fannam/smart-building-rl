"""Warm-up shape on top of FlushHBD (p14): experiments on the hours before the start (PLAN.md, Dec 16).

HBD raises every zone along a ramp that ends `slack` = 3 steps before the start, after a lead chosen for the building.

params["warmup"] = {"slack": 3,      # steps before the start at which the ramp ends
                    "lead": 1.0,     # multiplies the lead time
                    "push": 1.0,     # > 1 front-loads the ramp, < 1 back-loads it (share of the linear step)
                    "rate": 0.0,     # K per step: each zone starts only when its own gap needs it (0: all together)
                    "slack_high": 3, # the same slack for the cooling ramp down to the upper limit
                    "deep_k": 0.0,   # hours of lead per kelvin by which the median zone's gap exceeds `deep_from`
                    "deep_from": 12.0, "deep_max": 12.0,
                    "easy": 1.0,     # multiplies the lead on mornings whose median heating gap is below `easy_gap` K
                    "easy_gap": 5.0,
                    "easy_out": None,     # ... and whose outside air is above this (C)
                    "easy_hold": False,   # judge both by the worst value since the last closing, so that a ramp under
                                          # way never loses its lead when the gap falls below `easy_gap`
                    "ahu_lead": False,    # each air handler starts by its own worst zone, not the building's
                    "ahu_lead_out": None, # ... only while the outside average is below this (C)
                    "shrink": 0.96,       # lead scale factor after a morning that was ready early (HBD: 0.96)
                    "eos": 0}             # last steps of the comfort day left unconditioned (occupancy is 0 at its end)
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
              "deep_k": 0.0, "deep_from": 12.0, "deep_max": 12.0, "easy": 1.0, "easy_gap": 5.0,
              "easy_out": None, "easy_hold": False, "ahu_lead": False, "ahu_lead_out": None, "shrink": 0.96, "eos": 0}

    def __init__(self, meta, spec, params=None):
        params = dict(params or {})
        self.wu = {**self.WARMUP, **(params.pop("warmup", None) or {})}
        super().__init__(meta, spec, params)

    def reset(self):
        super().reset()
        self.deep_gap = 0.0
        self.night_gap, self.night_out = 0.0, np.inf

    def _outside_c(self, obs):
        col = next((c for c in self.outside_col if c is not None), None)
        return self._kelvin(obs[col], "outside_air_temperature_sensor", 290.0) - 273.15 if col is not None else 16.85

    def _targets(self, obs, estimate, hour, day):
        keep = {k: getattr(self, k) for k in LEADS}
        for k, v in keep.items():
            setattr(self, k, v * float(self.wu["lead"]))
        if self.wu["easy"] != 1.0:
            gap, out = float(np.median(self.comfort[0] - estimate)), self._outside_c(obs)
            if self.wu["easy_hold"]:
                shut = obs[self.now_col] <= 0.5 if self.now_col is not None else not self.day_start <= hour < self.day_end
                self.night_gap, self.night_out = (max(self.night_gap, gap), min(self.night_out, out)) if shut else (0.0, np.inf)
                worst_gap, out = self.night_gap, self.night_out
            else:
                worst_gap = gap
            limit = self.wu["easy_out"]
            if gap > 0.0 and worst_gap < float(self.wu["easy_gap"]) and (limit is None or out > float(limit)):
                for k in LEADS:
                    setattr(self, k, getattr(self, k) * float(self.wu["easy"]))
        if self.wu["deep_k"]:
            idle = obs[self.now_col] <= 0.5 if self.now_col is not None else not self.day_start <= hour < self.day_end
            self.deep_gap = max(self.deep_gap, float(np.median(self.comfort[0] - estimate))) if idle else 0.0
            need = min(float(self.wu["deep_k"]) * (self.deep_gap - float(self.wu["deep_from"])), float(self.wu["deep_max"]))
            if need > 0.0:
                self.LEAD_MIN_HOURS = max(self.LEAD_MIN_HOURS, need)
                self.LEAD_MAX_HOURS = max(self.LEAD_MAX_HOURS, need)
        checked, scale = self.morning_checked, self.lead_scale
        try:
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            late = None
            if engaged and not now and self.wu["ahu_lead"]:
                limit, ema = self.wu["ahu_lead_out"], getattr(self, "outside_ema", None)
                if limit is None or (ema is not None and ema < 273.15 + float(limit)):
                    margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
                    miss = np.maximum(np.maximum(self.comfort[0] + margin - estimate, estimate - self.comfort[1] + margin), 0.0)
                    wait = self._hours_to_start(hour, day)
                    late = np.zeros(self.nz, dtype=bool)
                    for group in self.members:
                        lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * float(miss[group].max()))
                                             * self.lead_scale, self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
                        late[group] = wait > lead
        finally:
            for k, v in keep.items():
                setattr(self, k, v)
        if float(self.wu["shrink"]) != 0.96 and self.morning_checked and not checked and self.lead_scale < scale:
            self.lead_scale = float(np.clip(scale * float(self.wu["shrink"]), 0.5, 4.0))
        if late is not None:
            low, high, engaged = self._finish(obs, estimate, hour, day, low, high, now, engaged)
            low = np.where(late, self.comfort[0] - self.SETBACK_COLD, low)
            high = np.where(late, self.comfort[1] + self.SETBACK_WARM, high)
            return low, high, now, bool((~late).any())
        low, high, engaged = self._finish(obs, estimate, hour, day, low, high, now, engaged)
        if self.wu["eos"] and now and (self.day_end - hour) % 24.0 <= float(self.wu["eos"]) / 12.0 + 1e-6:
            # The reward of this step counts the occupancy at its end, which is zero when the comfort day closes.
            return (np.full(self.nz, self.comfort[0] - self.SETBACK_COLD),
                    np.full(self.nz, self.comfort[1] + self.SETBACK_WARM), now, False)
        return low, high, now, engaged

    def _finish(self, obs, estimate, hour, day, low, high, now, engaged):
        rate = float(self.wu["rate"])
        if rate and not now:
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
            goal = self.comfort[0] + margin
            gap = np.maximum(goal - estimate, 0.0)
            steps = max(1.0, self._hours_to_start(hour, day) * 12.0 - float(self.wu["slack"]))
            start = gap >= rate * (steps - 1.0)          # at `rate` K per step it would only just arrive
            idle = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
            low = np.where(start, np.minimum(estimate + gap / steps, goal), idle)
            return low, high, bool(engaged or (start & (gap > 0)).any())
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
        return low, high, engaged
