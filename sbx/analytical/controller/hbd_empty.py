"""When is an empty building an empty day? Experiment on top of WarmupHBD (p23); not in any submission (PLAN.md, Dec 23).

HBD sets the building back if nobody is in EMPTY_CONFIRM_HOURS (15 minutes) after the start. A small building is sometimes still empty
then on a normal day. Here the controller learns how many people are usually in at each time of the morning; if that is m, nobody has
come yet with probability about exp(-m), and it waits until m reaches `usual`, at most 2 hours.

params["empty"] = {"usual": 6.0,     # people; 0: exactly WarmupHBD
                   "first": 0.5}     # hours to wait before any working day was seen
"""
from __future__ import annotations

import numpy as np

from sbx.analytical.controller.hbd_warmup import WarmupHBD


class EmptyDayHBD(WarmupHBD):
    EMPTY = {"usual": 6.0, "first": 0.5}

    def __init__(self, meta, spec, params=None):
        params = dict(params or {})
        self.em = {**self.EMPTY, **(params.pop("empty", None) or {})}
        super().__init__(meta, spec, params)

    def reset(self):
        super().reset()
        self.today, self.mornings = {}, []

    def _empty_wait(self, obs, hour):
        now = obs[self.now_col] > 0.5 if self.now_col is not None else self.day_start <= hour < self.day_end
        if not now:
            if self.today and max(self.today.values()) > 0:       # a holiday says nothing about arrivals
                self.mornings.append(self.today)
            self.today = {}
            return self.EMPTY_CONFIRM_HOURS
        k = int(round((hour - self.day_start) % 24.0 * 12.0))
        self.today[k] = float(np.nan_to_num(obs[self.count_col])) if self.count_col is not None else 1.0
        if max(self.today.values()) > 0:
            return self.EMPTY_CONFIRM_HOURS
        if not self.mornings:
            return max(self.EMPTY_CONFIRM_HOURS, float(self.em["first"]))
        usual = float(np.mean([m.get(k, 0.0) for m in self.mornings]))
        return self.EMPTY_CONFIRM_HOURS if usual >= float(self.em["usual"]) else 2.0

    def _targets(self, obs, estimate, hour, day):
        keep = self.EMPTY_CONFIRM_HOURS
        if self.em["usual"]:
            self.EMPTY_CONFIRM_HOURS = self._empty_wait(obs, hour)
        try:
            return super()._targets(obs, estimate, hour, day)
        finally:
            self.EMPTY_CONFIRM_HOURS = keep
