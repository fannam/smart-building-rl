"""Duty-cycled air handlers once zones have emptied, on top of WarmupHBD (PLAN.md, Dec 17).

While an air handler runs, every box passes at least the damper-floor flow. In the afternoon that flow goes mostly into
zones whose occupants have left (phoenix_4: 40% of the cooling cost after 16 h). CycleHBD's planner (one deeper step, then
m steps off) is used here only for handlers with at least `min_released` of their zones released.

params["pulse"] = {"min_released": 0.3, "slack": 0.15, "max_off": 3, "mass_credit": 0.8, "min_gain": 0.0}
"""
from __future__ import annotations

import numpy as np

from sbx.analytical.controller.hbd_cycle import CycleHBD
from sbx.analytical.controller.hbd_warmup import WarmupHBD


class GatedCycle(CycleHBD):
    def _dispatch(self, group, *args):
        cfg = self.cycle_cfg
        gone = float(np.mean(self.released[group])) if self.leaving else 0.0
        if gone < cfg["min_released"] or gone >= 1.0:
            return super(CycleHBD, self)._dispatch(group, *args)
        keep = self.COMFORT_W_PER_K                 # a zone's weight grows as the building empties
        own = "COMFORT_W_PER_K" in vars(self)
        self.COMFORT_W_PER_K = keep * max(1.0, self.peak / max(self.count_1 or 1.0, 1.0))
        try:
            return super()._dispatch(group, *args)
        finally:
            if own:
                self.COMFORT_W_PER_K = keep
            else:
                del self.COMFORT_W_PER_K


class PulseHBD(WarmupHBD, GatedCycle):
    PULSE = {"min_released": 0.3, "slack": 0.15, "max_off": 3, "mass_credit": 0.8, "min_gain": 0.0}

    def __init__(self, meta, spec, params=None):
        params = dict(params or {})
        params["cycle"] = {**self.PULSE, **(params.pop("pulse", None) or {})}
        super().__init__(meta, spec, params)
