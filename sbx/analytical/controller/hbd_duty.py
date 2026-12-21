"""On/off air handlers once most of their zones have emptied, with a learned overshoot (PLAN.md, Dec 19), on top of WarmupHBD.

A running handler passes the damper-floor flow through every box, wanted or not. Late in the day most of that goes to zones
whose occupants have left. Exact temperature responses (results/m85_duty.py) say one step on, `off` steps off is then cheaper,
if the zones still in use are taken far enough inside the band to be at its edge, not past it, when the off steps end. HBD's
one-node model predicts that rebound badly (why hbd_pulse lost), so here each zone learns it: what it missed the band by after
the last off step is added to its next overshoot.

params["duty"] = {"released": 0.6,   # share of a handler's zones released from which it alternates (> 1: never)
                  "off": 1,          # steps off after each step on
                  "k_kw": 0.5,       # first overshoot, K per kW of the zone's steady heat
                  "learn": 0.7, "max_k": 2.0}
"""
from __future__ import annotations

import numpy as np

from sbx.analytical.controller.hbd_warmup import WarmupHBD


class DutyHBD(WarmupHBD):
    DUTY = {"released": 0.6, "off": 1, "k_kw": 0.5, "learn": 0.7, "max_k": 2.0}

    def __init__(self, meta, spec, params=None):
        params = dict(params or {})
        self.duty = {**self.DUTY, **(params.pop("duty", None) or {})}
        super().__init__(meta, spec, params)

    def reset(self):
        super().reset()
        self.day_on = False
        self.over_low, self.over_high = np.zeros(self.nz), np.zeros(self.nz)   # K inside the band at the end of an on step
        self.steady_w = np.zeros(self.nz)                                      # W into each zone, last always-on step
        self.phase_of = {}                                                     # first zone of a handler -> step of its cycle
        self.dstats = {"on": 0, "off": 0}

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self.day_on = bool(now and engaged and self.leaving and not self.day_off)
        return low, high, now, engaged

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        args = (load, mass, outside, water, max_flow)
        key, cfg = int(group[0]), self.duty
        gone = self.released[group]
        if not (self.day_on and engaged and cfg["released"] <= gone.mean() < 1.0):
            self.phase_of.pop(key, None)
            plan = super()._dispatch(group, temp, low, high, *args, engaged)
            if plan["run"]:
                self.steady_w[group] = plan["conductance"] * (plan["supply"] - temp) + plan["coil"]
            return plan
        step = self.phase_of.get(key)
        if step is None:
            first = float(cfg["k_kw"]) * self.steady_w[group] / 1000.0
            self.over_low[group], self.over_high[group] = np.maximum(first, 0.0), np.maximum(-first, 0.0)
            step = 0
        elif step == 0:                                    # the off steps are over: what was missed or left over?
            self.over_low[group] += float(cfg["learn"]) * (low - temp)
            self.over_high[group] += float(cfg["learn"]) * (temp - high)
        self.over_low[group] = np.clip(self.over_low[group], 0.0, float(cfg["max_k"]))
        self.over_high[group] = np.clip(self.over_high[group], 0.0, float(cfg["max_k"]))
        self.phase_of[key] = (step + 1) % (int(cfg["off"]) + 1)
        if step:
            self.dstats["off"] += 1
            return super()._dispatch(group, temp, low, high, *args, False)
        self.dstats["on"] += 1
        mid = 0.5 * (low + high)
        return super()._dispatch(group, temp,
                                 np.where(gone, low, np.minimum(low + self.over_low[group], mid)),
                                 np.where(gone, high, np.maximum(high - self.over_high[group], mid)), *args, engaged)

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(), "duty": self.dstats}
