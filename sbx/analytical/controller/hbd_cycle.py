"""Duty-cycled air handlers on top of TrackedRegimeHBD.

While an air handler runs, every one of its boxes passes at least the damper-floor flow (~0.063 m3/s at 200 Pa), 30% of
it outside air, whether the zone needs it or not. HBD holds each zone exactly on its band edge, so some zone always
needs a little and the handler runs all day. Here the planner also considers running one step with the zones pushed far
enough inside the band that the handler can then stay off for m steps, and picks the cheapest average cost per step
from HBD's own zone model. The off steps need no extra logic: HBD already turns a handler off when no zone would leave
its band.

Dead end (PLAN.md, Dec 16): 0 to -6% on six kit scenarios. Kept for the record.

params["cycle"] = {"max_off": 4, "mass_credit": 0.8, "min_gain": 0.0}
"""
from __future__ import annotations

import math

import numpy as np

from sbx.analytical.controller.hbd_tracked import TrackedRegimeHBD


class CycleHBD(TrackedRegimeHBD):
    CYCLE = {"max_off": 4, "mass_credit": 0.8, "min_gain": 0.0, "slack": 0.0}

    def __init__(self, meta, spec, params=None):
        params = dict(params or {})
        self.cycle_cfg = {**self.CYCLE, **(params.pop("cycle", None) or {})}
        super().__init__(meta, spec, params)

    def reset(self):
        super().reset()
        self.in_comfort = False
        self.cstats = {"on": 0, "off": 0, "planned": [0] * 12, "floor": 0.0, "air": 0.0}

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self.in_comfort = bool(now and engaged)
        return low, high, now, engaged

    def _solve(self, group, temp, low, high, pull, gain, tie, outside, water, max_flow, weights):
        """HBD's dispatch for given targets: (energy cost W, plan, zone temperatures after the step)."""
        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
        p, s, r = self.grid_p, self.grid_s, self.grid_r
        mixed = r * back + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]
        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]
        least = self.DAMPER_FLOOR * full
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi, nl, nh = low[None, :], high[None, :], need_low[None, :], need_high[None, :]
        heat = least * (supply - lo) < nl
        span = np.maximum(hot - lo, 0.5)
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        g_heat = np.where(supply > lo + 0.5, np.clip(nl / np.maximum(supply - lo, 0.5), least, full), g_heat)
        coil = np.clip(nl + g_heat * (lo - supply), 0.0, np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap))
        cool = least * (supply - hi) > nh
        g_cool = np.where(supply < hi - 0.3, np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
                          np.where(supply < temp[None, :], full, least))
        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)
        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :]))
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        energy = self.ELECTRIC_WEIGHT * (fan + chiller) + coil.sum(axis=1)
        best = int(np.argmin(energy + self.COMFORT_W_PER_K * miss.sum(axis=1)))
        sup = float(supply[best, 0])
        # marginal W of fuel per W delivered to a zone at its edge (heating +, cooling -, floating 0)
        up = (hot - sup) / np.maximum(hot - low, 0.5)
        down = self.ELECTRIC_WEIGHT / self.COOLING_COP * max(float(mixed[best]) - sup, 0.0) / np.maximum(high - sup, 0.5)
        price = np.where(heat[best], up, np.where(cool[best], -down, 0.0))
        plan = {"run": 1, "pressure": float(p[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
                "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
                "conductance": conductance[best], "supply": np.full(group.size, sup), "coil": coil[best],
                "miss": float(miss[best].sum())}
        return float(energy[best]), plan, after[best], price

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        base = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        if not self.in_comfort or self.cycle_cfg["max_off"] < 1:
            return base
        if not base["run"]:
            self.cstats["off"] += 1
            return base
        self.cstats["on"] += 1
        gain, tie = self.gain[group], self.coupling[group]
        pull = load + tie * mass
        weights = self.last_flow[group]
        args = (pull, gain, tie, outside, water, max_flow, weights)

        def violation(t):
            return self.COMFORT_W_PER_K * float(np.sum(np.maximum(low - t, 0.0) + np.maximum(t - high, 0.0)))

        # hold: this step, then the steady cost of staying on the edge
        e0, plan0, t0, price = self._solve(group, temp, low, high, *args)
        e_hold, _, t1, price = self._solve(group, t0, low, high, *args)
        c0, c_hold = e0 + violation(t0), e_hold + violation(t1)
        kappa = float(self.cycle_cfg["mass_credit"])
        best_gain, best_plan, best_m = float(self.cycle_cfg["min_gain"]) * c_hold, plan0, 0
        lo, hi = low.copy(), high.copy()
        slack = float(self.cycle_cfg["slack"])
        decay = 1.0 + gain * tie
        for m in range(1, int(self.cycle_cfg["max_off"]) + 1):
            # band the on-step must reach for the zones to stay inside for m off steps
            lo = np.maximum(low + slack, lo * decay - gain * pull)
            hi = np.minimum(high - slack, hi * decay - gain * pull)
            lo_m = np.minimum(lo, high)
            hi_m = np.maximum(np.maximum(hi, low), lo_m)
            lo_m = np.minimum(lo_m, hi_m)
            e, plan, t, _ = self._solve(group, temp, lo_m, hi_m, *args)
            total = e + violation(t)
            credit = float(np.sum(price * tie * (t - t0)))
            for _ in range(m):
                t = (t + gain * pull) / decay
                total += violation(t)
                credit += float(np.sum(price * tie * (t - t1)))
            saving = (c0 + m * c_hold - total + kappa * credit) / (m + 1)
            if saving > best_gain:
                best_gain, best_plan, best_m = saving, plan, m
        self.cstats["planned"][best_m] += 1
        return best_plan

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(), "cycle": self.cstats}
