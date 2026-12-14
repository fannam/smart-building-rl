"""Experiment: HBD with a per-zone, capacity-aware optimal start.

Diagnosis (Dec 5, building_1027/fairbanks_0205): in deep cold the largest zones are capacity-limited. The coil is at
its water-side cap (pump 20 bar, valve open, 350 K water, ~43 kW) and also at the 308 K discharge limit, while the
supply air is -2..+5 C (30% outdoor air at -38 C), so a zone nets ~24 kW and warms ~0.9 K/h. After a weekend those
zones start near 2 C and stay below the band all morning. HBD's building-wide lead (capped at 3 h, adapted x1.3 per
late morning, blind to weekends) cannot fix this.

Here every zone is simulated forward with HBD's own identified heat balance at full heating capacity. A zone starts
heating as soon as it would otherwise miss the band at the next comfort start (looking up to OSTART_HORIZON_H ahead,
so a Monday can start on Sunday). Once started it stays engaged until the comfort period. Zones that warm fast keep
HBD's behaviour unchanged.
"""
from __future__ import annotations

import math

import numpy as np

from sbx.analytical.controller.hbd import HeatBalanceDispatchPolicy


class OptimalStartHBD(HeatBalanceDispatchPolicy):
    OSTART_HORIZON_H = 30.0     # look this far ahead for the next comfort start
    OSTART_SLACK_STEPS = 3      # start this many steps before the predicted deadline
    OSTART_TARGET_K = 0.0       # aim this far above the comfort low limit
    OSTART_EVERY = 3            # re-plan every n steps
    OSTART_LATCH = True         # keep a started zone engaged until the comfort period (v1; holds it at the band)

    def reset(self):
        super().reset()
        self.prestart = np.zeros(self.nz, dtype=bool)
        self._ostart_outside = 273.15
        self._ostart_water = self.HOT_WATER_BOOST

    def _decide(self, obs):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        if self.outside_col and self.outside_col[0] is not None:
            self._ostart_outside = float(np.mean([self._kelvin(obs_arr[c], "outside_air_temperature_sensor", 290.0)
                                                  for c in self.outside_col if c is not None]))
        return super()._decide(obs)

    def _steps_needed(self, temp, horizon, target):
        """Steps each zone needs at full heating capacity to reach `target` (inf if not within `horizon`)."""
        outside = self._ostart_outside
        water = self._ostart_water
        coil_cap = self.COIL_WK * math.sqrt(20.0)
        max_g = self.AIR_WK * 2.0
        load = self._mode_load(False)
        mass = self.mass.copy() if self.mass is not None else temp.copy()
        t = temp.copy()
        need = np.full(self.nz, np.inf)
        done = t >= target
        need[done] = 0
        for n in range(1, int(horizon) + 1):
            supply = self.RECIRCULATION_CAP * t + (1.0 - self.RECIRCULATION_CAP) * outside
            water_cap = coil_cap * np.maximum(water - supply, 0.0)
            g = np.clip(water_cap / np.maximum(self.DISCHARGE_LIMIT - supply, 0.5), self.AIR_WK * 0.05, max_g)
            coil = np.minimum(water_cap, g * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0))
            t = (t + self.gain * (coil + g * supply + self.coupling * mass + load)) / (
                1.0 + self.gain * (g + self.coupling))
            mass = mass + self.MASS_RATE * (t - mass)
            hit = ~done & (t >= target)
            need[hit] = n
            done |= hit
            if done.all():
                break
        return need

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now:
            self.prestart[:] = False
            return low, high, now, engaged
        wait = self._hours_to_start(hour, day)
        if wait > self.OSTART_HORIZON_H:
            self.prestart[:] = False
            return low, high, now, engaged
        target = self.comfort[0] + self.OSTART_TARGET_K
        if self.k % self.OSTART_EVERY == 0:
            steps_left = wait * 12.0
            below = estimate < target
            need = self._steps_needed(estimate, steps_left, target)
            late = ~np.isfinite(need) | (need >= steps_left - self.OSTART_SLACK_STEPS)
            if self.OSTART_LATCH:
                self.prestart |= late & below
            else:  # just in time: full heat while behind schedule, coast once ahead of it
                self.prestart = late & below
        if self.prestart.any():
            low = np.where(self.prestart, np.maximum(low, self.comfort[0]), low)
            return low, high, now, True
        return low, high, now, engaged


class JustInTimeHBD(OptimalStartHBD):
    """No latch, re-planned every step: a zone heats at full power only while it is behind schedule."""
    OSTART_LATCH = False
    OSTART_EVERY = 1


class JustInTimeSlack6HBD(JustInTimeHBD):
    OSTART_SLACK_STEPS = 6


class JustInTimeShort2HBD(JustInTimeHBD):
    """Aim 2 K below the band at the comfort start; HBD finishes the climb after it."""
    OSTART_TARGET_K = -2.0


class JustInTimeShort4HBD(JustInTimeHBD):
    OSTART_TARGET_K = -4.0


class JustInTimeH12HBD(JustInTimeHBD):
    """Look at most 12 h ahead: no Sunday-daytime preheating."""
    OSTART_HORIZON_H = 12.0
