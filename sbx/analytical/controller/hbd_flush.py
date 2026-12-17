"""Zone-selective night flushing on top of TrackedRegimeHBD (PLAN.md, Dec 16).

HBD is one-step greedy: a zone with surplus heat floats to the upper comfort limit and is then held there by the
chiller, even when the outside air of the night before could have cooled the building's mass for the price of a fan.
This class stores that cold in the last `hours` before a working day:

- Demand per zone: the chiller heat removed on its last working day, plus what that day's flush had already covered
  (`retain` x the heat it removed). Zones that never use the chiller, and zones whose coils ran on the last working
  day, are never flushed. Tonight's budget is demand / retain.
- A zone is flushed only while the outside air is at least `min_dt` colder than its mass. Airflow balances the marginal
  fan power against the marginal heat drawn from the mass, G* = k (sqrt(v (Tm - To) / f) - 1), with k the air-to-mass
  coupling, f the fan's fuel W per W/K and v the fuel value of 1 W removed: `price` x retain x chiller price, times
  exp((3.5 - hours left) / `tau_h`) because cold stored later keeps better.
- A building whose coils ran for more than `max_heat` of its chiller fuel over its last `heat_days` working days is not
  flushed at all: in mixed seasons the cold leaks into neighbouring zones and is bought back as gas.
- The zone air is kept above `air_low`, and above `late_low` once the warm-up has started, so the morning does not have
  to buy the heat back. Flushing stops `until_h` before the start.
- Before the first working day nothing is measured: zones above the upper limit in a building that is mostly above it
  while idle get `prior_wh_m2` as their demand.

params["flush"] overrides the defaults in `FlushHBD.FLUSH`.
"""
from __future__ import annotations

import math

import numpy as np

from sbx.analytical.controller.hbd_tracked import TrackedRegimeHBD


class FlushHBD(TrackedRegimeHBD):
    FLUSH = {"hours": 8.0, "until_h": 0.3, "retain": 0.65, "tau_h": 8.0, "price": 1.2, "air_low": 293.6,
             "late_low": 294.4, "gas_penalty": 0.7, "heat_wh_m2": 2.0, "min_wh_m2": 10.0, "min_dt": 2.0,
             "max_heat": 0.12, "heat_days": 2, "prior_wh_m2": 60.0}

    def __init__(self, meta, spec, params=None):
        params = dict(params or {})
        self.fl = {**self.FLUSH, **(params.pop("flush", None) or {})}
        super().__init__(meta, spec, params)

    def reset(self):
        super().reset()
        n = self.nz
        self.chilled = np.zeros(n)        # J the chiller took out of each zone today
        self.heated = np.zeros(n)         # J of coil heat since last evening
        self.stored = np.zeros(n)         # J the flush took out since last evening
        self.demand = np.zeros(n)         # J, last working day: chiller + what the flush covered
        self.budget = np.zeros(n)         # J the flush may still take out tonight
        self.need_heat = np.zeros(n, dtype=bool)
        self.days = []                    # (coil heat, chiller fuel) of the building on the last working days
        self.heating_season = True        # it heated noticeably on them: flushed cold would be bought back as gas
        self.was_now = False
        self.peak_today = 0.0
        self.phase, self.late, self.worth = "off", False, 1.0
        self.fstats = {"night_steps": 0}

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        fl = self.fl
        if self.was_now and not now:
            if self.peak_today > 0:              # a holiday says nothing about the next working day
                self.demand = self.chilled + float(fl["retain"]) * self.stored
                self.need_heat = self.heated > float(fl["heat_wh_m2"]) * 3600.0 * self.area
                self.days.append((float(self.heated.sum()),
                                  self.ELECTRIC_WEIGHT / self.COOLING_COP * float(self.demand.sum())))
                del self.days[:-int(fl["heat_days"])]
                heat, cooling = np.sum(self.days, axis=0)
                self.heating_season = bool(heat > float(fl["max_heat"]) * cooling)
            self.chilled[:] = 0.0
            self.heated[:] = 0.0
            self.stored[:] = 0.0
        if now:
            count = float(obs[self.count_col]) if self.count_col is not None else 1.0
            self.peak_today = max(self.peak_today if self.was_now else 0.0, count)
        self.was_now = now
        wait = 0.0 if now else self._hours_to_start(hour, day)
        self.late = False
        self.worth = math.exp((3.5 - wait) / float(fl["tau_h"]))      # cold stored later keeps better
        if not self.days and self.demand.sum() == 0.0 and fl["prior_wh_m2"] and not now and wait <= float(fl["hours"]):
            # No working day seen yet: an idle building already above the upper limit will need the chiller.
            hot = estimate > self.comfort[1]
            if hot.mean() >= 0.5:
                self.demand = np.where(hot, float(fl["prior_wh_m2"]) * 3600.0 * self.area, 0.0)
                self.heating_season = False
        if engaged:
            self.phase = "on"
            # the last hour before the start has the coldest air: keep flushing where the warm-up has nothing to heat
            self.late = not now and not self.heating_season and wait > float(fl["until_h"])
        elif not now and not self.heating_season and float(fl["until_h"]) < wait <= float(fl["hours"]):
            self.phase = "night"
        else:
            self.phase = "off"
        demand = np.where(self.demand > float(fl["min_wh_m2"]) * 3600.0 * self.area, self.demand, 0.0)
        self.budget = np.where(self.need_heat, 0.0, demand / float(fl["retain"])) - self.stored
        return low, high, now, engaged

    def _night(self, group, temp, pull, mass, outside, max_flow, low):
        """Fan-only plan at full outside air, or None if it does not pay."""
        gain, tie = self.gain[group], self.coupling[group]
        gap = np.maximum(mass - outside, 0.0)
        want = (self.budget[group] > 0) & (gap > float(self.fl["min_dt"]))
        if not want.any():
            return None
        v = float(self.fl["price"]) * float(self.fl["retain"]) * self.ELECTRIC_WEIGHT / self.COOLING_COP * self.worth
        worth = np.where(want, v, np.where(self.need_heat[group], -float(self.fl["gas_penalty"]), 0.0))
        room = np.maximum((temp + gain * pull - low * (1.0 + gain * tie)) / (gain * max(low - outside, 0.5)), 0.0)
        best = None
        for p in self.PRESSURES[:4]:
            full = self.AIR_WK * max_flow * math.sqrt(p / self.DESIGN_PRESSURE)
            fan = 2.0 * p / self.FAN_EFFICIENCY / self.AIR_WK * self.ELECTRIC_WEIGHT
            g = np.where(want, tie * (np.sqrt(v * gap / fan) - 1.0), 0.0)
            g = np.clip(np.minimum(g, room), self.DAMPER_FLOOR * full, full)
            worth_w = float(np.sum(worth * g * tie / (g + tie) * gap)) - fan * float(g.sum())
            if best is None or worth_w > best[0]:
                best = (worth_w, p, g, full)
        worth_w, p, g, full = best
        if worth_w <= 0.0:
            return None
        return {"run": 1, "pressure": float(p), "setpoint": 305.0, "recirc": 0.0,
                "damper": np.clip(g / full, self.DAMPER_FLOOR, 1.0), "conductance": g,
                "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": 0.0}

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        if self.phase == "night" and not plan["run"]:
            flush = self._night(group, temp, load + self.coupling[group] * mass, mass, outside, max_flow,
                                float(self.fl["air_low"]))
            if flush is not None:
                self.fstats["night_steps"] += 1
                self.stored[group] += self.STEP_SECONDS * np.maximum(flush["conductance"] * (temp - outside), 0.0)
                return flush
        if self.late and plan["coil"].sum() <= 1.0:
            flush = self._night(group, temp, load + self.coupling[group] * mass, mass, outside, max_flow,
                                float(self.fl["late_low"]))
            if flush is not None and flush["conductance"].sum() > plan["conductance"].sum():
                self.fstats["night_steps"] += 1
                self.stored[group] += self.STEP_SECONDS * np.maximum(flush["conductance"] * (temp - outside), 0.0)
                return flush
        if plan["run"] and self.phase == "on":
            g, sup, w = plan["conductance"], plan["supply"], self.last_flow[group]
            back = float(np.sum(w * temp) / max(np.sum(w), 1e-9))
            lift = max(plan["recirc"] * back + (1.0 - plan["recirc"]) * outside - float(sup[0]), 0.0)
            self.chilled[group] += self.STEP_SECONDS * np.where(
                plan["coil"] <= 1.0, np.clip(g * lift, 0.0, np.maximum(g * (temp - sup), 0.0)), 0.0)
        self.heated[group] += self.STEP_SECONDS * plan["coil"]
        return plan

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(), "flush": self.fstats}
