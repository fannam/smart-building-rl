"""RegimeHBD plus a "marker": a known extra cost, added only in one class of scenario, to measure on the public
leaderboard how many hidden scenarios belong to that class (PLAN.md, Dec 10).

The marker runs every air handler at full static pressure with dampers open, maximum recirculation, coils off and no
cooling, for `hours` on Saturdays (Monday = day 0). Nobody is in on Saturdays, so the reward has no comfort term then;
the marker shows up as fan electricity. The reward normalizes energy by a fixed rating per air handler, so the cost
per scenario is roughly the same in any building whose handlers reach their flow cap. Its thermal side effect
(outside air through the building) is measured in the calibration, not assumed away.

Params file: the usual RegimeHBD params plus
    "marker": {"class": "all" | "large" | "cold" | "hot" | "occ2", "hours": [0, 6],
               "min_area_m2": ..., "hot_c": 30.0, "occ_ratio": 1.3}
  all    every scenario (calibration)
  large  total zone floor area >= min_area_m2
  cold   RegimeHBD's cold set is active at the time of the marker
  hot    the outdoor temperature has exceeded hot_c since the start
  occ2   the building has held more than occ_ratio occupants per zone at some point (two per zone)
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from sbx.analytical.controller.hbd_regime import RegimeHBD

SATURDAY = 5


class MarkerHBD(RegimeHBD):
    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None,
                 params: Mapping[str, Any] | None = None) -> None:
        cfg = dict(params or {})
        m = dict(cfg.pop("marker", {}) or {})
        self.marker_class = str(m.get("class", "all"))
        self.marker_hours = tuple(float(h) for h in m.get("hours", (0.0, 6.0)))
        self.min_area_m2 = float(m.get("min_area_m2", 0.0))
        self.hot_k = 273.15 + float(m.get("hot_c", 30.0))
        self.occ_ratio = float(m.get("occ_ratio", 1.3))
        super().__init__(building_meta_data, action_spec, cfg)

    def reset(self):
        super().reset()
        self.max_outside = -np.inf
        self.max_occupants = 0.0
        self.marker_steps = 0

    def _in_class(self) -> bool:
        c = self.marker_class
        if c == "all":
            return True
        if c == "large":
            return float(np.sum(self.area)) >= self.min_area_m2
        if c == "cold":
            return self.regime == "cold"
        if c == "hot":
            return self.max_outside > self.hot_k
        if c == "occ2":
            return self.max_occupants > self.occ_ratio * self.nz
        raise ValueError(f"unknown marker class {c!r}")

    def _decide(self, obs):
        action = super()._decide(obs)
        arr = np.asarray(obs, dtype=float).reshape(-1)
        temps = [self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan) for c in self.outside_col if c is not None]
        temps = [t for t in temps if np.isfinite(t)]
        if temps:
            self.max_outside = max(self.max_outside, max(temps))
        if self.count_col is not None and np.isfinite(arr[self.count_col]):
            self.max_occupants = max(self.max_occupants, float(arr[self.count_col]))
        hour, day = self._clock(arr)
        lo, hi = self.marker_hours
        if day == SATURDAY and lo <= hour < hi and self._in_class():
            self.marker_steps += 1
            cont, disc = action["continuous_action"], action["discrete_action"]
            for a, name in enumerate(self.ahus):
                disc[a] = 1
                cont[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", 305.0, 285.0, 305.0)
                cont[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", 2000.0, 0.0, 2000.0)
                cont[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", self.RECIRCULATION_CAP, 0.0, 1.0)
            cont[self.damper_slot] = self._encode("supply_air_damper_percentage_command", np.ones(self.nz), 0.0, 1.0)
            cont[self.valve_slot] = self._encode("reheat_valve_percentage_command", np.zeros(self.nz), 0.0, 1.0)
        return action

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(), "marker_steps": self.marker_steps}
