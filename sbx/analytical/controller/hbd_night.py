"""Experiment: HBD with a night floor before workdays (the notebook lets the building free-float overnight).

Ventilation makes daytime heat expensive: the air handler always takes >= 30% outdoor air, so each useful watt into
a zone at T_zone costs 1 + 0.3 (T_zone - T_out) / (T_discharge - T_zone) watts of gas, about 2.2 at 21 C zones and
-35 C outside, but about 1.75 at 15 C. Holding a floor overnight costs extra envelope loss but moves part of the
thermal-mass recharge from the day (expensive) to the night (cheaper). This tests whether that pays.

NIGHT_FLOOR_C: zone floor in C while idle; NIGHT_HOURS: only within this many hours of the next workday start.
"""
from __future__ import annotations

import numpy as np

from sbx.analytical.controller.hbd import HeatBalanceDispatchPolicy


class NightFloorHBD(HeatBalanceDispatchPolicy):
    NIGHT_FLOOR_C = 15.0
    NIGHT_HOURS = 8.0

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if engaged or now:
            return low, high, now, engaged
        if self._hours_to_start(hour, day) > self.NIGHT_HOURS:
            return low, high, now, engaged
        floor = np.full(self.nz, 273.15 + self.NIGHT_FLOOR_C)
        return np.maximum(low, floor), high, now, True


def _variant(floor: float, hours: float) -> type:
    return type(f"Night{int(floor)}h{int(hours)}", (NightFloorHBD,), {"NIGHT_FLOOR_C": floor, "NIGHT_HOURS": hours})


Night10h8 = _variant(10.0, 8.0)
Night13h8 = _variant(13.0, 8.0)
Night16h8 = _variant(16.0, 8.0)
Night13h14 = _variant(13.0, 14.0)
Night16h14 = _variant(16.0, 14.0)
Night19h4 = _variant(19.0, 4.0)
