"""Tunable wrapper around the public HeatBalanceDispatchPolicy (`hbd.py`, kept verbatim).

Every tuning constant of the notebook controller is exposed as a parameter with search bounds. The policy reads them
as `self.X`, so they are set per instance before the base constructor runs. Plant constants (air and water heat
capacities, simulator limits, the operating-point grid) are physical facts or structure and are not tuned. With no
parameters, `TunableHBD` reproduces `HeatBalanceDispatchPolicy` exactly (tests/test_hbd_tunable.py).
"""
from __future__ import annotations

from typing import Any, Mapping

from sbx.analytical.controller.hbd import HeatBalanceDispatchPolicy
from sbx.analytical.controller.tunable import Spec

BASE = HeatBalanceDispatchPolicy


def _c(name: str, low: float, high: float, log: bool = False, doc: str = "") -> tuple[str, Spec]:
    return name, Spec(float(getattr(BASE, name)), low, high, "constants", log, doc)


PARAMS: dict[str, Spec] = dict([
    # dispatch objective
    _c("ELECTRIC_WEIGHT", 1.0, 3.0, doc="W of gas one W of electricity is worth in the dispatch cost"),
    _c("COMFORT_W_PER_K", 5e3, 2e5, log=True, doc="dispatch cost of one zone-kelvin outside the target band"),
    # zone observer
    _c("ZONE_J_PER_M2K", 1500.0, 8000.0, log=True, doc="room air heat capacity per m2 (prior)"),
    _c("MASS_W_PER_M2K", 2.0, 30.0, log=True, doc="room air to thermal mass coupling per m2"),
    _c("MASS_RATE", 0.005, 0.1, log=True, doc="share of the air-to-mass gap the mass closes per step"),
    _c("GAIN_STEP_W_PER_M2", 0.0, 25.0, doc="initial internal-gain step at comfort-mode changes"),
    _c("DISTURBANCE_RATE", 0.1, 0.9, doc="update rate of the unmodelled load"),
    _c("GAIN_RATE", 0.0, 0.15, doc="update rate of the zone gain"),
    # comfort targets
    _c("BASE_MARGIN", 0.0, 0.3, doc="K inside the comfort band"),
    _c("MARGIN_SIGMA", 0.0, 6.0, doc="extra margin per K of observer noise"),
    _c("MAX_MARGIN", 0.1, 1.0, doc="K, cap on the margin"),
    _c("SETBACK_COLD", 2.0, 20.0, doc="K below the comfort low limit when idle"),
    _c("SETBACK_WARM", 2.0, 15.0, doc="K above the comfort high limit when idle"),
    _c("EMPTY_CONFIRM_HOURS", 0.25, 3.0, doc="h of an empty building before setback in comfort hours"),
    # morning start
    _c("LEAD_BASE_HOURS", 0.0, 2.0, doc="h of warm-up lead before the comfort period"),
    _c("LEAD_HOURS_PER_K", 0.0, 0.4, doc="extra lead per K of gap"),
    _c("LEAD_MIN_HOURS", 0.0, 2.0),
    _c("LEAD_MAX_HOURS", 1.0, 8.0),
    # hot water
    _c("HOT_WATER_ACTIVE", 315.0, 350.0, doc="K, loop setpoint while coils heat"),
    _c("HOT_WATER_IDLE", 310.0, 340.0, doc="K, loop setpoint when idle"),
    _c("HOT_WATER_BOOST", 335.0, 350.0, doc="K, loop setpoint when coils are near their limit"),
    # occupancy sensing: how far a zone proven empty may drift
    _c("OCC_RELEASE_COLD", 0.0, 10.0, doc="K below the comfort low limit for a released zone"),
    _c("OCC_RELEASE_WARM", 0.0, 15.0, doc="K above the comfort high limit for a released zone"),
])

DEFAULTS = {k: s.default for k, s in PARAMS.items()}


class TunableHBD(BASE):
    """`HeatBalanceDispatchPolicy` with its tuning constants overridable through `params`."""

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None,
                 params: Mapping[str, float] | None = None) -> None:
        p = dict(DEFAULTS)
        if params:
            unknown = set(params) - set(PARAMS)
            if unknown:
                raise ValueError(f"Unknown parameters: {sorted(unknown)}")
            p.update({k: float(v) for k, v in params.items()})
        self.params = p
        for k, v in p.items():
            if v != DEFAULTS[k]:
                setattr(self, k, v)
        super().__init__(building_meta_data, action_spec)
