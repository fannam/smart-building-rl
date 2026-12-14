"""RegimeHBD told the true device constants (stress-suite reference, not a submission).

Params file: the usual RegimeHBD params plus {"device": {"water_factor": 0.108, "fan_efficiency": 0.9,
"recirc_cap": 0.7}}. The gap between this and plain RegimeHBD on a stress variant is what estimating that constant
online could be worth.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from sbx.analytical.controller.hbd_regime import RegimeHBD


class InformedRegimeHBD(RegimeHBD):
    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None,
                 params: Mapping[str, Any] | None = None) -> None:
        cfg = dict(params or {})
        dev = dict(cfg.pop("device", {}) or {})
        if "water_factor" in dev:
            self.COIL_WK = 4180.0 * 1000.0 * float(dev["water_factor"]) / 3600.0
        if "fan_efficiency" in dev:
            self.FAN_EFFICIENCY = float(dev["fan_efficiency"])
        if "recirc_cap" in dev:
            cap = float(dev["recirc_cap"])
            self.RECIRCULATION_CAP = cap
            self.RECIRCULATIONS = np.unique(np.minimum(type(self).RECIRCULATIONS, cap))[::-1]
        super().__init__(building_meta_data, action_spec, cfg)
