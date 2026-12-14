"""HBD with two parameter sets chosen by the weather: `mild` normally, `cold` in deep cold.

Why: h1 (CMA-ES over the notebook's 23 constants) gained +1.2..+2.2% in every split outside Fairbanks winter and lost
-3.8..-4.6% inside it. One parameter set cannot have both, but the outdoor temperature is in every observation.

The regime follows an exponential moving average of the outdoor temperature (time constant `tau_hours`) with
hysteresis: it switches to `cold` when the average falls below `threshold_c - hysteresis_k / 2` and back to `mild` when
it rises above `threshold_c + hysteresis_k / 2`. The first outdoor reading sets the starting regime.

Parameter file (works with `sbx.evaluate --policies sbx.analytical.controller.hbd_regime:RegimeHBD@file.json`):

    {"params": {"mild": {...TunableHBD params...}, "cold": {...}, "threshold_c": -12.0,
                "tau_hours": 24.0, "hysteresis_k": 4.0}}

Both sets are applied on top of the notebook defaults; an empty set means the untuned notebook. On a switch the
zone model carries over: the learned gain is rescaled by the change in ZONE_J_PER_M2K and the air-to-mass coupling
is recomputed from MASS_W_PER_M2K. The learned load and mode step are kept (they are estimated online either way).
With identical sets the policy is exactly TunableHBD with that set (tests/test_hbd_regime.py).
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from sbx.analytical.controller.hbd_tunable import BASE, DEFAULTS, PARAMS

REGIME_KEYS = {"mild", "cold", "threshold_c", "tau_hours", "hysteresis_k"}


def _checked(params: Mapping[str, float] | None, which: str) -> dict[str, float]:
    p = dict(params or {})
    unknown = set(p) - set(PARAMS)
    if unknown:
        raise ValueError(f"Unknown {which} parameters: {sorted(unknown)}")
    return {**DEFAULTS, **{k: float(v) for k, v in p.items()}}


class RegimeHBD(BASE):
    """HeatBalanceDispatchPolicy switching between a `mild` and a `cold` constant set by the outdoor temperature."""

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None,
                 params: Mapping[str, Any] | None = None) -> None:
        cfg = dict(params or {})
        unknown = set(cfg) - REGIME_KEYS
        if unknown:
            raise ValueError(f"Unknown regime keys: {sorted(unknown)} (expected {sorted(REGIME_KEYS)})")
        self.sets = {"mild": _checked(cfg.get("mild"), "mild"), "cold": _checked(cfg.get("cold"), "cold")}
        self.threshold_k = 273.15 + float(cfg.get("threshold_c", -12.0))
        self.hysteresis_k = float(cfg.get("hysteresis_k", 4.0))
        self.alpha = 1.0 / max(1.0, float(cfg.get("tau_hours", 24.0)) * 12.0)
        self.regime = "mild"
        self._set_constants(self.sets["mild"])
        super().__init__(building_meta_data, action_spec)

    def reset(self):
        super().reset()
        self.outside_ema = None
        self.regime_steps = {"mild": 0, "cold": 0}
        self.switches = 0

    def _set_constants(self, values: Mapping[str, float]) -> None:
        for k, v in values.items():
            if v != DEFAULTS[k]:
                setattr(self, k, v)
            elif k in vars(self):
                delattr(self, k)  # back to the class (notebook) value

    def _switch(self, regime: str) -> None:
        old_zone_j = self.ZONE_J_PER_M2K
        self._set_constants(self.sets[regime])
        self.regime = regime
        self.switches += 1
        ratio = old_zone_j / self.ZONE_J_PER_M2K
        self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)
        self.gain = np.clip(self.gain * ratio, 0.35 * self.gain0, 3.0 * self.gain0)
        self.coupling = self.MASS_W_PER_M2K * self.area

    def _decide(self, obs):
        arr = np.asarray(obs, dtype=float).reshape(-1)
        temps = [self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan) for c in self.outside_col if c is not None]
        temps = [t for t in temps if np.isfinite(t)]
        if temps:
            now = float(np.mean(temps))
            first = self.outside_ema is None
            self.outside_ema = now if first else self.outside_ema + self.alpha * (now - self.outside_ema)
            half = 0.5 * self.hysteresis_k
            if first:
                target = "cold" if self.outside_ema < self.threshold_k else "mild"
            elif self.regime == "mild" and self.outside_ema < self.threshold_k - half:
                target = "cold"
            elif self.regime == "cold" and self.outside_ema > self.threshold_k + half:
                target = "mild"
            else:
                target = self.regime
            if target != self.regime:
                self._switch(target)
        self.regime_steps[self.regime] += 1
        return super()._decide(obs)

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(), "regime_cold_share":
                self.regime_steps["cold"] / max(1, sum(self.regime_steps.values())), "regime_switches": self.switches}
