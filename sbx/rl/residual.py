"""p12 (TrackedRegimeHBD) with a learned residual on its own targets, not on its actuator commands.

Why targets: the public residual-PPO notebook added corrections to damper/valve commands under a per-zone PI loop,
and the loop's integral cancelled them; the levers that set most of the gas (warm-up start, which units run) stayed
out of reach. HBD instead *solves* for the cheapest operating point that keeps each zone inside [low, high], so a
shift of [low, high] is followed, not fought, and the dispatcher still picks pressures, setpoints and on/off.

Action (all in [-1, 1], scaled here; zero = p12 exactly, tests/test_rl_residual.py):
  per zone   : shift of the zone's lower limit and of its upper limit       (x ZONE_SHIFT_K kelvin)
  building   : hot-water target offset                                      (x HOT_WATER_K kelvin)
               comfort weight factor exp(a * COMFORT_LOG)                    (dispatch's price of a zone-kelvin)
               warm-up lead factor exp(a * LEAD_LOG)                         (multiplies HBD's self-tuned lead)

The caller sets `self.rl_action = (zone[nz, 2], glob[3])` before each `get_action(obs)`; `features(obs)` gives the
network inputs from the observation and the controller's own state (call it before `get_action` on the same obs).
"""
from __future__ import annotations

import math

import numpy as np

from sbx.analytical.controller.hbd_tracked import TrackedRegimeHBD

ZONE_FEATURES = 12
GLOBAL_FEATURES = 20
ZONE_OUT = 2
GLOBAL_OUT = 3
_MISSING = object()
_HW = ("HOT_WATER_ACTIVE", "HOT_WATER_IDLE", "HOT_WATER_BOOST")


class ResidualMixin:
    """The residual itself, over any controller of the HBD chain (p12: ResidualHBD below; p23: sbx/rl/daily.py)."""

    ZONE_SHIFT_K = 1.0
    HOT_WATER_K = 8.0
    COMFORT_LOG = math.log(2.0)
    LEAD_LOG = math.log(2.0)

    def reset(self):
        super().reset()
        self.rl_action = None
        self._saved = {}
        self.last_engaged = False

    # ---------------------------------------------------------------- residual
    def _push(self, name, value):
        if name not in self._saved:
            self._saved[name] = self.__dict__.get(name, _MISSING)
        setattr(self, name, value)

    def _pop_all(self):
        for name, old in self._saved.items():
            if old is _MISSING:
                self.__dict__.pop(name, None)
            else:
                setattr(self, name, old)
        self._saved = {}

    def _targets(self, obs, estimate, hour, day):
        act = self.rl_action
        if act is None:
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            self.last_engaged = engaged
            return low, high, now, engaged
        zone, glob = act
        glob = np.clip(np.asarray(glob, dtype=float), -1.0, 1.0)
        zone = np.clip(np.asarray(zone, dtype=float), -1.0, 1.0)
        # Lead: scale HBD's self-tuned lead for this call only, keep its own morning update.
        f = math.exp(glob[2] * self.LEAD_LOG)
        base = self.lead_scale
        self.lead_scale = base * f
        # Scale the limits too: the tuned mild set sits on LEAD_MIN_HOURS, where scaling only the lead did nothing.
        for name in ("LEAD_MIN_HOURS", "LEAD_MAX_HOURS"):
            self._push(name, getattr(self, name) * f)
        if f != 1.0 and getattr(self, "wu", {}).get("deep_k"):   # WarmupHBD's lead after a cold night is a floor of its own
            self._push("wu", {**self.wu, "deep_k": float(self.wu["deep_k"]) * f, "deep_max": float(self.wu["deep_max"]) * f})
        scaled = self.lead_scale
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        # Unchanged: restore exactly (x * f / f every step would drift). Changed: the morning update, kept without f.
        self.lead_scale = base if self.lead_scale == scaled else self.lead_scale / f
        # Constants used later in this step's dispatch and hot-water choice; restored after the step.
        # Set here (inside _decide, after RegimeHBD's switch) so a regime switch cannot be undone by the restore.
        self._push("COMFORT_W_PER_K", self.COMFORT_W_PER_K * math.exp(glob[1] * self.COMFORT_LOG))
        for name in _HW:
            self._push(name, float(np.clip(getattr(self, name) + glob[0] * self.HOT_WATER_K, 300.0, 350.0)))
        if engaged:
            low = low + zone[:, 0] * self.ZONE_SHIFT_K
            high = high + zone[:, 1] * self.ZONE_SHIFT_K
            mid = 0.5 * (low + high)
            low, high = np.minimum(low, mid - 0.1), np.maximum(high, mid + 0.1)
        self.last_engaged = engaged
        return low, high, now, engaged

    def _decide(self, obs):
        try:
            return super()._decide(obs)
        finally:
            self._pop_all()

    # ---------------------------------------------------------------- features
    def features(self, obs) -> tuple[np.ndarray, np.ndarray]:
        """(zone [nz, ZONE_FEATURES], global [GLOBAL_FEATURES]) from obs and state before this step's decision."""
        obs = np.asarray(obs, dtype=float).reshape(-1)
        temp = self._zone_temperatures(obs)
        lo_c, hi_c = self.comfort
        if getattr(self, "debug", None) is not None:
            _, low, high, _ = self.debug
        else:
            low, high = np.full(self.nz, lo_c), np.full(self.nz, hi_c)
        if self.applied:
            conductance, _, delivered, _, mass = self.applied[-1]
        else:
            conductance = delivered = np.zeros(self.nz)
            mass = temp
        area = np.maximum(self.area, 1.0)
        nhat = getattr(self, "nhat", np.zeros(self.nz))
        entered = getattr(self, "entered", np.zeros(self.nz, dtype=bool))
        z = np.stack([
            (temp - lo_c) / 5.0,
            (temp - hi_c) / 5.0,
            np.clip((low - temp) / 5.0, -4.0, 4.0),
            np.clip((high - temp) / 5.0, -4.0, 4.0),
            (np.asarray(mass, dtype=float) - temp) / 2.0,
            np.clip(delivered / area / 50.0, 0.0, 10.0),
            np.clip(conductance / area / 20.0, 0.0, 10.0),
            self.released.astype(float),
            np.clip(nhat, 0.0, 4.0) / 2.0,
            entered.astype(float),
            np.log(area / 100.0),
            np.clip(self.noise, 0.0, 1.0) * 5.0,
        ], axis=1)

        hour, day = self._clock(obs)
        wait = min(self._hours_to_start(hour, day), 72.0)
        outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) for c in self.outside_col if c is not None]
        outside = float(np.mean(outs)) if outs else 290.0
        ema = self.outside_ema if self.outside_ema is not None else outside
        water = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0) \
            if self.water_col is not None else 330.0
        now = float(obs[self.now_col] > 0.5) if self.now_col is not None else 0.0
        count = float(obs[self.count_col]) if self.count_col is not None else 0.0
        cap = max(1.0, float(self.peak)) if self.peak else max(1.0, float(self.nz))
        gap = temp - lo_c
        g = np.array([
            math.sin(2 * math.pi * hour / 24.0), math.cos(2 * math.pi * hour / 24.0),
            math.sin(2 * math.pi * (day or 0) / 7.0), math.cos(2 * math.pi * (day or 0) / 7.0),
            float(day is not None and day <= 4),
            wait / 24.0,
            (outside - 273.15) / 20.0,
            (ema - 273.15) / 20.0,
            float(self.regime == "cold"),
            now,
            min(count / cap, 2.0),
            float(self.last_engaged),
            (water - 330.0) / 20.0,
            float(gap.mean()) / 5.0, float(gap.min()) / 5.0, float((temp - hi_c).max()) / 5.0,
            math.log(self.nz / 50.0), math.log(max(self.na, 1) / 5.0),
            math.log(max(self.lead_scale, 1e-3)),
            float(self.released.mean()),
        ])
        return np.nan_to_num(z).astype(np.float32), np.nan_to_num(g).astype(np.float32)


class ResidualHBD(ResidualMixin, TrackedRegimeHBD):
    """The residual on p12."""
