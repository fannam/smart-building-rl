"""Tunable wrapper around the reference controller (PLAN.md, M3).

`reference.py` stays verbatim (third-party code). This module exposes its constants as named parameters with search
bounds and adds a few new behaviours, all switched off by default so that `TunablePolicy()` with default
parameters reproduces `SmoothRefinedRecoveryPolicy` exactly (tests/test_tunable.py, and the M3 gate).

Three kinds of parameters:
  * "defaults": keys of the reference `DEFAULTS` dict, passed through its own `parameters` argument;
  * "constants": reference class constants, overridden per instance (they are always read as `self.X`). The
    reference's internal observer (`GatedStorageARXPolicy.reference_observer`) is a separate
    `ObservedWaterCoastPolicy` instance and keeps the reference constants;
  * "new": behaviours this module adds (see `_band`), neutral at their defaults.

Note on the clock: the simulator's `comfort_mode_soon` flag looks exactly 60 min ahead, so the reference can never
start preconditioning earlier than one hour before occupancy whatever `precondition_hours` says. `early_lead_*`
adds an earlier, outside-temperature-dependent ramp on workdays.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from sbx.analytical.controller.reference import SmoothRefinedRecoveryPolicy

BASE = SmoothRefinedRecoveryPolicy


@dataclass(frozen=True)
class Spec:
    default: float
    low: float
    high: float
    kind: str  # "defaults" | "constants" | "new"
    log: bool = False
    doc: str = ""


def _d(name: str, low: float, high: float, log: bool = False, doc: str = "") -> tuple[str, Spec]:
    return name, Spec(float(BASE.DEFAULTS[name]), low, high, "defaults", log, doc)


def _c(name: str, low: float, high: float, log: bool = False, doc: str = "") -> tuple[str, Spec]:
    return name, Spec(float(getattr(BASE, name)), low, high, "constants", log, doc)


PARAMS: dict[str, Spec] = dict([
    # -- reference DEFAULTS --------------------------------------------------------------------------------------
    _d("comfort_margin", 0.0, 0.4, doc="K inside the comfort band while occupied / preconditioning"),
    _d("precondition_hours", 0.25, 1.0, doc="ramp length inside the 1 h comfort-soon window"),
    _d("recovery_steps", 1.0, 4.0, doc="spread a band step over this many 5-min steps"),
    _d("forgetting_factor", 0.99, 0.9995, doc="RLS forgetting of the zone thermal model"),
    _d("model_residual_gain", 0.0, 0.5),
    _d("comfort_cost", 2e4, 2e5, log=True, doc="comfort weight in the AHU operating-point objective"),
    _d("gas_cost_ratio", 0.1, 0.8, doc="gas vs electricity weight in the AHU objective"),
    _d("hot_water_target", 320.0, 355.0, doc="K, boiler supply target while heating"),
    _d("standby_minimum", 268.0, 292.0, doc="K, setback heating limit when unoccupied"),
    _d("standby_maximum", 300.0, 318.0, doc="K, setback cooling limit when unoccupied"),
    _d("response_scale", 0.4, 1.5, log=True, doc="prior zone response gain"),
    _d("disturbance_rate", 0.1, 0.8),
    # -- reference class constants -------------------------------------------------------------------------------
    _c("EMPTY_CONFIRMATION_HOURS", 0.25, 2.0, doc="h of an empty occupied period before relaxing to standby"),
    _c("FIXED_MARGIN_FRACTION", 0.0, 1.0, doc="share of comfort_margin kept for well-modelled zones"),
    _c("MIN_HEATING_TARGET_K", 305.0, 335.0, doc="K, floor of the demand-sized hot-water target"),
    _c("TARGET_HEADROOM_K", 0.0, 6.0, doc="K added to the demand-sized hot-water target"),
    _c("COIL_CAPACITY_HEADROOM", 0.8, 1.0),
    _c("MIN_PRESSURE", 100.0, 600.0, doc="Pa, supply static-pressure floor"),
    _c("MIN_DAMPER", 0.03, 0.3, doc="minimum VAV damper fraction"),
    _c("MAX_RECIRCULATION", 0.5, 0.95, doc="recirculation cap"),
    _c("MAX_DISCHARGE_K", 300.0, 318.0, doc="K, maximum VAV discharge air temperature"),
    _c("GUARD_LIMIT_K", 0.0, 1.0, doc="K, forecast heat-guard lift cap"),
    _c("GUARD_GAIN", 0.0, 1.5),
    # -- new behaviours (neutral defaults) ------------------------------------------------------------------------
    ("early_lead_hours", Spec(0.0, 0.0, 3.0, "new", doc="h of workday preheat before the 1 h comfort-soon window")),
    ("early_lead_cold_slope", Spec(0.0, 0.0, 0.15, "new", doc="extra lead, h per K of outside air below cold_ref_k")),
    ("early_lead_max_hours", Spec(4.0, 1.0, 6.0, "new", doc="cap on the total extra lead")),
    ("cold_ref_k", Spec(283.15, 258.15, 293.15, "new", doc="K, outside temperature where cold adjustments start")),
    ("standby_cold_slope", Spec(0.0, 0.0, 0.5, "new", doc="raise standby_minimum by K per K below cold_ref_k")),
    ("weekend_standby_offset", Spec(0.0, -6.0, 0.0, "new", doc="K added to standby_minimum on weekend days")),
    # Night flush: off unless flush_window_hours > 0 (see TunablePolicy._flush).
    ("flush_window_hours", Spec(0.0, 0.0, 14.0, "new", doc="flush only within this many h before a workday start")),
    ("flush_min_delta_k", Spec(2.0, 0.5, 8.0, "new", doc="K, group zone mean minus outside air needed to flush")),
    ("flush_target_offset_k", Spec(1.0, 0.0, 4.0, "new", doc="K below the comfort high limit where flushing stops")),
    ("flush_damper", Spec(1.0, 0.1, 1.0, "new", doc="VAV damper fraction while flushing")),
    # Adaptive per-zone optimum start (off unless ostart_rate > 0, see TunablePolicy._optimum_start): each zone
    # starts heating when (comfort low + margin - T) / rate * safety reaches the hours left before a workday start;
    # its warm-up rate (K/h) is learned from previous mornings.
    ("ostart_rate", Spec(0.0, 0.0, 8.0, "new", doc="K/h initial zone warm-up rate; 0 = optimum start off")),
    ("ostart_safety", Spec(1.3, 1.0, 3.0, "new", doc="multiplier on the hours a zone needs")),
    ("ostart_max_hours", Spec(8.0, 2.0, 12.0, "new", doc="earliest optimum start, h before the workday start")),
    ("ostart_learn", Spec(0.5, 0.0, 1.0, "new", doc="weight of each morning's measured warm-up rate")),
    ("ostart_margin_k", Spec(0.3, -1.0, 1.0, "new", doc="K above (below if < 0) the comfort low limit to reach by the start")),
    # Shortfall integral (off unless shortfall_gain > 0, see TunablePolicy._shortfall): while a zone stays below the
    # comfort low limit during comfort hours, raise its heating target by gain x accumulated shortfall (K*h).
    # Delay-bridge clip (neutral at 8 K, the reference's own clip): the reference predicts each zone one step ahead
    # from its learned model to bridge the one-step-old reading; a wrong model gain can keep that prediction
    # 1-2 K above the reading for hours (cold corner zones after a deep setback), so the zone is never heated.
    ("bridge_clip_k", Spec(8.0, 0.05, 8.0, "new", doc="K, max distance of the bridged zone temperature from the reading")),
    ("shortfall_gain", Spec(0.0, 0.0, 8.0, "new", doc="K of target lift per K*h of accumulated shortfall; 0 = off")),
    ("shortfall_max_k", Spec(2.0, 0.25, 5.0, "new", doc="K, cap on the target lift")),
    ("shortfall_decay_h", Spec(0.5, 0.05, 4.0, "new", doc="h, time constant of the lift's decay once a zone is back")),
])

DEFAULTS = {k: s.default for k, s in PARAMS.items()}
WORKDAYS = frozenset(range(5))  # Monday..Friday (pandas weekday numbering, as the simulator's day-of-week feature)


def bounds() -> tuple[np.ndarray, np.ndarray]:
    lo = np.array([s.low for s in PARAMS.values()])
    hi = np.array([s.high for s in PARAMS.values()])
    return lo, hi


class TunablePolicy(BASE):
    """`SmoothRefinedRecoveryPolicy` with every tuned constant exposed through `params`."""

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None,
                 params: Mapping[str, float] | None = None) -> None:
        p = dict(DEFAULTS)
        if params:
            unknown = set(params) - set(PARAMS)
            if unknown:
                raise ValueError(f"Unknown parameters: {sorted(unknown)}")
            p.update({k: float(v) for k, v in params.items()})
        self.params = p
        for k, s in PARAMS.items():
            if s.kind == "constants" and p[k] != s.default:
                setattr(self, k, p[k])
        reference = {k: p[k] for k, s in PARAMS.items() if s.kind == "defaults"}
        super().__init__(building_meta_data, action_spec, reference)
        self._dow = (self.field_index.get("dow_sin_000"), self.field_index.get("dow_cos_000"))
        self._new_active = any(p[k] != s.default for k, s in PARAMS.items() if s.kind == "new")

    # -- clock helpers ---------------------------------------------------------------------------------------------
    def _weekday(self, obs: np.ndarray) -> int | None:
        """Local day of week, 0 = Monday. The feature is 2*pi*weekday/7, so round (never floor) the angle."""
        s, c = self._dow
        if s is None or c is None:
            return None
        angle = math.atan2(float(obs[s]), float(obs[c])) % (2.0 * math.pi)
        return int(round(angle * 7.0 / (2.0 * math.pi))) % 7

    def _outside_now(self, obs: np.ndarray) -> float:
        values = [self._temperature(obs, i, "outside_air_temperature_sensor", float("nan")) for i in self.outside_obs]
        values = [v for v in values if np.isfinite(v)]
        return float(np.mean(values)) if values else float("nan")

    # -- night flush -----------------------------------------------------------------------------------------------
    FLUSH_PRESSURE = 200.0  # Pa, the simulator's static-pressure floor: lowest fan power per m3/s

    def get_action(self, obs):
        action = super().get_action(obs)
        if self.params["flush_window_hours"] <= 0.0:
            return action
        return self._flush(np.asarray(obs, dtype=float).reshape(-1), action)

    def _flush(self, obs: np.ndarray, action: dict) -> dict:
        """Unoccupied, outside air well below a warm building: 100% outside air, coil off, dampers open."""
        p = self.params
        now = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else False
        soon = bool(obs[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else False
        if now or soon:
            return action
        hour, weekday = self._hour(obs), self._weekday(obs)
        remaining = (self.start_hour - hour) % 24.0
        start_day = weekday if hour < self.start_hour else (None if weekday is None else (weekday + 1) % 7)
        if remaining > p["flush_window_hours"] or (start_day is not None and start_day not in WORKDAYS):
            return action
        temperature = self.previous_observed
        if temperature is None:
            return action
        stop = max(self.comfort_band[1] - p["flush_target_offset_k"], self.comfort_band[0] + 0.5)
        continuous, discrete = action["continuous_action"].copy(), action["discrete_action"].copy()
        hist = self.history[-1] if self.history else None
        flushed = False
        for i, group in enumerate(self.groups):
            if not group.size:
                continue
            outside = self._temperature(obs, self.outside_obs[i], "outside_air_temperature_sensor", float("nan"))
            zone_mean = float(np.average(temperature[group], weights=self.zone_area[group]))
            if not np.isfinite(outside) or zone_mean - outside < p["flush_min_delta_k"] or zone_mean <= stop:
                continue
            flushed = True
            discrete[i] = 1
            continuous[self.temp_indices[i]] = self._native_action(
                f"{self.ahu_ids[i]}_supply_air_temperature_setpoint", 305.0, 285.0, 305.0)  # coil off
            continuous[self.pressure_indices[i]] = self._native_action(
                f"{self.ahu_ids[i]}_supply_air_static_pressure_setpoint", self.FLUSH_PRESSURE, 0.0, 2000.0)
            continuous[self.recirculation_indices[i]] = self._native_action(
                f"{self.ahu_ids[i]}_recirculation_percentage_command", 0.0, 0.0, 1.0)
            continuous[self.damper_indices[group]] = self._native_action(
                "supply_air_damper_percentage_command", np.full(group.size, p["flush_damper"]), 0.0, 1.0)
            continuous[self.valve_indices[group]] = self._native_action(
                "reheat_valve_percentage_command", np.zeros(group.size), 0.0, 1.0)
            if hist is not None:  # keep the thermal observer consistent with what was actually done
                flow = p["flush_damper"] * self._flush_max_flow(obs, group) * math.sqrt(self.FLUSH_PRESSURE / 2000.0)
                hist["conductance"][group] = self.AIR_CAPACITY * flow
                hist["supply"][group] = outside
                hist["reheat"][group] = 0.0
        if flushed:
            self.flush_steps = getattr(self, "flush_steps", 0) + 1
            action = {"continuous_action": continuous, "discrete_action": discrete}
            self.last_action = action
        return action

    def _flush_max_flow(self, obs: np.ndarray, group: np.ndarray) -> np.ndarray:
        idx = self.zone_flow_obs[group]
        out = np.full(group.size, 2.0)
        ok = idx >= 0
        if np.any(ok):
            reading = obs[idx[ok]]
            out[ok] = np.where(np.isfinite(reading) & (reading > 0.0), reading, 2.0)
        return np.clip(out, 0.01, 100.0)

    # -- new behaviours --------------------------------------------------------------------------------------------
    def _band(self, obs: np.ndarray, temperature: np.ndarray):
        if self._new_active and self.params["bridge_clip_k"] < 8.0:
            # In place: the caller keeps using this array for the drift forecast and the dispatch.
            observed = self._zone_temperatures(obs)
            c = self.params["bridge_clip_k"]
            np.clip(temperature, observed - c, observed + c, out=temperature)
        low, high, mode = self._band_inner(obs, temperature)
        if self._new_active and self.params["shortfall_gain"] > 0.0:
            low = self._shortfall(obs, low, high, temperature)
        return low, high, mode

    def _shortfall(self, obs, low, high, temperature):
        """Integral action on persistent per-zone shortfall below the comfort low limit in comfort hours.

        The zone model can underestimate a zone's losses for hours (seen on cold corner zones after a deep setback:
        the damper and valve stay part-open while the zone sits 1-1.6 K below the band). The lift accumulates while
        the zone is below the limit, decays with `shortfall_decay_h` once it is back, and resets outside comfort hours.
        """
        p = self.params
        dt = 5.0 / 60.0
        if getattr(self, "_sf_acc", None) is None:
            self._sf_acc = np.zeros(self.n_zones)
        now = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else True
        if not now:
            self._sf_acc[:] = 0.0
            return low
        gap = self.comfort_band[0] - temperature
        self._sf_acc = np.where(gap > 0.0, self._sf_acc + gap * dt,
                                self._sf_acc * math.exp(-dt / p["shortfall_decay_h"]))
        lift = np.minimum(p["shortfall_gain"] * self._sf_acc, p["shortfall_max_k"])
        return np.maximum(low, np.minimum(low + lift, high - 0.05))

    def _band_inner(self, obs: np.ndarray, temperature: np.ndarray):
        low, high, mode = super()._band(obs, temperature)
        if not self._new_active:
            return low, high, mode
        p = self.params
        now = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else mode
        soon = bool(obs[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else now
        hour = self._hour(obs)
        weekday = self._weekday(obs)
        if now:
            return low, high, mode
        outside = self._outside_now(obs)
        cold = max(0.0, p["cold_ref_k"] - outside) if np.isfinite(outside) else 0.0
        recovery = max(1.0, float(self.parameters["recovery_steps"]))
        low = low.copy()

        if not soon:
            # Setback floor: weekend offset and a cold-weather raise (both only where the band is the standby band).
            standby = float(self.parameters["standby_minimum"])
            floor = standby + p["standby_cold_slope"] * cold
            if weekday is not None and weekday not in WORKDAYS:
                floor += p["weekend_standby_offset"]
            floor = min(floor, self.comfort_band[0] - 0.5)
            at_standby = np.isclose(low, np.minimum(standby, temperature + np.maximum((standby - temperature) / recovery, 0.0)))
            target = np.minimum(floor, temperature + np.maximum((floor - temperature) / recovery, 0.0))
            low = np.where(at_standby, target, low)

        # Early workday preheat: ramp from the setback floor to the comfort low limit over (1 h + lead).
        lead = min(p["early_lead_max_hours"], p["early_lead_hours"] + p["early_lead_cold_slope"] * cold)
        if lead > 0.0:
            remaining = (self.start_hour - hour) % 24.0
            start_day = weekday if hour < self.start_hour else (None if weekday is None else (weekday + 1) % 7)
            horizon = 1.0 + lead
            if 1e-6 < remaining <= horizon and (start_day is None or start_day in WORKDAYS):
                progress = float(np.clip(1.0 - remaining / horizon, 0.0, 1.0))
                base = float(self.parameters["standby_minimum"])
                ramp = base + progress * (self.comfort_band[0] - base)
                ramp_target = np.minimum(ramp, temperature + np.maximum((ramp - temperature) / recovery, 0.0))
                low = np.maximum(low, np.minimum(ramp_target, high - 0.05))
        if p["ostart_rate"] > 0.0:
            low = self._optimum_start(low, high, temperature, hour, weekday)
        return low, high, mode

    # -- adaptive optimum start ------------------------------------------------------------------------------------
    def _optimum_start(self, low, high, temperature, hour, weekday):
        """Per-zone warm-up floor: stay above target - rate * hours_left / safety before a workday start.

        A zone ahead of the trajectory coasts (the setback holds); a zone that falls behind is heated. Each zone's
        warm-up rate is re-estimated once per morning from its average rise since it first fell behind, with the
        change bounded to a factor of 2, so controller and sensor lags at the start of heating cannot collapse it.
        """
        p = self.params
        if getattr(self, "_os_rate", None) is None:
            self._os_rate = np.full(self.n_zones, float(p["ostart_rate"]))
            self._os_t0 = np.full(self.n_zones, np.nan)  # temperature when first behind this morning
            self._os_h0 = np.zeros(self.n_zones)          # hours left at that moment
            self._os_last = None
        remaining = (self.start_hour - hour) % 24.0
        start_day = weekday if hour < self.start_hour else (None if weekday is None else (weekday + 1) % 7)
        active = 1e-6 < remaining <= p["ostart_max_hours"] and (start_day is None or start_day in WORKDAYS)
        if not active:
            if self._os_last is not None:  # the warm-up window just ended: learn from this morning
                self._os_learn(self._os_last)
                self._os_last = None
            return low
        self._os_last = temperature.copy()
        target = self.comfort_band[0] + p["ostart_margin_k"]
        floor = target - self._os_rate * remaining / p["ostart_safety"]
        first = (floor - temperature > 0.3) & ~np.isfinite(self._os_t0)
        self._os_t0 = np.where(first, temperature, self._os_t0)
        self._os_h0 = np.where(first, remaining, self._os_h0)
        return np.maximum(low, np.minimum(floor, high - 0.05))

    def _os_learn(self, temperature):
        a = self.params["ostart_learn"]
        for i in np.flatnonzero(np.isfinite(self._os_t0)):
            if self._os_h0[i] >= 0.5:
                measured = (temperature[i] - self._os_t0[i]) / self._os_h0[i]
                old = self._os_rate[i]
                self._os_rate[i] = (1.0 - a) * old + a * float(np.clip(measured, 0.5 * old, 2.0 * old))
        self._os_t0[:] = np.nan
