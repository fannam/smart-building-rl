"""Exact per-zone HVAC heat from observations (PLAN.md, Dec 11).

The simulator's box and coil equations (simulator/vav.py, hot_water_system.py, simulator_flexible_floor_plan.py),
evaluated on the observation the controller receives. The device constants are hard-coded by the scenario generator
and identical in every kit scenario: design static pressure 2000 Pa, box max flow 2.0 m3/s, reheat Kv 0.108, maximum
discharge 308.15 K, header resistance 0, air handler cap 20 m3/s, one zone per box.

For the step whose observation is `obs` (the one returned after that step):
  conductance G (W/K):   damper * 2.0 * sqrt(P_ahu / 2000) * cap_ratio * rho_air * cp_air
  supply Ts (K):         recirc * Tr + (1 - recirc) * Tout, capped at the setpoint while the handler runs, Tr being
                         the flow-weighted start-of-step temperature of its zones (the supply sensor only echoes the
                         setpoint) and Tout the previous observation's outside sensor (it reads one step ahead)
  coil W:                min(1, C_water / C_air, (308.15 - Ts) / (Tw - Ts)) * C_air * (Tw - Ts), with Tw the water
                         temperature the coil saw (the previous observation's sensor: the boiler updates it after the coils)
The zone then receives coil + G * (Ts - T_end) + internal gains + 70 W per person, T_end being the zone's mean
temperature at the end of the step, which the zone sensor reports one step later.
"""
from __future__ import annotations

import math
import re

import numpy as np

AIR_CP, AIR_RHO = 1006.0, 1.2
WATER_CP, WATER_RHO = 4180.0, 1000.0
DESIGN_PA, BOX_MAX_FLOW, KV, T_DISCHARGE_MAX, AHU_CAP = 2000.0, 2.0, 0.108, 308.15, 20.0
INTERNAL_W_PER_M2, STANDBY, PERSON_W, CV_M2 = 10.0, 0.2, 70.0, 0.04


def _natural(name):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


class ZoneHeat:
    NORMALIZED = ("supply_air_damper_percentage_command", "reheat_valve_percentage_command")

    def __init__(self, meta, zones=None):
        names = list(meta["observation_field_names"])
        self.col = {n: i for i, n in enumerate(names)}
        self.norm = meta.get("observation_normalization_metadata", {}) or {}
        vavs = sorted({n.split("_supply_air_damper")[0] for n in names if n.endswith("_supply_air_damper_percentage_command")},
                      key=_natural)
        self.zones = list(zones) if zones is not None else vavs
        rooms = [z.replace("VAV_", "room_") for z in self.zones]
        ahu_of = {r: a for a, rs in meta["ahu_zone_assignments"].items() for r in rs}
        self.ahus = sorted(set(ahu_of[r] for r in rooms), key=_natural)
        self.ahu_index = np.array([self.ahus.index(ahu_of[r]) for r in rooms])
        zmap = np.asarray(meta["zone_map"])
        self.area = np.array([CV_M2 * float(np.sum(zmap == int(r.split("_")[1]))) for r in rooms])
        self.kv = KV                        # reheat water constant (hbd_adaptive.py may re-estimate it)
        self.max_flow = BOX_MAX_FLOW
        self.tw_prev = None
        self.out_prev = None

    def _get(self, obs, field, key):
        v = float(obs[self.col[field]])
        if "temperature" in key and 150.0 < v < 450.0:      # kelvin fields arrive raw or normalized depending on kind
            return v
        info = self.norm.get(key) if key in self.NORMALIZED or "temperature" in key else None
        if info is not None:
            v = v * float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0))))) + float(info.get("sample_mean", 0.0))
        return v

    def __call__(self, obs):
        """(G W/K, Ts K, coil W, internal W) per zone for the step that produced `obs`."""
        obs = np.asarray(obs, dtype=float).reshape(-1)
        damper = np.array([self._get(obs, f"{z}_supply_air_damper_percentage_command", "supply_air_damper_percentage_command")
                           for z in self.zones])
        valve = np.array([self._get(obs, f"{z}_reheat_valve_percentage_command", "reheat_valve_percentage_command")
                          for z in self.zones])
        pressure = np.array([self._get(obs, f"ahs_{a}_supply_air_static_pressure_sensor", "supply_air_static_pressure_sensor")
                             for a in self.ahus])
        setpoint = np.array([self._get(obs, f"ahs_{a}_supply_air_temperature_setpoint", "supply_air_temperature_setpoint")
                             for a in self.ahus])
        recirc = np.array([self._get(obs, f"ahs_{a}_recirculation_percentage_command", "recirculation_percentage_command")
                           for a in self.ahus])
        outside_now = np.array([self._get(obs, f"ahs_{a}_outside_air_temperature_sensor", "outside_air_temperature_sensor")
                                for a in self.ahus])
        outside = self.out_prev if self.out_prev is not None else outside_now   # the sensor already reads the next step
        self.out_prev = outside_now
        zone_t = np.array([self._get(obs, f"{z}_zone_air_temperature_sensor", "zone_air_temperature_sensor")
                           for z in self.zones])                      # start-of-step zone means
        dp = self._get(obs, "hws_differential_pressure_sensor", "differential_pressure_setpoint")
        tw_now = self._get(obs, "hws_supply_water_temperature_sensor", "supply_water_temperature_sensor")
        tw = self.tw_prev if self.tw_prev is not None else tw_now
        self.tw_prev = tw_now
        comfort = self._get(obs, "comfort_mode_now", "comfort_mode_now") > 0.5 if "comfort_mode_now" in self.col else True

        demand = np.maximum(damper * self.max_flow * np.sqrt(np.maximum(pressure[self.ahu_index], 0.0) / DESIGN_PA), 1e-5)
        total = np.bincount(self.ahu_index, weights=demand, minlength=len(self.ahus))
        ratio = np.minimum(1.0, AHU_CAP / np.maximum(total, 1e-12))[self.ahu_index]
        flow = demand * ratio
        c_air = AIR_CP * AIR_RHO * flow
        # The supply sensor echoes the setpoint; the air is the recirculation mix, cooled down to the setpoint if warmer.
        recirculated = (np.bincount(self.ahu_index, weights=demand * zone_t, minlength=len(self.ahus))
                        / np.maximum(total, 1e-12))
        mixed = recirc * recirculated + (1.0 - recirc) * outside
        on = pressure > 0.0
        supply = np.where(on & (mixed > setpoint), setpoint, mixed)
        ts = supply[self.ahu_index]
        water = valve * self.kv * math.sqrt(max(dp, 0.0)) / 3600.0
        wet = WATER_CP * WATER_RHO * water / c_air
        eff = np.minimum(1.0, wet)
        gap = tw - ts
        heating = gap > 0
        headroom = T_DISCHARGE_MAX - ts
        cap = np.where(headroom <= 0, 0.0, headroom / np.where(heating, gap, 1.0))
        eff = np.where(heating, np.minimum(eff, cap), eff)
        coil = eff * c_air * gap
        self.coil_inputs = (wet, c_air, gap, np.where(heating, cap, np.inf))
        internal = INTERNAL_W_PER_M2 * self.area * (1.0 if comfort else STANDBY)
        return c_air, ts, coil, internal

    def coil_at(self, scale):
        """Coil heat (W) of the step just read if the water constant were `scale` x the current one."""
        wet, c_air, gap, cap = self.coil_inputs
        return np.minimum(np.minimum(1.0, wet * scale), cap) * c_air * gap
