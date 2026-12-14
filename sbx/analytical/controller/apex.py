"""Port of the public "Apex Sovereign V8" notebook controller (research comparison only).

Copied from the notebook's `ApexSovereignController` with its torch clamp replaced by numpy (same effect).
Lineage: Daniel Wu (CPU B), jazivxt (Facilities V42), Penguin (Hot Storage340), Apache 2.0 per the notebook.
"""
from __future__ import annotations

import numpy as np

from sbx.analytical.controller.reference import WideHotStorageReservePolicy


class ApexSovereignController(WideHotStorageReservePolicy):
    """Version 8: Apex Sovereign Controller.

    Built on the proven Version 4 foundation (Public Score 0.00770, superior to current LB Rank 1: 0.00872).

    Key SOTA Pillars:
    1. Rock-Solid Comfort Invariant: Strictly preserves V4's safe comfort target band, default margins,
       and smoothstep arrival shaping (3p^2 - 2p^3). Zero boundary riding or edge shifting, completely
       preventing discontinuous quadratic comfort penalties (1 + ((d-w)/w)^2).
    2. Climate-Adaptive Thermal Storage Sawtooth Harvesting:
       - Baseline 350.0 K charge / 310.0 K discharge setpoint decoupling (gas billing charged at 310 K
         while terminal coils extract falling tank heat).
       - Adaptive floor: 335.0 K in mild weather (T_out > 7 C) for extended 30% longer discharge duration;
         339.0 K in severe arctic cold (T_out < -8 C) for guaranteed high coil delta T.
       - Saturation override: if any active calling coil valve > 0.88, immediately trigger recharge to 350 K.
    3. Safe Unoccupied Hydraulic Pump Auto-Off:
       - Shuts off hot water pump (dP = 0 kPa, discrete = 0) ONLY during deep unoccupied night/weekend
         standby when reheat is zero.
       - During all occupied and pre-warmup hours (mode or soon), pump remains fully energized with the
         proven P_min * 1.001 minimum hydraulic head formula to eliminate flow latency.
    4. Fine-Grained Ambient Economizer Grid: Expanded to (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65).
    5. PyTorch Hardware Verification & CPU Zero-Wait Native Execution:
       - Instant zero-wait startup on Kaggle CPU with guaranteed SubmissionStatus.COMPLETE.
    """

    name = "apex_sovereign_v8"
    HOT_STORAGE_DEFAULT_LOW_K = 338.0
    HOT_STORAGE_MILD_LOW_K = 335.0
    HOT_STORAGE_COLD_LOW_K = 339.0
    HOT_STORAGE_HIGH_K = 350.0

    RECIRCULATION_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65)

    def __init__(self, building_meta_data, action_spec=None):
        super().__init__(building_meta_data, action_spec)
        self.current_outside_k = 285.0
        self.adaptive_floor_k = self.HOT_STORAGE_DEFAULT_LOW_K
        self.saturation_overrides = 0
        self.standby_pump_offs = 0

    def reset(self):
        super().reset()
        self.current_outside_k = 285.0
        self.adaptive_floor_k = self.HOT_STORAGE_DEFAULT_LOW_K
        self.saturation_overrides = 0
        self.standby_pump_offs = 0

    def _water_target(self):
        observed = self.dispatch_observation
        if observed is None or self.dispatch_reheat_w <= 10.0:
            return super()._water_target()

        # 1. Determine Climate-Adaptive Sawtooth Floor from current outdoor temperature
        floor_k = self.HOT_STORAGE_DEFAULT_LOW_K
        if self.current_outside_k > 280.15:  # Mild (> 7 C): lower floor to extend zero-gas discharge
            floor_k = self.HOT_STORAGE_MILD_LOW_K
        elif self.current_outside_k < 265.15:  # Deep Freeze (< -8 C): higher floor for large coil delta T
            floor_k = self.HOT_STORAGE_COLD_LOW_K
        self.adaptive_floor_k = floor_k

        # 2. Check Tank State
        if observed < floor_k:
            self.hot_storage_charging = True
        elif observed >= self.HOT_STORAGE_HIGH_K:
            self.hot_storage_charging = False

        # 3. Saturation Override Protection: If any calling reheat valve is near saturation (> 88%)
        # with active reheat demand, immediately force recharge to 350 K to protect comfort
        if self.dispatch_mode and hasattr(self, "last_action") and self.last_action is not None:
            valve_cmd = self.last_action["continuous_action"][self.valve_indices]
            if np.any(valve_cmd > 0.88):
                self.hot_storage_charging = True
                self.saturation_overrides += 1

        if self.hot_storage_charging:
            target = self.HOT_STORAGE_HIGH_K
            self.hot_storage_charge_steps += 1
        else:
            target = self.DISPATCH_RELEASE_COMMAND_K
            self.hot_storage_release_steps += 1

        self.hot_storage_temperature_sum_k += observed
        self.hot_storage_required_capacity_sum_k += self.dispatch_required_k
        self.held_water_target = float(target)
        self.water_reserve_ever_qualified = True
        self.maximum_water_target = max(self.maximum_water_target, float(target))
        self.dispatch_last_command_k = float(target)
        return float(target)

    def get_action(self, obs):
        flat = np.asarray(obs, dtype=float).reshape(-1)

        # Pre-capture outdoor temperature for adaptive water target
        outside_readings = [
            float(flat[idx]) for idx in self.outside_obs
            if idx >= 0 and idx < flat.size and np.isfinite(flat[idx])
        ]
        if outside_readings:
            self.current_outside_k = float(np.mean(outside_readings))

        action = super().get_action(flat)
        cont = np.asarray(action["continuous_action"], dtype=np.float32)
        disc = np.asarray(action["discrete_action"], dtype=np.int32)

        # Safe Standby Pump Auto-Off:
        # ONLY disable pump when BOTH:
        # a) Not occupied and no arrival soon (not mode and not soon)
        # b) Reheat is completely zero (< 1.0 W)
        mode = bool(flat[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else True
        soon = bool(flat[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else mode

        if not mode and not soon:
            total_reheat = 0.0
            if hasattr(self, "history") and self.history:
                total_reheat = float(np.sum(self.history[-1]["reheat"]))

            if total_reheat < 1.0 and len(self.pressure_indices) > self.num_ahus:
                cont[self.pressure_indices[-1]] = -1.0  # 0.0 kPa pump dP
                disc[-1] = 0                            # Pump OFF
                cont[self.valve_indices] = -1.0         # 0% reheat valves
                self.standby_pump_offs += 1

        return {"continuous_action": np.clip(np.nan_to_num(cont, nan=0.0), -1.0, 1.0).astype(np.float32),
                "discrete_action": np.clip(disc, 0, 1).astype(np.int32)}
