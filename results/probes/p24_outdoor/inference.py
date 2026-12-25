"""Heat-Balance Dispatch controller for the Smart Buildings challenge.

Written from scratch against the public simulator equations. Three layers:

1. ZoneObserver   - one heat-balance equation per zone, identified online, used
                    to bridge the one-step-old temperature readings.
2. Dispatch       - for every air handler, enumerate operating points
                    (pressure, supply setpoint, recirculation, or OFF), solve
                    each zone's cheapest damper and coil duty in closed form,
                    and keep the cheapest point in fuel-weighted watts.
3. OccupancySense - attribute each head-count drop to the zone whose temperature
                    shows the matching one-occupant heat step, and release zones
                    that are provably empty.

Only the supplied metadata and current or past observations are used.
"""

import math
import re

import numpy as np


def _natural(text):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


class HeatBalanceDispatchPolicy:
    name = "heat_balance_dispatch"

    # --- plant constants published in the simulator source ---
    AIR_WK = 1.2 * 1006.0            # W/K per m3/s of air
    COIL_WK = 4180.0 * 1000.0 * 0.108 / 3600.0   # W/K of water per unit valve at 1 bar
    DISCHARGE_LIMIT = 308.15         # K, hottest air a VAV box may discharge
    DESIGN_PRESSURE = 2000.0         # Pa at which a full damper gives rated flow
    PRESSURE_FLOOR = 200.0
    DAMPER_FLOOR = 0.10
    RECIRCULATION_CAP = 0.70
    FAN_EFFICIENCY = 0.90
    COOLING_COP = 3.5
    STEP_SECONDS = 300.0
    PERSON_W = 70.0

    # --- tuning ---
    ELECTRIC_WEIGHT = 1.9            # one W of electricity costs about 1.9 W of gas in reward
    COMFORT_W_PER_K = 30000.0        # reward value of one zone-kelvin outside the band
    ZONE_J_PER_M2K = 3620.0          # room air heat capacity per m2 of floor (3 m ceiling)
    MASS_W_PER_M2K = 8.0             # coupling of room air to slab, furnishings and partitions
    MASS_RATE = 0.022                # share of the air-to-mass gap the mass closes per step
    GAIN_STEP_W_PER_M2 = 8.0         # schedule-driven internal gain step at mode changes
    BASE_MARGIN = 0.06
    MARGIN_SIGMA = 2.5
    MAX_MARGIN = 0.50
    DISTURBANCE_RATE = 0.50
    GAIN_RATE = 0.04
    SETBACK_COLD = 12.0
    SETBACK_WARM = 10.0
    HOT_WATER_ACTIVE = 332.0
    HOT_WATER_IDLE = 310.0
    HOT_WATER_BOOST = 350.0
    EMPTY_CONFIRM_HOURS = 1.0
    LEAD_BASE_HOURS = 0.20
    LEAD_HOURS_PER_K = 0.11
    LEAD_MIN_HOURS = 0.5
    LEAD_MAX_HOURS = 3.0

    PRESSURES = np.array([200.0, 260.0, 340.0, 450.0, 600.0, 800.0, 1100.0, 1500.0, 2000.0])
    SETPOINTS = np.array([285.0, 286.5, 288.0, 290.0, 292.0, 294.0, 296.0, 298.0, 301.0, 305.0])
    RECIRCULATIONS = np.array([0.70, 0.50, 0.25, 0.0])

    # --- occupancy sensing ---
    OCC_ENABLED = True
    OCC_ONE = (0.62, 1.50)
    OCC_TWO_TOLERANCE = 0.42
    OCC_GRAY = 0.45
    OCC_MAX_SPREAD = 0.30
    OCC_MIN_SAMPLES = 8
    OCC_SIGNATURE_RANGE = (0.3, 3.0)
    OCC_RELEASE_COLD = 3.0
    OCC_RELEASE_WARM = 10.0

    # ------------------------------------------------------------------ setup
    def __init__(self, building_meta_data, action_spec=None):
        meta = building_meta_data
        self.meta = meta
        self.n_continuous = int(meta["n_continuous_action"])
        self.n_discrete = int(meta["n_discrete_action"])
        names = [str(name) for name in meta["observation_field_names"]]
        self.n_obs = len(names)
        self.col = {name: i for i, name in enumerate(names)}
        self.obs_norm = meta.get("observation_normalization_metadata", {}) or {}
        self.act_norm = meta.get("action_normalization_metadata", {}) or {}

        zone_actions = meta["zone_action_indices"]
        self.zones = sorted(zone_actions, key=_natural)
        self.nz = len(self.zones)
        index_of = {zone: i for i, zone in enumerate(self.zones)}
        self.damper_slot = np.array([zone_actions[z]["supply_air_damper_percentage_command"] for z in self.zones])
        self.valve_slot = np.array([zone_actions[z]["reheat_valve_percentage_command"] for z in self.zones])
        self.temp_col = np.array([self.col[f"{z}_zone_air_temperature_sensor"] for z in self.zones])
        self.flow_col = np.array([self.col.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zones])

        assignments = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
        self.ahus = sorted(assignments, key=_natural)
        self.na = len(self.ahus)
        self.members = []
        self.zone_ahu = np.zeros(self.nz, dtype=int)
        self.outside_col = []
        for a, ahu in enumerate(self.ahus):
            group = np.array([index_of[str(room).replace("room_", "VAV_")] for room in assignments[ahu]
                              if str(room).replace("room_", "VAV_") in index_of], dtype=int)
            self.members.append(group)
            self.zone_ahu[group] = a
            self.outside_col.append(self._find(f"ahs_{ahu}_outside_air_temperature_sensor",
                                               "outside_air_temperature_sensor"))
        self.sat_slot = list(meta["temp_indices"])
        self.pressure_slot = list(meta["pressure_indices"])
        self.recirc_slot = list(meta["recirculation_indices"])
        self.water_slot = list(meta["water_indices"])
        self.water_col = self._find("hws_supply_water_temperature_sensor", "supply_water_temperature_sensor")
        self.now_col = self.col.get("comfort_mode_now")
        self.count_col = self.col.get("num_occupants")
        self.comfort = tuple(float(v) for v in meta["comfort_temp_window"])
        self.day_start = float(meta.get("morning_start_hour", 6))
        self.day_end = float(meta.get("evening_start_hour", 19))
        self.area = self._floor_areas(meta.get("zone_map"))

        # operating-point grid, flattened to one axis
        p, s, r = np.meshgrid(self.PRESSURES, self.SETPOINTS, self.RECIRCULATIONS, indexing="ij")
        self.grid_p, self.grid_s, self.grid_r = p.ravel(), s.ravel(), r.ravel()
        self.reset()

    def _find(self, exact, suffix):
        if exact in self.col:
            return self.col[exact]
        for name, i in self.col.items():
            if name.endswith(suffix):
                return i
        return None

    def _floor_areas(self, zone_map):
        """Floor area in m2 per zone: rooms are the connected interior regions of
        the public zone map, numbered in row-major order of their first cell."""
        fallback = np.full(self.nz, 120.0)
        if zone_map is None:
            return fallback
        try:
            grid = np.asarray(zone_map)
            if grid.ndim != 2 or grid.size > 6_000_000:
                return fallback
            interior = grid == 0
            label = np.zeros(grid.shape, dtype=np.int32)
            sizes = []
            rows, cols = grid.shape
            for start in np.flatnonzero(interior.ravel()):
                r0, c0 = divmod(int(start), cols)
                if label[r0, c0]:
                    continue
                tag = len(sizes) + 1
                label[r0, c0] = tag
                stack = [(r0, c0)]
                count = 0
                while stack:
                    r, c = stack.pop()
                    count += 1
                    for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                        if 0 <= rr < rows and 0 <= cc < cols and interior[rr, cc] and not label[rr, cc]:
                            label[rr, cc] = tag
                            stack.append((rr, cc))
                sizes.append(count)
            if len(sizes) != self.nz:
                return fallback
            out = fallback.copy()
            for i, zone in enumerate(self.zones):
                found = re.search(r"(\d+)$", zone)
                number = int(found.group(1)) - 1 if found else i
                if 0 <= number < len(sizes):
                    out[i] = max(4.0, 0.04 * sizes[number])
            return out
        except Exception:
            return fallback

    def reset(self):
        n = self.nz
        self.k = 0
        self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)   # K per W per step
        self.gain = self.gain0.copy()
        self.load = np.zeros(n)                       # W of unmodelled heat into each zone
        self.coupling = self.MASS_W_PER_M2K * self.area    # W/K between room air and its thermal mass
        self.mass = None                              # slow thermal-mass temperature
        self.mode_step = self.GAIN_STEP_W_PER_M2 * self.area
        self.noise = np.full(n, 0.03)
        self.seen = None                              # last temperature reading
        self.applied = []                             # recent (G, Ts, q, mode) per step
        self.last_flow = np.full(n, 0.1)
        self.heat_clock = 10 ** 6
        self.boost_until = -1
        self.lead_scale = 1.0
        self.morning_checked = True
        self.hours_in_day = 0.0
        self.innovation = None
        self.sensitivity = None
        # occupancy sensing
        self.count_1 = None
        self.count_2 = None
        self.departures = np.zeros(n, dtype=int)
        self.released = np.zeros(n, dtype=bool)
        self.peak = 0.0
        self.leaving = False
        self.day_off = False
        self.sense_dead = False
        self.samples = []
        self.stats = {"departures_seen": 0, "departures_credited": 0, "released_zone_steps": 0,
                      "ahu_on_steps": 0, "ahu_off_steps": 0, "shortfall_k": 0.0}

    # ------------------------------------------------------------- decoding
    def _kelvin(self, value, key, default):
        value = float(value)
        if 150.0 < value < 450.0:
            return value
        info = self.obs_norm.get(key, {})
        mean = float(info.get("sample_mean", default))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0)))))
        value = value * std + mean
        return value if np.isfinite(value) and 150.0 < value < 450.0 else default

    def _zone_temperatures(self, obs):
        info = self.obs_norm.get("zone_air_temperature_sensor", {})
        mean = float(info.get("sample_mean", 295.0))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 25.0)))))
        raw = obs[self.temp_col]
        value = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        backup = self.seen if self.seen is not None else np.full(self.nz, 295.0)
        return np.where(np.isfinite(value) & (value > 150.0) & (value < 450.0), value, backup)

    def _clock(self, obs):
        hour = (self.day_start + self.k / 12.0) % 24.0
        day = None
        if "hod_sin_000" in self.col and "hod_cos_000" in self.col:
            hour = (math.atan2(obs[self.col["hod_sin_000"]], obs[self.col["hod_cos_000"]]) % (2 * math.pi)) * 12 / math.pi
        if "dow_sin_000" in self.col and "dow_cos_000" in self.col:
            day = int(round((math.atan2(obs[self.col["dow_sin_000"]], obs[self.col["dow_cos_000"]])
                             % (2 * math.pi)) * 7 / (2 * math.pi))) % 7
        return hour, day

    def _hours_to_start(self, hour, day):
        """Hours until the next scheduled comfort period (Monday is day 0)."""
        if day is None:
            return (self.day_start - hour) % 24.0
        if day <= 4 and hour < self.day_start:
            return self.day_start - hour
        tomorrow = (day + 1) % 7
        if tomorrow <= 4:
            return 24.0 - hour + self.day_start
        return 99.0

    def _encode(self, key, value, low, high):
        info = self.act_norm.get(key, {})
        lo = float(info.get("min_native_value", low))
        hi = float(info.get("max_native_value", high))
        nlo = float(info.get("min_normalized_value", -1.0))
        nhi = float(info.get("max_normalized_value", 1.0))
        value = np.clip(value, lo, hi)
        return nlo + (value - lo) * (nhi - nlo) / max(hi - lo, 1e-9)

    # ------------------------------------------------------------- observer
    def _step_model(self, temperature, record, load):
        conductance, supply, coil = record[0], record[1], record[2]
        return (temperature + self.gain * (coil + conductance * supply + self.coupling * record[4] + load)) / (
            1.0 + self.gain * (conductance + self.coupling))

    def _mode_load(self, mode):
        return self.load + (self.mode_step if mode else 0.0)

    def _observe(self, reading):
        """Fold one new (one step old) reading into the zone heat balances."""
        self.innovation = None
        self.sensitivity = None
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + self.MASS_RATE * (reading - self.mass)
        if self.seen is not None and len(self.applied) >= 2:
            record = self.applied[-2]                 # the action that produced this reading
            total = self._mode_load(record[3])
            predicted = self._step_model(self.seen, record, total)
            error = np.clip(reading - predicted, -3.0, 3.0)
            stiffness = (1.0 + self.gain * (record[0] + self.coupling)) / self.gain
            self.innovation = error
            self.sensitivity = 1.0 / stiffness
            self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(error), 1.0)
            changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]
            if changed:
                # The schedule switched internal gains: learn the step itself.
                sign = 1.0 if record[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * error * stiffness, 0.0, 40.0 * self.area)
            else:
                self.load = self.load + self.DISTURBANCE_RATE * error * stiffness
            drive = record[2] + record[0] * (record[1] - predicted) + self.coupling * (record[4] - predicted) + total
            self.gain = np.clip(self.gain + self.GAIN_RATE * error * (1.0 + self.gain * (record[0] + self.coupling)) * drive
                                / (drive * drive + 400.0 ** 2), 0.35 * self.gain0, 3.0 * self.gain0)
        self.seen = reading.copy()

    # ----------------------------------------------------- occupancy sensing
    def _capacity(self):
        return max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))

    def _sense(self, obs):
        if self.sense_dead or self.count_col is None:
            return
        count = float(obs[self.count_col])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.sense_dead = True
            self.released[:] = False
            return
        count = float(round(count))
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        if previous is None:
            return
        if count == 0.0 and previous == 0.0:
            self.departures[:] = 0
            self.released[:] = False
            self.leaving = False
            self.day_off = False
            return
        self.peak = max(self.peak, count)
        if older is None or previous == older:
            return
        change = previous - older
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
        if change < 0.0:
            self.leaving = True
            self.stats["departures_seen"] += int(round(-change))
        if self.innovation is None or self.sensitivity is None:
            return
        moved = int(round(abs(change)))
        raw = math.copysign(1.0, change) * self.innovation / (self.PERSON_W * self.sensitivity)
        surprise = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                surprise[group] = raw[group] - np.median(raw[group])
        if moved == 1 and self.nz >= 3:
            order = np.argsort(surprise)
            best, second = float(surprise[order[-1]]), float(surprise[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(surprise)))
            low, high = self.OCC_SIGNATURE_RANGE
            if low < best < high and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]
        if change > 0.0 or self.day_off or len(self.samples) < self.OCC_MIN_SAMPLES:
            return
        people = surprise / float(np.median(self.samples))
        if 1.4826 * float(np.median(np.abs(people))) > self.OCC_MAX_SPREAD:
            return
        credit = np.zeros(self.nz, dtype=int)
        for zone in range(self.nz):
            value = float(people[zone])
            if value >= self.OCC_ONE[0]:
                if value <= self.OCC_ONE[1]:
                    credit[zone] = 1
                elif abs(value - round(value)) <= self.OCC_TWO_TOLERANCE:
                    credit[zone] = int(round(value))
                else:
                    return
            elif value > self.OCC_GRAY:
                return
        capacity = self._capacity()
        if int(credit.sum()) != moved or np.any(self.departures + credit > capacity):
            return
        self.departures += credit
        self.stats["departures_credited"] += moved
        self.released |= self.departures >= capacity

    # -------------------------------------------------------------- targets
    def _targets(self, obs, estimate, hour, day):
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
        if now:
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                # Self-tuning start: late zones lengthen tomorrow's lead, early ones shorten it.
                late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                self.morning_checked = True
            empty = np.isfinite(count) and count == 0.0 and elapsed >= self.EMPTY_CONFIRM_HOURS
            if empty:
                return idle_low, idle_high, now, False
            low, high = comfort_low.copy(), comfort_high.copy()
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                gone = self.released
                low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                self.stats["released_zone_steps"] += int(gone.sum())
            return low, high, now, True
        wait = self._hours_to_start(hour, day)
        gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
        lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap, 0.0)) * self.lead_scale,
                             self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
        if wait <= lead:
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - 3.0)
            low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low)
            high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
            return np.minimum(low, comfort_low), np.maximum(high, comfort_high), now, True
        return idle_low, idle_high, now, False

    # ------------------------------------------------------------- dispatch
    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        """Cheapest operating point for one air handler. Returns a dict of commands."""
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass                       # everything that is not the air handler or coil
        need_low = (low - temp) / gain + tie * low - pull     # W needed to reach the lower limit
        need_high = (high - temp) / gain + tie * high - pull  # W allowed before crossing the upper limit
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        cost_off = self.COMFORT_W_PER_K * float(miss_off.sum())
        off = {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
               "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
               "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": float(miss_off.sum())}
        if cost_off <= 0.0 or not engaged:
            return off
        weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
        p, s, r = self.grid_p, self.grid_s, self.grid_r
        mixed = r * back + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]                       # (C, 1)
        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]   # (C, Z)
        least = self.DAMPER_FLOOR * full
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]
        # heating branch: least air that lets the coil cover the need at the discharge limit
        heat = least * (supply - lo) < nl
        span = np.maximum(hot - lo, 0.5)
        # The pump tops out at 20 bar, so a coil cannot give more than this however much
        # air passes it; air beyond the point where that heat reaches the discharge
        # limit only dilutes it with cold supply air.
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)       # (C, 1)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        warm_air = supply > lo + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(nl + g_heat * (lo - supply), 0.0,
                       np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap))
        # cooling branch: just enough air at this supply temperature
        cool = least * (supply - hi) > nh
        g_cool = np.where(supply < hi - 0.3, np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
                          np.where(supply < temp[None, :], full, least))
        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)
        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :]))
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        cost = (self.ELECTRIC_WEIGHT * (fan + chiller) + coil.sum(axis=1)
                + self.COMFORT_W_PER_K * miss.sum(axis=1))
        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off
        return {"run": 1, "pressure": float(p[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
                "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
                "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
                "coil": coil[best], "miss": float(miss[best].sum())}

    # --------------------------------------------------------------- action
    def get_action(self, obs):
        """Never let one bad step end the episode: on any error repeat the last action."""
        try:
            action = self._decide(obs)
            self.last_action = action
            return action
        except Exception:
            self.stats["guarded_steps"] = self.stats.get("guarded_steps", 0) + 1
            self.k += 1
            if getattr(self, "last_action", None) is not None:
                return self.last_action
            continuous = np.zeros(self.n_continuous, dtype=np.float32)
            continuous[self.valve_slot] = -1.0
            return {"continuous_action": continuous, "discrete_action": np.ones(self.n_discrete, dtype=np.int32)}

    def _decide(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        reading = self._zone_temperatures(obs)
        self._observe(reading)
        try:
            self._sense(obs)
        except Exception:
            self.sense_dead = True
            self.released[:] = False
        hour, day = self._clock(obs)
        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else True
        # Bridge the reading delay: replay the action that is still in flight.
        estimate = reading
        if self.applied:
            estimate = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            estimate = np.clip(estimate, reading - 6.0, reading + 6.0)
        mass_now = self.mass + self.MASS_RATE * (estimate - self.mass)
        low, high, now, engaged = self._targets(obs, estimate, hour, day)
        load = self._mode_load(now_flag)
        self.debug = (estimate.copy(), low.copy(), high.copy(), reading.copy())
        outside = np.array([self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
                            for c in self.outside_col])
        water = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0
        max_flow = np.full(self.nz, 2.0)
        known = self.flow_col >= 0
        if np.any(known):
            listed = obs[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz)
        supply = np.full(self.nz, 290.0)
        coil = np.zeros(self.nz)
        for a, group in enumerate(self.members):
            if not group.size:
                continue
            plan = self._dispatch(group, estimate[group], low[group], high[group], load[group], mass_now[group],
                                  float(outside[a]), water, max_flow[group], engaged)
            discrete[a] = plan["run"]
            self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] += 1
            self.stats["shortfall_k"] += plan["miss"]
            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
            continuous[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)
            continuous[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
            continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            conductance[group] = plan["conductance"]
            supply[group] = plan["supply"]
            coil[group] = plan["coil"]
        # Hot water: one pump pressure for the hungriest coil, each valve its own share.
        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        pressure = float(np.clip(np.max(want) ** 2 * 1.03, 0.0, 20.0)) if np.any(coil > 1.0) else 0.0
        if pressure > 0.0:
            valve = np.clip(want / math.sqrt(pressure), 0.0, 1.0)
            discrete[-1] = 1
            self.heat_clock = 0
        else:
            valve = np.zeros(self.nz)
            self.heat_clock += 1
        delivered = np.minimum(self.COIL_WK * math.sqrt(pressure) * valve * np.maximum(water - supply, 0.0),
                               conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0))
        continuous[self.valve_slot] = self._encode("reheat_valve_percentage_command", valve, 0.0, 1.0)
        if self.water_slot:
            if pressure > 9.0:
                self.boost_until = self.k + 36        # coils near their limit: run the loop hotter
            target = self.HOT_WATER_IDLE
            if self.heat_clock < 24:
                target = self.HOT_WATER_BOOST if self.k < self.boost_until else self.HOT_WATER_ACTIVE
            continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", target, 310.0, 350.0)
        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = self._encode("differential_pressure_setpoint", pressure, 0.0, 20.0)
        self.applied.append((conductance, supply, delivered, now_flag, mass_now))
        if len(self.applied) > 4:
            del self.applied[0]
        moving = conductance / self.AIR_WK
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.k += 1
        return {"continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
                "discrete_action": discrete.astype(np.int32)}

    def experiment_diagnostics(self):
        return {**{"occupancy_" + key: value for key, value in self.stats.items()},
                "occupancy_signature": float(np.median(self.samples)) if self.samples else 0.0,
                "occupancy_capacity": self._capacity(), "occupancy_day_disabled": 0.0,
                "occupancy_lead_scale": self.lead_scale}


# ---------------------------------------------------------------------------------------------------------------
# Weather regime (ours): sbx/analytical/controller/hbd_regime.py. Two sets of the notebook's own constants,
# tuned by CMA-ES (sbx/tune.py), chosen by a 24 h average of the outdoor temperature.
# ---------------------------------------------------------------------------------------------------------------
from typing import Any, Mapping  # noqa: E402

BASE = HeatBalanceDispatchPolicy
PARAMS = ["BASE_MARGIN", "COMFORT_W_PER_K", "DISTURBANCE_RATE", "ELECTRIC_WEIGHT", "EMPTY_CONFIRM_HOURS", "GAIN_RATE", "GAIN_STEP_W_PER_M2", "HOT_WATER_ACTIVE", "HOT_WATER_BOOST", "HOT_WATER_IDLE", "LEAD_BASE_HOURS", "LEAD_HOURS_PER_K", "LEAD_MAX_HOURS", "LEAD_MIN_HOURS", "MARGIN_SIGMA", "MASS_RATE", "MASS_W_PER_M2K", "MAX_MARGIN", "OCC_RELEASE_COLD", "OCC_RELEASE_WARM", "SETBACK_COLD", "SETBACK_WARM", "ZONE_J_PER_M2K"]
DEFAULTS = {k: float(getattr(BASE, k)) for k in PARAMS}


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


REGIME_PARAMS = {
    "cold": {
        "BASE_MARGIN": 0.0,
        "COMFORT_W_PER_K": 34146.45207138393,
        "DISTURBANCE_RATE": 0.9,
        "ELECTRIC_WEIGHT": 2.2324403158352517,
        "EMPTY_CONFIRM_HOURS": 0.25,
        "GAIN_RATE": 0.0007941998619207552,
        "GAIN_STEP_W_PER_M2": 3.9337571821356665,
        "HOT_WATER_ACTIVE": 319.85197276668424,
        "HOT_WATER_BOOST": 350.0,
        "HOT_WATER_IDLE": 313.5136189691242,
        "LEAD_BASE_HOURS": 0.2,
        "LEAD_HOURS_PER_K": 0.11,
        "LEAD_MAX_HOURS": 3.0,
        "LEAD_MIN_HOURS": 0.5,
        "MARGIN_SIGMA": 1.3727398620470603,
        "MASS_RATE": 0.060116404451571716,
        "MASS_W_PER_M2K": 8.574914273481568,
        "MAX_MARGIN": 0.36608535682345944,
        "OCC_RELEASE_COLD": 7.1495120412468705,
        "OCC_RELEASE_WARM": 10.46399271245116,
        "SETBACK_COLD": 13.196069061652349,
        "SETBACK_WARM": 12.41439924287902,
        "ZONE_J_PER_M2K": 3512.3868626130316
    },
    "hysteresis_k": 4.0,
    "mild": {
        "BASE_MARGIN": 0.03352344075714655,
        "COMFORT_W_PER_K": 22267.832256011687,
        "DISTURBANCE_RATE": 0.9,
        "ELECTRIC_WEIGHT": 2.166454871978498,
        "EMPTY_CONFIRM_HOURS": 0.25,
        "GAIN_RATE": 0.008392531360651647,
        "GAIN_STEP_W_PER_M2": 8.315128089838183,
        "HOT_WATER_ACTIVE": 320.29590406739175,
        "HOT_WATER_BOOST": 350.0,
        "HOT_WATER_IDLE": 314.0788008954194,
        "LEAD_BASE_HOURS": 0.11728666154540417,
        "LEAD_HOURS_PER_K": 0.0,
        "LEAD_MAX_HOURS": 5.155940450426034,
        "LEAD_MIN_HOURS": 0.8295463262533156,
        "MARGIN_SIGMA": 0.0,
        "MASS_RATE": 0.023169262990708716,
        "MASS_W_PER_M2K": 11.067091598692572,
        "MAX_MARGIN": 0.491238045042086,
        "OCC_RELEASE_COLD": 6.635192342922891,
        "OCC_RELEASE_WARM": 9.460884594589265,
        "SETBACK_COLD": 15.119873286803367,
        "SETBACK_WARM": 11.084937298057588,
        "ZONE_J_PER_M2K": 3703.086442223085
    },
    "tau_hours": 24.0,
    "threshold_c": -16.0
}


# ---------------------------------------------------------------------------------------------------------------
# Per-zone occupancy tracker (ours): sbx/analytical/controller/zone_heat.py rebuilds each zone's HVAC heat from the
# observation; sbx/analytical/controller/hbd_tracked.py learns per-zone models online and releases zones it tracked as left.
# ---------------------------------------------------------------------------------------------------------------
import math  # noqa: E402
import re  # noqa: E402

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


LAGS = 3          # heat and temperature lags
BASELINE = 3      # rows the pulse is measured against
Q_SCALE = 1000.0  # W -> kW keeps the least-squares well conditioned
T_REF = 293.15
WALL_PRIOR = (0.035, 0.0, 0.004)     # neighbours' change this step, the step before, and the gap to them
WALL_PRIOR_P = (5.0, 2.0, 0.3)       # their prior variance in units of the model's noise variance


class TrackedRegimeHBD(RegimeHBD):
    TRACKER = {"mode": "gone+never", "never_hour": 12.0, "warmup_rows": 288, "max_noise": 0.25, "forget": 1.0,
               "min_margin": 0.3, "cold_off": True, "heating_off": False,
               "min_outside_c": 0.0, "neighbors": False, "pulse_ar": None, "zone_noise": None,
               "heat_prior": None}

    def __init__(self, meta, spec, params=None):
        params = dict(params or {})
        self.tracker_cfg = {**self.TRACKER, **(params.pop("tracker", None) or {})}
        self._meta_for_heat = meta
        super().__init__(meta, spec, params)

    def reset(self):
        super().reset()
        n = self.nz
        self.heat = ZoneHeat(self._meta_for_heat, self.zones)
        self.wall = self._shared_walls(self._meta_for_heat.get("zone_map")) if self.tracker_cfg["neighbors"] else None
        self.dim = LAGS + LAGS + 4 + 3 + (3 if self.wall is not None else 0)
        self.theta = np.zeros((n, self.dim))
        self.cov = np.repeat(np.eye(self.dim)[None] * 1e3, n, axis=0)
        self._wall_prior(self.theta, self.cov)
        self._heat_prior(self.theta, self.cov)
        self.hist = []                     # per obs: dict(T0, G, Ts, coil, fr, out, count)
        self.people = []                   # per row: occupants assumed in the heat regressor
        self.J = []                        # per row: prediction error in person units
        self.nhat = np.zeros(n)
        self.rows = 0
        self.noise_track = 0.5
        self.entered = np.zeros(n, dtype=bool)
        self.track_hour = None
        self.unsure = True                 # until an empty building gives a known start
        self.coil_day = []                 # building reheat (W) over the last 24 h, per step
        self.blocked = np.zeros(n, dtype=bool)   # zones an ambiguous event may have touched today
        self.arrival_evidence = np.zeros(n)      # largest pulse each zone showed at an arrival today
        self.extra_evidence = np.zeros(n)        # largest arrival pulse each zone showed beyond its credited arrivals
        self.arrived = np.zeros(n)               # arrivals credited to each zone today
        self.clear_departures = np.zeros(n)      # clear departure pulses each zone showed today
        self.day_events = self.day_unsure = 0
        self.last_unsure_rate = None             # share of ambiguous events on the last working day
        self.parent_state = None
        self.zone_abs = np.full(n, 0.1)                    # zone_noise: running mean |pulse| of each zone
        self.noisy = np.zeros(n, dtype=bool)               # zone_noise: zones too noisy to judge now or today
        self.loud_steps = np.zeros(n)
        self.unlocated = 0                                 # mht: arrivals no zone clearly showed today
        self.suspect = np.zeros(n, dtype=bool)             # mht: zones such an arrival may have gone to
        self.hyps = [(0.0, np.zeros(n), np.zeros(n))]   # mht: (log weight, per-zone count, arrivals today)
        self.tstats = {"rows": 0, "events": 0, "fallbacks": 0, "trusted_rows": 0, "unsure_events": 0}

    # ------------------------------------------------------------ tracker
    def _shared_walls(self, zone_map, reach=5):
        """(nz, nz) share of each zone's inner walls that borders each other zone, or None if the map does not fit.
        Rooms are the connected regions of zeros, numbered in row-major order of their first cell."""
        if hasattr(self, "_walls"):
            return self._walls
        self._walls = None
        try:
            free = np.asarray(zone_map) == 0
            rows, cols = free.shape
            # union of horizontal runs: fast enough for large plans without scipy
            start = free & ~np.pad(free, ((0, 0), (1, 0)))[:, :-1]
            run = np.where(free, np.cumsum(start.ravel()).reshape(free.shape), 0)
            parent = np.arange(int(run.max()) + 1)

            def find(i):
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i

            touch = free[1:] & free[:-1]
            for a, b in np.unique(np.stack([run[:-1][touch], run[1:][touch]], 1), axis=0):
                a, b = find(a), find(b)
                if a != b:
                    parent[max(a, b)] = min(a, b)      # the root is the first run in row-major order
            root = np.array([find(i) for i in range(len(parent))])
            rooms = np.unique(root[1:])
            if len(rooms) != self.nz:
                return None
            number = np.zeros(len(parent), dtype=int)
            number[rooms] = np.arange(1, self.nz + 1)
            label = np.where(free, number[root[run]], 0)
            share = np.zeros((self.nz, self.nz))
            for grid in (label, label.T):
                for gap in range(2, reach + 1):
                    a, b = grid[:-gap], grid[gap:]
                    ok = (a > 0) & (b > 0) & (a != b)
                    for k in range(1, gap):
                        ok &= grid[k:k - gap] == 0
                    np.add.at(share, (a[ok] - 1, b[ok] - 1), 1.0 / (gap - 1))
            order = [int(z.rsplit("_", 1)[1]) - 1 for z in self.zones]
            share = (share + share.T)[np.ix_(order, order)]
            self._walls = share / np.maximum(share.sum(axis=1, keepdims=True), 1e-9)
        except Exception:
            self._walls = None
        return self._walls

    def _wall_prior(self, theta, cov):
        """One idle Sunday cannot teach the neighbour terms; they are alike in all buildings (PLAN.md, Dec 17): start there."""
        if self.wall is None:
            return
        theta[..., -3:] = WALL_PRIOR
        for j, p in enumerate(WALL_PRIOR_P):
            cov[..., self.dim - 3 + j, self.dim - 3 + j] = p

    def _heat_prior(self, theta, cov):
        """`heat_prior` = variance: start every zone's model from the values it settles at, alike in six kit buildings
        (PLAN.md, Dec 18). An idle Sunday hardly drives the coils, so without this the heat terms are still near zero on
        the first Monday and the tracker cannot arm, and the first warm-up teaches the rest too late to trust it that day.
        Heat terms are relative to the controller's own zone gain."""
        var = self.tracker_cfg["heat_prior"]
        if var is None:
            return
        g = np.asarray(self.gain, dtype=float) * Q_SCALE
        theta[..., 0], theta[..., 1] = 0.5 * g, -0.5 * g
        base = 2 * LAGS
        theta[..., LAGS], theta[..., LAGS + 1] = 0.5, -0.5
        theta[..., base], theta[..., base + 1] = -0.42, 0.43
        theta[..., base + 4], theta[..., base + 6] = 0.0008, 0.001
        for j in range(base + 7):
            cov[..., j, j] = float(var)

    def _features(self, r):
        h = self.hist
        q = []
        for lag in range(LAGS):
            k = r - lag
            air = h[k]["G"] * (h[k]["Ts"] - h[k + 1]["T0"])
            q.append((h[k]["coil"] + air + PERSON_W * self.people[k]) / Q_SCALE)
        t = [h[r - lag]["T0"] - T_REF for lag in range(LAGS)]
        fr = [np.full(self.nz, h[r + d]["fr"]) for d in (-2, -1, 0, 1)]
        t0 = h[r]["T0"]
        others = (t0.sum() - t0) / max(self.nz - 1, 1) - T_REF
        rest = [np.full(self.nz, h[r]["out"] - T_REF), others, np.ones(self.nz)]
        if self.wall is not None:
            rest += [self.wall @ (h[r + 1]["T0"] - t0), self.wall @ (t0 - h[r - 1]["T0"]), self.wall @ t0 - t0]
        return np.stack(q + t + fr + rest, axis=1)      # (nz, dim)

    def _track(self, obs):
        G, Ts, coil, internal = self.heat(obs)
        T0 = np.array([self.heat._get(obs, f"{z}_zone_air_temperature_sensor", "zone_air_temperature_sensor")
                       for z in self.zones])
        fr = 1.0 if (self.now_col is None or obs[self.now_col] > 0.5) else 0.2
        count = float(obs[self.count_col]) if self.count_col is not None else np.nan
        self.coil_day.append(float(np.sum(np.maximum(coil, 0.0))))
        if len(self.coil_day) > 288:
            del self.coil_day[0]
        self.hist.append({"T0": T0, "G": G, "Ts": Ts, "coil": coil, "fr": fr,
                          "out": float(np.mean(self.heat.out_prev)), "count": count})
        self.people.append(np.zeros(self.nz))
        m = len(self.hist) - 1
        if m >= 1 and np.isfinite(count):
            # The count reported now is the building total during the row that just completed (it lags 2 steps and
            # the row needs the next reading). Spread evenly: no feedback from the tracker's own guesses.
            self.people[m - 1] = np.full(self.nz, count / self.nz)
        r = m - 1                                        # the row whose end temperature just arrived
        if r < LAGS + 1:
            return
        x = self._features(r)
        y = self.hist[r + 1]["T0"] - self.hist[r]["T0"]
        b0 = self.theta[:, 0] * PERSON_W / Q_SCALE       # K per step per person
        valid = b0 > 1e-4
        err = y - np.einsum("zd,zd->z", x, self.theta)
        J = np.where(valid, err / np.where(valid, b0, 1.0), 0.0)
        self.J.append(J)
        self.J_raw = J
        if len(self.J) > BASELINE + 1:
            ar = self.tracker_cfg["pulse_ar"]
            pulse = J - (np.mean(self.J[-1 - BASELINE:-1], axis=0) if ar is None else float(ar) * self.J[-2])
            dC = self.hist[r]["count"] - self.hist[r - 1]["count"]
            step = np.zeros(self.nz)
            if np.isfinite(dC) and dC != 0:
                k = int(round(abs(dC)))
                if dC > 0:
                    # Arrival evidence per zone today: a zone that lost an arrival to a neighbour still shows a pulse.
                    self.arrival_evidence = np.maximum(self.arrival_evidence, pulse)
                else:
                    # A clear departure pulse is direct evidence that someone left this zone, whichever zone the event
                    # is credited to (no same-day returns; PLAN.md Dec 12: 878 pulses <= -0.7, none in an occupied zone).
                    self.clear_departures += pulse <= -0.7
                if self.tracker_cfg.get("mht"):
                    step = self._mht_event(pulse, 1.0 if dC > 0 else -1.0, k)
                    if dC > 0:
                        self.extra_evidence = np.maximum(self.extra_evidence, pulse - step)
                elif dC > 0:                                 # arrivals: the largest positive pulses
                    for _ in range(k):
                        z = int(np.argmax(pulse - step * 1.0))
                        step[z] += 1
                    # Arrival evidence the credited arrivals do not explain: a zone may hold an occupant the count
                    # missed (two arrivals credited once), so its "gone" is not trusted today (PLAN.md Dec 12).
                    self.extra_evidence = np.maximum(self.extra_evidence, pulse - step)
                    self.arrived += np.maximum(step, 0)
                else:                                        # departures: only from zones believed occupied
                    left = self.nhat.copy()
                    for _ in range(k):
                        cand = np.where(left > 0, pulse + (-step) * 1.0, np.inf)
                        if not np.isfinite(cand).any():
                            break
                        z = int(np.argmin(cand))
                        step[z] -= 1
                        left[z] -= 1
                    if (left < 0).any():
                        self.tstats["fallbacks"] += 1
                # How clearly the chosen zones beat the best zone not chosen (in persons). An ambiguous event blocks
                # every zone it could have been, for the rest of the day (calibrated in PLAN.md: wrong assignments in
                # mild weather all have margins below 0.15, correct ones above 0.5 in 94% of events).
                sign = 1.0 if dC > 0 else -1.0
                chosen = step != 0
                eligible = ~chosen if dC > 0 else (~chosen & (self.nhat > 0))
                if chosen.any() and eligible.any() and not self.tracker_cfg.get("mht"):
                    weakest = float(np.min(sign * pulse[chosen]))
                    margin = weakest - float(np.max(sign * pulse[eligible]))
                    self.day_events += 1
                    if margin < float(self.tracker_cfg["min_margin"]):
                        self.day_unsure += 1
                        close = eligible & (sign * pulse > weakest - float(self.tracker_cfg["min_margin"]))
                        self.blocked |= chosen | close
                        self.tstats["unsure_events"] += 1
                self.tstats["events"] += 1
                if self.tracker_cfg.get("mht"):
                    self.nhat = self.hyps[0][1].copy()
                    self.arrived = self.hyps[0][2].copy()
                else:
                    self.nhat = np.maximum(self.nhat + step, 0)
            elif np.isfinite(dC):
                self.noise_track = 0.98 * self.noise_track + 0.02 * float(np.median(np.abs(pulse)))
            limit = self.tracker_cfg["zone_noise"]
            if limit is not None:
                calm = step == 0                          # zones the event is not credited to still tell their noise
                self.zone_abs[calm] += 0.05 * (np.minimum(np.abs(pulse[calm]), 3.0) - self.zone_abs[calm])
                # Only a zone that stands out: the plant's first start upsets every zone's model at once.
                # Blocked while it lasts, and for the day after 3 h of it (a start-up burst passes sooner).
                loud = self.zone_abs > max(float(limit), 4.0 * float(np.median(self.zone_abs)))
                self.loud_steps += loud
                self.noisy = loud | (self.loud_steps >= 36)
            if self.hist[r]["count"] == 0:
                self.noisy[:] = False
                self.loud_steps[:] = 0
                self.nhat[:] = 0
                self.unsure = False
                self.blocked[:] = False
                self.arrival_evidence[:] = 0.0
                self.extra_evidence[:] = 0.0
                self.arrived[:] = 0
                self.clear_departures[:] = 0
                self.hyps = [(0.0, np.zeros(self.nz), np.zeros(self.nz))]
                self.unlocated = 0
                self.suspect[:] = False
                if self.day_events >= 10:              # quality of the day just ended
                    self.last_unsure_rate = self.day_unsure / self.day_events
                self.day_events = self.day_unsure = 0
        self._rls(x, y)
        self.rows += 1
        self.tstats["rows"] += 1
        # keep the buffers short
        if len(self.hist) > 16:
            drop = len(self.hist) - 16
            del self.hist[:drop], self.people[:drop]
        if len(self.J) > 16:
            del self.J[:len(self.J) - 16]

    def _mht_event(self, pulse, sign, k):
        """Multi-hypothesis assignment (PLAN.md Dec 14). Each hypothesis holds per-zone counts and today's arrivals;
        an event of k persons expands every hypothesis over the zones it could be, weighted by how well a one-person
        pulse there explains the residual (Gaussian core plus a wide outlier component). Arrivals respect the
        building's per-zone headcount, departures need an occupant, so later events can settle an ambiguous one
        instead of blocking its zones for the day. Returns the step of the most likely hypothesis."""
        cfg = self.tracker_cfg["mht"]
        sigma = max(float(cfg.get("sigma_min", 0.12)), float(cfg.get("sigma_scale", 1.5)) * self.noise_track / 0.674)
        eps, wide = float(cfg.get("eps", 0.05)), float(cfg.get("wide", 0.6))
        if self.tracker_cfg["zone_noise"] is not None:
            sigma = np.maximum(sigma, 1.25 * self.zone_abs)        # mean |x| -> standard deviation
            wide = np.maximum(wide, 3.0 * sigma)
        width, keep = int(cfg.get("branch", 6)), int(cfg.get("keep", 64))
        cap = self._capacity() if cfg.get("cap_hard", True) else np.inf

        ghost = float(cfg.get("ghost", 3.0))           # log-penalty: a departure from a zone with no credited occupant

        def logp(e):
            return np.logaddexp(np.log((1.0 - eps) / sigma) - 0.5 * (e / sigma) ** 2,
                                np.log(eps / wide) - 0.5 * (e / wide) ** 2)

        hyps = [(lw, n, a, np.zeros(self.nz)) for lw, n, a in self.hyps]
        for _ in range(k):
            out = {}
            for lw, n, a, st in hyps:
                if sign > 0:
                    ok = a < cap - 1e-9
                    if not ok.any():
                        ok = np.ones(self.nz, dtype=bool)
                    gain = logp(pulse - sign * (np.abs(st) + 1.0)) - logp(pulse - sign * np.abs(st))
                    gain = np.where(ok, gain, -np.inf)
                else:
                    # A departure from a zone with no credited occupant means its arrival was missed: allowed, at a cost.
                    gain = logp(pulse - sign * (np.abs(st) + 1.0)) - logp(pulse - sign * np.abs(st))
                    gain = np.where(n > 0, gain, gain - ghost if ghost >= 0 else -np.inf)
                for z in np.argsort(-gain)[:width]:
                    if not np.isfinite(gain[z]):
                        break
                    n2, a2, st2 = n.copy(), a.copy(), st.copy()
                    st2[z] += sign
                    if sign > 0:
                        n2[z] += 1
                        a2[z] += 1
                    elif n2[z] > 0:
                        n2[z] -= 1
                    else:
                        a2[z] = max(a2[z], 1.0)            # ghost: it was entered, and is empty now
                    key = (n2.tobytes(), a2.tobytes())
                    w = lw + float(gain[z])
                    if key in out:
                        out[key] = (np.logaddexp(out[key][0], w),) + out[key][1:] if w <= out[key][0] else \
                            (np.logaddexp(out[key][0], w), n2, a2, st2)
                    else:
                        out[key] = (w, n2, a2, st2)
            if not out:                                   # nothing consistent: restart from the greedy MAP view
                self.tstats["mht_resets"] = self.tstats.get("mht_resets", 0) + 1
                return np.zeros(self.nz)                  # (no hypothesis has an occupant to lose: ignore the event)
            hyps = sorted(out.values(), key=lambda h: -h[0])[:keep]
        top = hyps[0][0]
        if sign > 0:
            # An arrival no zone clearly shows (the MAP's credited pulse below `weak`) may be in any zone: no
            # never-entered releases for the rest of the day.
            st = hyps[0][3]
            if (st > 0).any() and float(np.min(pulse[st > 0] / st[st > 0])) < float(cfg.get("weak", 0.6)):
                band = cfg.get("suspect_band")
                if band is None:
                    self.unlocated += 1
                else:
                    # Only the zones whose pulse came close to the weakest credited one could hold the arrival.
                    self.suspect |= pulse >= float(np.min(pulse[st > 0] / st[st > 0])) - float(band)
        self.hyps = [(lw - top, n, a) for lw, n, a, _ in hyps]
        return hyps[0][3]

    def _mht_probs(self):
        w = np.exp(np.array([h[0] for h in self.hyps]))
        w /= w.sum()
        n = np.array([h[1] for h in self.hyps])
        a = np.array([h[2] for h in self.hyps])
        return w @ ((a > 0) & (n == 0)), w @ (a == 0), w @ (n > 0)

    def _rls(self, x, y):
        lam = float(self.tracker_cfg["forget"])
        P = self.cov
        Px = np.einsum("zij,zj->zi", P, x)
        denom = lam + np.einsum("zi,zi->z", x, Px)
        gain = Px / denom[:, None]
        err = y - np.einsum("zd,zd->z", x, self.theta)
        self.theta = self.theta + gain * err[:, None]
        self.cov = (P - np.einsum("zi,zj->zij", gain, Px)) / lam

    def trusted(self):
        ready = (self.rows >= int(self.tracker_cfg["warmup_rows"]) and self.noise_track < float(self.tracker_cfg["max_noise"])
                 and bool(np.all(self.theta[:, 0] > 0)))
        if not ready:
            # With `keep_armed`, a passing noise spike (the first morning's arrivals) only pauses the tracker: its counts
            # have run since the last empty building, so they stay valid (PLAN.md Dec 14).
            if not (self.tracker_cfg.get("keep_armed") and getattr(self, "armed", False)
                    and bool(np.all(self.theta[:, 0] > 0))):
                self.armed = False
            return False
        # Start only from an empty building, so the per-zone counts begin from a known state.
        if not getattr(self, "armed", False) and self.hist and self.hist[-1]["count"] == 0:
            self.armed = True
        return getattr(self, "armed", False)

    # ------------------------------------------------------------ sensing
    def _sense(self, obs):
        # The parent's own sensing keeps its state across steps: give it back its own view before it updates.
        if self.parent_state is not None:
            self.released, self.leaving, self.day_off = self.parent_state
        super()._sense(obs)
        self.parent_state = (self.released.copy(), self.leaving, self.day_off)
        try:
            self._track(obs)
        except Exception:
            self.tracker_dead = True
            return
        hour, _ = self._clock(obs)
        if self.track_hour is not None and hour < self.track_hour:
            self.entered[:] = False
        self.track_hour = hour
        occupied = self.nhat > 0
        self.entered |= occupied
        if getattr(self, "tracker_dead", False) or not self.trusted() or self.unsure:
            return
        if self.tracker_cfg["cold_off"] and getattr(self, "regime", "mild") == "cold":
            return                                      # deep cold: assignments are unreliable (PLAN.md)
        ema = getattr(self, "outside_ema", None)
        if ema is not None and ema < 273.15 + float(self.tracker_cfg["min_outside_c"]):
            # Below 0 °C assignments degrade in some buildings (PLAN.md): allow only after a day of mild-weather
            # quality (in mild weather ~3% of events are ambiguous).
            cap = self.tracker_cfg.get("cold_max_unsure")
            if cap is None or self.last_unsure_rate is None or self.last_unsure_rate >= float(cap):
                return
        if self.tracker_cfg["heating_off"] and (len(self.coil_day) < 288 or np.mean(self.coil_day) > PERSON_W):
            return                                      # heated in the last 24 h: releases did not pay (PLAN.md)
        self.tstats["trusted_rows"] += 1
        gone = self.entered & ~occupied & ~self.blocked
        mht = self.tracker_cfg.get("mht")
        if mht:
            p_gone, p_unentered, _ = self._mht_probs()
            sure = 1.0 - float(mht.get("delta", 0.02))
            gone = p_gone >= sure
            if mht.get("suspect_band") is not None:
                # A zone that may have taken a weak arrival, credited fewer arrivals than its headcount, may still
                # hold that occupant when its credited ones have left (train_2 zone 6, PLAN.md Dec 14).
                gone &= ~(self.suspect & (self.hyps[0][2] < self._capacity()))
        if self.tracker_cfg.get("extra_max") is not None:
            # Headcount per zone is uniform within a building (the parent's capacity: peak count / zones). A zone
            # credited fewer arrivals than that, with arrival evidence its credits do not explain, may still hold an
            # occupant whose arrival went to another zone: one such release cost a month's gain (PLAN.md Dec 12).
            short = self.arrived < self._capacity()
            gone &= ~(short & (self.extra_evidence >= float(self.tracker_cfg["extra_max"])))
        if self.tracker_cfg["zone_noise"] is not None:
            gone &= ~self.noisy
        if self.tracker_cfg.get("clear_release"):
            # As many clear departures as the zone's capacity: empty for the day, even if an ambiguous event blocked it.
            gone |= self.clear_departures >= self._capacity()
        if self.tracker_cfg["mode"] == "gone+never" and hour >= float(self.tracker_cfg["never_hour"]):
            if mht:
                if self.unlocated == 0:
                    gone |= ((p_unentered >= sure) & ~self.suspect
                             & (self.arrival_evidence < float(self.tracker_cfg["min_margin"])))
            else:
                gone |= ~self.entered & ~self.blocked & (self.arrival_evidence < float(self.tracker_cfg["min_margin"]))
        if self.tracker_cfg["zone_noise"] is not None:
            gone &= ~self.noisy
        # Never release less than the parent would on its own: blocked or untracked zones keep its own releases.
        own_released, own_leaving, own_day_off = self.parent_state
        if own_leaving and not own_day_off:
            gone = gone | own_released
        self.released = gone
        self.leaving = bool(gone.any())
        self.day_off = False


TRACKER = {'cold_off': False, 'extra_max': 0.3, 'heat_prior': 1000.0, 'heating_off': False, 'keep_armed': True, 'mht': {'delta': 0.1, 'suspect_band': 0.3}, 'min_outside_c': -99.0, 'mode': 'gone+never', 'neighbors': True, 'never_hour': 13.0, 'pulse_ar': 0.3, 'warmup_rows': 200, 'zone_noise': 0.35}


# ---------------------------------------------------------------------------------------------------------------
# Night flushing (ours): sbx/analytical/controller/hbd_flush.py. Before a working day, zones the chiller served on
# the last one are cooled with outside air while that costs less fan energy than the chiller energy it saves.
# ---------------------------------------------------------------------------------------------------------------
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


FLUSH = {'air_low': 293.6, 'gas_penalty': 0.7, 'heat_days': 2, 'heat_wh_m2': 2.0, 'hours': 8.0, 'late_low': 294.4, 'max_heat': 0.12, 'min_dt': 2.0, 'min_wh_m2': 10.0, 'price': 1.2, 'prior_wh_m2': 60.0, 'retain': 0.65, 'tau_h': 8.0, 'until_h': 0.3}


# ---------------------------------------------------------------------------------------------------------------
# Warm-up shape (ours): sbx/analytical/controller/hbd_warmup.py. The heating ramp before the start ends later.
# ---------------------------------------------------------------------------------------------------------------
LEADS = ("LEAD_BASE_HOURS", "LEAD_HOURS_PER_K", "LEAD_MIN_HOURS", "LEAD_MAX_HOURS")


class WarmupHBD(FlushHBD):
    WARMUP = {"slack": 3.0, "lead": 1.0, "push": 1.0, "rate": 0.0, "slack_high": 3.0,
              "deep_k": 0.0, "deep_from": 12.0, "deep_max": 12.0, "easy": 1.0, "easy_gap": 5.0,
              "easy_out": None, "easy_hold": False, "ahu_lead": False, "ahu_lead_out": None, "shrink": 0.96, "eos": 0}

    def __init__(self, meta, spec, params=None):
        params = dict(params or {})
        self.wu = {**self.WARMUP, **(params.pop("warmup", None) or {})}
        super().__init__(meta, spec, params)

    def reset(self):
        super().reset()
        self.deep_gap = 0.0
        self.night_gap, self.night_out = 0.0, np.inf

    def _outside_c(self, obs):
        col = next((c for c in self.outside_col if c is not None), None)
        return self._kelvin(obs[col], "outside_air_temperature_sensor", 290.0) - 273.15 if col is not None else 16.85

    def _targets(self, obs, estimate, hour, day):
        keep = {k: getattr(self, k) for k in LEADS}
        for k, v in keep.items():
            setattr(self, k, v * float(self.wu["lead"]))
        if self.wu["easy"] != 1.0:
            gap, out = float(np.median(self.comfort[0] - estimate)), self._outside_c(obs)
            if self.wu["easy_hold"]:
                shut = obs[self.now_col] <= 0.5 if self.now_col is not None else not self.day_start <= hour < self.day_end
                self.night_gap, self.night_out = (max(self.night_gap, gap), min(self.night_out, out)) if shut else (0.0, np.inf)
                worst_gap, out = self.night_gap, self.night_out
            else:
                worst_gap = gap
            limit = self.wu["easy_out"]
            if gap > 0.0 and worst_gap < float(self.wu["easy_gap"]) and (limit is None or out > float(limit)):
                for k in LEADS:
                    setattr(self, k, getattr(self, k) * float(self.wu["easy"]))
        if self.wu["deep_k"]:
            idle = obs[self.now_col] <= 0.5 if self.now_col is not None else not self.day_start <= hour < self.day_end
            self.deep_gap = max(self.deep_gap, float(np.median(self.comfort[0] - estimate))) if idle else 0.0
            need = min(float(self.wu["deep_k"]) * (self.deep_gap - float(self.wu["deep_from"])), float(self.wu["deep_max"]))
            if need > 0.0:
                self.LEAD_MIN_HOURS = max(self.LEAD_MIN_HOURS, need)
                self.LEAD_MAX_HOURS = max(self.LEAD_MAX_HOURS, need)
        checked, scale = self.morning_checked, self.lead_scale
        try:
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            late = None
            if engaged and not now and self.wu["ahu_lead"]:
                limit, ema = self.wu["ahu_lead_out"], getattr(self, "outside_ema", None)
                if limit is None or (ema is not None and ema < 273.15 + float(limit)):
                    margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
                    miss = np.maximum(np.maximum(self.comfort[0] + margin - estimate, estimate - self.comfort[1] + margin), 0.0)
                    wait = self._hours_to_start(hour, day)
                    late = np.zeros(self.nz, dtype=bool)
                    for group in self.members:
                        lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * float(miss[group].max()))
                                             * self.lead_scale, self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
                        late[group] = wait > lead
        finally:
            for k, v in keep.items():
                setattr(self, k, v)
        if float(self.wu["shrink"]) != 0.96 and self.morning_checked and not checked and self.lead_scale < scale:
            self.lead_scale = float(np.clip(scale * float(self.wu["shrink"]), 0.5, 4.0))
        if late is not None:
            low, high, engaged = self._finish(obs, estimate, hour, day, low, high, now, engaged)
            low = np.where(late, self.comfort[0] - self.SETBACK_COLD, low)
            high = np.where(late, self.comfort[1] + self.SETBACK_WARM, high)
            return low, high, now, bool((~late).any())
        low, high, engaged = self._finish(obs, estimate, hour, day, low, high, now, engaged)
        if self.wu["eos"] and now and (self.day_end - hour) % 24.0 <= float(self.wu["eos"]) / 12.0 + 1e-6:
            # The reward of this step counts the occupancy at its end, which is zero when the comfort day closes.
            return (np.full(self.nz, self.comfort[0] - self.SETBACK_COLD),
                    np.full(self.nz, self.comfort[1] + self.SETBACK_WARM), now, False)
        return low, high, now, engaged

    def _finish(self, obs, estimate, hour, day, low, high, now, engaged):
        rate = float(self.wu["rate"])
        if rate and not now:
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
            goal = self.comfort[0] + margin
            gap = np.maximum(goal - estimate, 0.0)
            steps = max(1.0, self._hours_to_start(hour, day) * 12.0 - float(self.wu["slack"]))
            start = gap >= rate * (steps - 1.0)          # at `rate` K per step it would only just arrive
            idle = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
            low = np.where(start, np.minimum(estimate + gap / steps, goal), idle)
            return low, high, bool(engaged or (start & (gap > 0)).any())
        if engaged and not now and float(self.wu["slack_high"]) != 3.0:
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
            top = self.comfort[1] - margin
            steps = max(1.0, self._hours_to_start(hour, day) * 12.0 - float(self.wu["slack_high"]))
            high = np.where(estimate > top, estimate - (estimate - top) / steps, top)
        if engaged and not now:
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
            goal = self.comfort[0] + margin
            steps = max(1.0, self._hours_to_start(hour, day) * 12.0 - float(self.wu["slack"]))
            share = min(1.0, float(self.wu["push"]) / steps) if steps > 1.0 else 1.0
            low = np.minimum(np.where(estimate < goal, estimate + (goal - estimate) * share, goal), goal)
        return low, high, engaged


WARMUP = {'deep_k': 0.6, 'easy': 0.55, 'easy_hold': True, 'easy_out': None, 'eos': 1, 'slack': 1.0, 'slack_high': 1.0}


# ---------------------------------------------------------------------------------------------------------------
# Plant constants checked online (ours): sbx/analytical/controller/hbd_adaptive.py. No effect on the kit's plant.
# ---------------------------------------------------------------------------------------------------------------
class AdaptiveHBD(WarmupHBD):
    ADAPT = {"min_steps": 36, "max_steps": 288, "ratio": 0.5, "ratio_again": 0.9, "fade": 0.97,
             "heat_w_per_zone": 1000.0}
    SCALES = 2.0 ** (np.arange(-6, 7) / 4.0)          # 0.35 .. 2.8 in steps of 19%

    def __init__(self, meta, spec, params=None):
        params = dict(params or {})
        self.ad = {**self.ADAPT, **(params.pop("adapt", None) or {})}
        super().__init__(meta, spec, params)

    def reset(self):
        super().reset()
        self.__dict__.pop("COIL_WK", None)
        self.water_scale = 1.0
        m = len(self.SCALES)
        self.bank_theta = np.zeros((m, self.nz, self.dim))
        self.bank_cov = np.broadcast_to(np.eye(self.dim) * 1e3, (m, self.nz, self.dim, self.dim)).copy()
        self._wall_prior(self.bank_theta, self.bank_cov)
        self.bank_err = np.zeros(m)
        self.bank_steps = 0
        self.sent_recirc = None
        self.recirc_col = [self.col.get(f"ahs_{a}_recirculation_percentage_command") for a in self.ahus]

    # ------------------------------------------------------------ water constant
    def _track(self, obs):
        if np.all(self.flow_col >= 0):
            flow = obs[self.flow_col]
            if np.all(np.isfinite(flow) & (flow > 0.01) & (flow < 100.0)):
                self.heat.max_flow = flow
        super()._track(obs)
        if self.bank_steps < int(self.ad["max_steps"]) and self.hist:
            try:
                self._check_water()
            except Exception:                  # the check is insurance: never let it take the tracker down
                self.bank_steps = int(self.ad["max_steps"])

    def _check_water(self):
        self.hist[-1]["coils"] = np.stack([self.heat.coil_at(s / self.water_scale) for s in self.SCALES])
        r = len(self.hist) - 2
        if r < LAGS + 1 or any("coils" not in self.hist[r - lag] for lag in range(LAGS)):
            return
        x = np.repeat(self._features(r)[None], len(self.SCALES), axis=0)
        for lag in range(LAGS):
            h = self.hist[r - lag]
            x[:, :, lag] += (h["coils"] - h["coil"]) / Q_SCALE
        y = self.hist[r + 1]["T0"] - self.hist[r]["T0"]
        err = y - np.einsum("mzd,mzd->mz", x, self.bank_theta)
        Px = np.einsum("mzij,mzj->mzi", self.bank_cov, x)
        gain = Px / (1.0 + np.einsum("mzi,mzi->mz", x, Px))[..., None]
        self.bank_theta += gain * err[..., None]
        self.bank_cov -= gain[..., None] * Px[:, :, None, :]
        if float(np.mean(self.hist[r]["coil"])) < float(self.ad["heat_w_per_zone"]):
            return
        self.bank_err = float(self.ad["fade"]) * self.bank_err + np.mean(np.minimum(err ** 2, 0.25), axis=1)
        self.bank_steps += 1
        best = int(np.argmin(self.bank_err))
        used = int(np.argmin(np.abs(self.SCALES - self.water_scale)))
        if (best != used and self.bank_steps >= int(self.ad["min_steps"])
                and self.bank_err[best] < self.bank_err[used]
                * float(self.ad["ratio" if self.water_scale == 1.0 else "ratio_again"])):
            self._use_scale(best)

    def _use_scale(self, i):
        old, new = self.water_scale, float(self.SCALES[i])
        self.water_scale = new
        self.COIL_WK = type(self).COIL_WK * new
        self.heat.kv *= new / old
        for h in self.hist:
            if "coils" in h:
                h["coil"] = h["coils"][i]
        # The tracker was fitted on the wrong heat: give it this candidate's model and let it arm again.
        self.theta, self.cov = self.bank_theta[i].copy(), self.bank_cov[i].copy()
        self.J, self.noise_track, self.armed, self.unsure, self.rows = [], 0.5, False, True, 0

    # ------------------------------------------------------------ recirculation cap
    def _decide(self, obs):
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if self.sent_recirc is not None:
            for sent, col in zip(self.sent_recirc, self.recirc_col):
                if sent is None or col is None:
                    continue
                seen = float(arr[col])
                if 0.0 <= seen < sent - 0.02:
                    self._cap_recirculation(seen)
        self._plans = []
        action = super()._decide(obs)
        self.sent_recirc = self._plans if len(self._plans) == self.na else None
        return action

    def _dispatch(self, *args):
        plan = super()._dispatch(*args)
        self._plans.append(plan["recirc"] if plan["run"] else None)
        return plan

    def _cap_recirculation(self, cap):
        self.RECIRCULATION_CAP = cap
        self.RECIRCULATIONS = np.unique(np.minimum(self.RECIRCULATIONS, cap))[::-1]
        p, s, r = np.meshgrid(self.PRESSURES, self.SETPOINTS, self.RECIRCULATIONS, indexing="ij")
        self.grid_p, self.grid_s, self.grid_r = p.ravel(), s.ravel(), r.ravel()

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(), "water_scale": self.water_scale, "recirc_cap": self.RECIRCULATION_CAP}


# ---------------------------------------------------------------------------------------------------------------
# Constants that follow the outdoor average (ours): sbx/analytical/controller/hbd_season.py. Building-mass constants
# for weather with cool nights, and a cooler hot-water loop in mild weather.
# ---------------------------------------------------------------------------------------------------------------
class SeasonHBD(AdaptiveHBD):
    WARM = {"above_c": None, "below_c": None, "hysteresis_k": 4.0, "set": {}}
    RESET = {"from_c": None, "to_c": 9.0, "set": {}}

    def __init__(self, meta, spec, params=None):
        params = dict(params or {})
        self.season = {**self.WARM, **(params.pop("warm", None) or {})}
        self.slide = {**self.RESET, **(params.pop("reset", None) or {})}
        names = set(self.season["set"]) | set(self.slide["set"])
        unknown = names - set(PARAMS)
        if set(self.season["set"]) & set(self.slide["set"]):
            raise ValueError("a constant can be in the warm set or in the reset, not in both")
        if unknown or "ZONE_J_PER_M2K" in names:      # the learned zone gains would have to be rescaled
            raise ValueError(f"warm set: unknown or unsupported constants {sorted(unknown) or ['ZONE_J_PER_M2K']}")
        super().__init__(meta, spec, params)

    def reset(self):
        super().reset()
        self.warm = False

    def _decide(self, obs):
        ema = self.outside_ema                                     # the average up to the last step
        if ema is not None and self.regime == "mild":              # the deep-cold set is RegimeHBD's business
            self._follow(ema - 273.15)
        return super()._decide(obs)

    def _follow(self, outside):
        low, high = self.season["above_c"], self.season["below_c"]
        if low is not None:
            half = 0.5 * float(self.season["hysteresis_k"])
            half = 0.0 if self.steps_seen == 1 else -half if self.warm else half     # first average: no history to hold on to
            warm = outside > float(low) + half and (high is None or outside < float(high) - half)
            if warm != self.warm:
                self.warm = warm
                self._set_constants({**self.sets["mild"], **(self.season["set"] if warm else {})})
                self.coupling = self.MASS_W_PER_M2K * self.area
        start = self.slide["from_c"]
        if start is not None:
            share = min(1.0, max(0.0, (outside - float(start)) / (float(self.slide["to_c"]) - float(start))))
            mild = self.sets["mild"]
            self._set_constants({k: mild[k] + share * (v - mild[k]) for k, v in self.slide["set"].items()})

    @property
    def steps_seen(self):
        return sum(self.regime_steps.values())


WARM = {'above_c': 16.0, 'below_c': 26.0, 'hysteresis_k': 2.0, 'set': {'MASS_W_PER_M2K': 7.9050654276375525, 'MASS_RATE': 0.03707082078513395}}
RESET = {'from_c': 5.0, 'to_c': 9.0, 'set': {'HOT_WATER_ACTIVE': 312.0, 'LEAD_MIN_HOURS': 0.66}}


class TunedPolicy(SeasonHBD):
    def __init__(self, building_meta_data, action_spec=None):
        super().__init__(building_meta_data, action_spec, {**REGIME_PARAMS, "tracker": TRACKER, "flush": FLUSH, "warmup": WARMUP, "warm": WARM, "reset": RESET})


# ---------------------------------------------------------------------------------------------------------------
# Submission safety layer (ours). One invalid action fails the whole submission, so every action goes through
# Sanitizer, and an exception inside the controller repeats the last valid action instead of propagating.
# ---------------------------------------------------------------------------------------------------------------
from dataclasses import dataclass, field  # noqa: E402
from typing import Any  # noqa: E402

@dataclass
class Sanitizer:
    """Makes any policy output a valid action: finite, clipped to the spec, right dtype and shape.

    One invalid action fails the whole Kaggle submission, so this sits in front of every rollout.
    `fixes` counts how often it had to change something (should stay 0 for a correct policy).
    """

    spec: Any
    fixes: dict[str, int] = field(default_factory=lambda: {"nonfinite": 0, "clipped": 0, "shape": 0})

    def __call__(self, action: dict) -> dict:
        out = {}
        for key, dtype in (("continuous_action", np.float32), ("discrete_action", np.int32)):
            box = self.spec[key]
            a = np.asarray(action[key], dtype=np.float64).reshape(-1)
            if a.shape != tuple(box.shape):
                self.fixes["shape"] += 1
                a = np.resize(a, box.shape) if a.size else np.zeros(box.shape)
            bad = ~np.isfinite(a)
            if bad.any():
                self.fixes["nonfinite"] += 1
                a = np.where(bad, 0.0, a)
            if key == "discrete_action":
                a = np.rint(a)
            clipped = np.clip(a, box.low, box.high)
            if np.any(clipped != a):
                self.fixes["clipped"] += 1
            out[key] = clipped.astype(dtype)
        return out

class SafePolicy(TunedPolicy):
    """TunedPolicy behind the sanitizer, with a last-valid-action fallback."""

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self._sanitize = Sanitizer(action_spec)
        self._last_action = None
        self.controller_errors = 0

    def _neutral_action(self):
        spec = self._sanitize.spec
        return {k: (np.asarray(spec[k].low, np.float64) + np.asarray(spec[k].high, np.float64)) / 2.0
                for k in ("continuous_action", "discrete_action")}

    def get_action(self, obs):
        try:
            action = super().get_action(obs)
        except Exception:
            self.controller_errors += 1
            action = self._last_action if self._last_action is not None else self._neutral_action()
        action = self._sanitize(action)
        self._last_action = action
        return action
