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
# Weather regime (ours): sbx/controller/hbd_regime.py. Two sets of the notebook's own constants,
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
        "DISTURBANCE_RATE": 0.8470960704817884,
        "ELECTRIC_WEIGHT": 2.2324403158352517,
        "EMPTY_CONFIRM_HOURS": 0.25,
        "GAIN_RATE": 0.043431718316063114,
        "GAIN_STEP_W_PER_M2": 6.289992966766509,
        "HOT_WATER_ACTIVE": 319.85197276668424,
        "HOT_WATER_BOOST": 350.0,
        "HOT_WATER_IDLE": 313.5136189691242,
        "LEAD_BASE_HOURS": 0.2,
        "LEAD_HOURS_PER_K": 0.11,
        "LEAD_MAX_HOURS": 3.0,
        "LEAD_MIN_HOURS": 0.5,
        "MARGIN_SIGMA": 1.3727398620470603,
        "MASS_RATE": 0.025952373733113678,
        "MASS_W_PER_M2K": 12.469445627915878,
        "MAX_MARGIN": 0.36608535682345944,
        "OCC_RELEASE_COLD": 7.1495120412468705,
        "OCC_RELEASE_WARM": 10.46399271245116,
        "SETBACK_COLD": 13.196069061652349,
        "SETBACK_WARM": 12.41439924287902,
        "ZONE_J_PER_M2K": 3892.270160151098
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
# Per-zone occupancy tracker (ours): sbx/controller/zone_heat.py rebuilds each zone's HVAC heat from the
# observation; sbx/controller/hbd_tracked.py learns per-zone models online and releases zones it tracked as left.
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

        demand = np.maximum(damper * BOX_MAX_FLOW * np.sqrt(np.maximum(pressure[self.ahu_index], 0.0) / DESIGN_PA), 1e-5)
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
        water = valve * KV * math.sqrt(max(dp, 0.0)) / 3600.0
        eff = np.minimum(1.0, WATER_CP * WATER_RHO * water / c_air)
        gap = tw - ts
        heating = gap > 0
        headroom = T_DISCHARGE_MAX - ts
        cap = np.where(headroom <= 0, 0.0, headroom / np.where(heating, gap, 1.0))
        eff = np.where(heating, np.minimum(eff, cap), eff)
        coil = eff * c_air * gap
        internal = INTERNAL_W_PER_M2 * self.area * (1.0 if comfort else STANDBY)
        return c_air, ts, coil, internal


LAGS = 3          # heat and temperature lags
BASELINE = 3      # rows the pulse is measured against
Q_SCALE = 1000.0  # W -> kW keeps the least-squares well conditioned
T_REF = 293.15


class TrackedRegimeHBD(RegimeHBD):
    TRACKER = {"mode": "gone+never", "never_hour": 12.0, "warmup_rows": 288, "max_noise": 0.25, "forget": 1.0,
               "min_margin": 0.3, "cold_off": True, "heating_off": False,
               "min_outside_c": 0.0}

    def __init__(self, meta, spec, params=None):
        params = dict(params or {})
        self.tracker_cfg = {**self.TRACKER, **(params.pop("tracker", None) or {})}
        self._meta_for_heat = meta
        super().__init__(meta, spec, params)

    def reset(self):
        super().reset()
        n = self.nz
        self.heat = ZoneHeat(self._meta_for_heat, self.zones)
        self.dim = LAGS + LAGS + 4 + 3
        self.theta = np.zeros((n, self.dim))
        self.cov = np.repeat(np.eye(self.dim)[None] * 1e3, n, axis=0)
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
        self.tstats = {"rows": 0, "events": 0, "fallbacks": 0, "trusted_rows": 0, "unsure_events": 0}

    # ------------------------------------------------------------ tracker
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
            pulse = J - np.mean(self.J[-1 - BASELINE:-1], axis=0)
            dC = self.hist[r]["count"] - self.hist[r - 1]["count"]
            if np.isfinite(dC) and dC != 0:
                k = int(round(abs(dC)))
                step = np.zeros(self.nz)
                if dC > 0:
                    # Arrival evidence per zone today: a zone that lost an arrival to a neighbour still shows a pulse.
                    self.arrival_evidence = np.maximum(self.arrival_evidence, pulse)
                else:
                    # A clear departure pulse is direct evidence that someone left this zone, whichever zone the event
                    # is credited to (no same-day returns; PLAN.md Dec 12: 878 pulses <= -0.7, none in an occupied zone).
                    self.clear_departures += pulse <= -0.7
                if dC > 0:                                   # arrivals: the largest positive pulses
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
                if chosen.any() and eligible.any():
                    weakest = float(np.min(sign * pulse[chosen]))
                    margin = weakest - float(np.max(sign * pulse[eligible]))
                    self.day_events += 1
                    if margin < float(self.tracker_cfg["min_margin"]):
                        self.day_unsure += 1
                        close = eligible & (sign * pulse > weakest - float(self.tracker_cfg["min_margin"]))
                        self.blocked |= chosen | close
                        self.tstats["unsure_events"] += 1
                self.tstats["events"] += 1
                self.nhat = np.maximum(self.nhat + step, 0)
            elif np.isfinite(dC):
                self.noise_track = 0.98 * self.noise_track + 0.02 * float(np.median(np.abs(pulse)))
            if self.hist[r]["count"] == 0:
                self.nhat[:] = 0
                self.unsure = False
                self.blocked[:] = False
                self.arrival_evidence[:] = 0.0
                self.extra_evidence[:] = 0.0
                self.arrived[:] = 0
                self.clear_departures[:] = 0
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
        if self.tracker_cfg.get("extra_max") is not None:
            # Headcount per zone is uniform within a building (the parent's capacity: peak count / zones). A zone
            # credited fewer arrivals than that, with arrival evidence its credits do not explain, may still hold an
            # occupant whose arrival went to another zone: one such release cost a month's gain (PLAN.md Dec 12).
            short = self.arrived < self._capacity()
            gone &= ~(short & (self.extra_evidence >= float(self.tracker_cfg["extra_max"])))
        if self.tracker_cfg.get("clear_release"):
            # As many clear departures as the zone's capacity: empty for the day, even if an ambiguous event blocked it.
            gone |= self.clear_departures >= self._capacity()
        if self.tracker_cfg["mode"] == "gone+never" and hour >= float(self.tracker_cfg["never_hour"]):
            gone |= ~self.entered & ~self.blocked & (self.arrival_evidence < float(self.tracker_cfg["min_margin"]))
        # Never release less than the parent would on its own: blocked or untracked zones keep its own releases.
        own_released, own_leaving, own_day_off = self.parent_state
        if own_leaving and not own_day_off:
            gone = gone | own_released
        self.released = gone
        self.leaving = bool(gone.any())
        self.day_off = False


TRACKER = {'extra_max': 0.3, 'forecast_regime_h': 24.0, 'heating_off': False, 'min_outside_c': 0.0, 'mode': 'gone+never', 'never_hour': 13.0}


# ---------------------------------------------------------------------------------------------------------------
# Holiday awareness (ours): sbx/controller/hbd_holiday.py. Occupants stay home on US federal holidays;
# the date comes from matching the outside-air trace to the kit's replayed 2023 weather (embedded below).
# ---------------------------------------------------------------------------------------------------------------
import base64  # noqa: E402
import datetime  # noqa: E402
import zlib  # noqa: E402

# US federal holidays as the simulator's `holidays.US()` lists them (observed dates included), 2023-2024.
US_HOLIDAYS = frozenset(datetime.date.fromisoformat(d) for d in (
    "2023-01-01", "2023-01-02", "2023-01-16", "2023-02-20", "2023-05-29", "2023-06-19", "2023-07-04", "2023-09-04",
    "2023-10-09", "2023-11-10", "2023-11-11", "2023-11-23", "2023-12-25",
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02", "2024-10-14",
    "2024-11-11", "2024-11-28", "2024-12-25"))

WEATHER_YEAR_START = datetime.datetime(2023, 1, 1)
WEATHER_B64 = None        # the submission build embeds the hourly series here; sbx reads the kit's CSV files
MATCH_HOURS = 12.0        # first attempt; retried every hour up to MATCH_LAST_HOURS
MATCH_LAST_HOURS = 30.0
MATCH_OK_K = 0.05         # RMS of the best match
MATCH_GAP_K = 0.25        # RMS of the best other candidate (more than 2 h away, or another station)


def is_work_day(date: datetime.date) -> bool:
    return date.weekday() < 5 and date not in US_HOLIDAYS


def _weather() -> dict:
    """Hourly outside temperature (°C) per station, 2023-01-01 00:00 onward."""
    if WEATHER_B64 is not None:
        raw = np.frombuffer(zlib.decompress(base64.b64decode(WEATHER_B64)), dtype=np.int16)
        names = ("atlanta", "denver", "fairbanks", "minneapolis", "phoenix", "singapore")
        return {n: s.astype(float) / 10.0 for n, s in zip(names, raw.reshape(len(names), -1))}
    import pandas as pd
    from sbx import paths
    out = {}
    for f in sorted((paths.KIT / "smart_buildings" / "weather" / "csv").glob("*.csv")):
        df = pd.read_csv(f)
        out[f.stem] = df["TempC"].to_numpy(float)
    return out


def match_start(temps_c: np.ndarray, weather: dict):
    """Best (station, start datetime) for a 5-minute trace starting at the episode's first step, or None."""
    n = len(temps_c)
    best = []                                        # (rms, station, offset in 5-min steps)
    for name, hourly in weather.items():
        fine = np.interp(np.arange(0, (len(hourly) - 1) * 12 + 1) / 12.0, np.arange(len(hourly)), hourly)
        if len(fine) < n:
            continue
        # sliding sum of squared differences via cumulative sums and a correlation
        c1 = np.concatenate([[0.0], np.cumsum(fine)])
        c2 = np.concatenate([[0.0], np.cumsum(fine * fine)])
        m = len(fine) - n + 1
        cross = np.correlate(fine, temps_c, mode="valid")
        sse = (c2[n:n + m] - c2[:m]) - 2.0 * cross + float(np.dot(temps_c, temps_c))
        rms = np.sqrt(np.maximum(sse, 0.0) / n)
        order = np.argsort(rms)[:50]
        best.extend((float(rms[i]), name, int(i)) for i in order)
    if not best:
        return None
    best.sort()
    rms0, name0, off0 = best[0]
    rivals = [r for r, nm, off in best[1:] if nm != name0 or abs(off - off0) > 24]
    if rms0 > MATCH_OK_K or (rivals and rivals[0] < MATCH_GAP_K):
        return None
    return name0, WEATHER_YEAR_START + datetime.timedelta(minutes=5 * off0)


class HolidayTrackedHBD(TrackedRegimeHBD):
    start_date: datetime.date | None = None

    def __init__(self, meta, spec, params=None):
        names = list(meta["observation_field_names"])
        outside = [i for i, f in enumerate(names) if f.endswith("outside_air_temperature_sensor")]
        self.date_outside_col = outside[0] if outside else None
        super().__init__(meta, spec, params)

    def reset(self):
        super().reset()
        self.today = self.start_date
        self.last_clock_hour = None
        self.outside_trace = []
        self.date_found = None                   # (station, start datetime) once matched
        self.forecast = None                     # the matched station's 5-minute outside temperature (K)
        self.forecast_index = None               # its index at the latest observation
        self.plain_ema = None                    # the parent's 24 h outside average, kept without the forecast
        self.next_match = MATCH_HOURS

    # ---------------------------------------------------------------- date
    def _find_date(self, obs):
        if self.today is not None or self.date_outside_col is None or self.next_match is None:
            return
        value = float(obs[self.date_outside_col])
        if not np.isfinite(value):
            self.next_match = None
            return
        self.outside_trace.append(value - 273.15 if value > 150.0 else value)
        hours = (len(self.outside_trace) - 1) / 12.0
        if hours < self.next_match:
            return
        self.next_match = self.next_match + 1.0 if hours < MATCH_LAST_HOURS else None
        found = match_start(np.asarray(self.outside_trace), _weather_cached())
        if found is None:
            return
        station, start = found
        now = start + datetime.timedelta(minutes=5 * (len(self.outside_trace) - 1))
        hour, day = TrackedRegimeHBD._clock(self, obs)
        # the match must agree with the observed clock and weekday
        if abs(((now.hour + now.minute / 60.0) - hour + 12.0) % 24.0 - 12.0) > 0.2:
            self.next_match = None
            return
        if day is not None and now.weekday() != day:
            self.next_match = None
            return
        self.date_found = (station, start)
        hourly = _weather_cached()[station]
        self.forecast = 273.15 + np.interp(np.arange(0, (len(hourly) - 1) * 12 + 1) / 12.0, np.arange(len(hourly)), hourly)
        self.forecast_index = int(round((start - WEATHER_YEAR_START).total_seconds() / 300.0)) + len(self.outside_trace) - 1
        self.today = now.date()
        self.last_clock_hour = hour
        self.next_match = None

    def _sense(self, obs):
        super()._sense(obs)
        try:
            self._find_date(np.asarray(obs, dtype=float).reshape(-1))
        except Exception:
            self.next_match = None

    def _decide(self, obs):
        # With the date known, the regime follows the true outside temperature averaged over the past and the next
        # `forecast_regime_h` / 2 hours instead of a 24 h moving average that lags a cold snap (PLAN.md Dec 13). The
        # parent's EMA update is pre-set so that it lands exactly on that mean.
        span = self.tracker_cfg.get("forecast_regime_h")
        if span and self.forecast is not None and self.outside_ema is not None:
            i = self.forecast_index + 1
            half = int(round(float(span) * 6.0))
            window = self.forecast[max(0, i - half):i + half + 1]
            arr = np.asarray(obs, dtype=float).reshape(-1)
            temps = [self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan) for c in self.outside_col if c is not None]
            temps = [t for t in temps if np.isfinite(t)]
            if len(window) and temps:
                now = float(np.mean(temps))
                target = float(np.mean(window))
                if self.tracker_cfg.get("forecast_regime_cold_only"):
                    # enter cold on the forecast, leave it only when the plain lagging average agrees
                    target = min(target, self.plain_ema + self.alpha * (now - self.plain_ema))
                self.outside_ema = (target - self.alpha * now) / (1.0 - self.alpha)
        if self.forecast_index is not None:
            self.forecast_index += 1
        saved = self.outside_ema
        result = super()._decide(obs)
        # the plain 24 h average the parent would have kept, for the cold-only mode
        arr = np.asarray(obs, dtype=float).reshape(-1)
        temps = [self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan) for c in self.outside_col if c is not None]
        temps = [t for t in temps if np.isfinite(t)]
        if temps:
            now = float(np.mean(temps))
            self.plain_ema = now if self.plain_ema is None else self.plain_ema + self.alpha * (now - self.plain_ema)
        del saved
        return result

    # -------------------------------------------------------------- calendar
    def _clock(self, obs):
        hour, day = super()._clock(obs)
        if self.today is not None:
            if self.last_clock_hour is not None and hour < self.last_clock_hour - 12.0:   # local midnight passed
                self.today = self.today + datetime.timedelta(days=1)
            self.last_clock_hour = hour
        return hour, day

    def _hours_to_start(self, hour, day):
        if self.today is None:
            return super()._hours_to_start(hour, day)
        for ahead in range(10):
            date = self.today + datetime.timedelta(days=ahead)
            if is_work_day(date):
                wait = ahead * 24.0 + self.day_start - hour
                if wait > 0.0:
                    # After a long break (3+ idle days, i.e. a holiday weekend) the building mass has drifted further
                    # than after a weekend: start the recovery earlier (PLAN.md Dec 13).
                    extra = float(self.tracker_cfg.get("holiday_lead_h", 0.0))
                    if extra > 0.0:
                        idle = 0
                        while idle < 7 and not is_work_day(date - datetime.timedelta(days=idle + 1)):
                            idle += 1
                        if idle >= 3:
                            wait = max(wait - extra, 1e-3)
                    return wait
        return 99.0

    def _targets(self, obs, estimate, hour, day):
        if self.today is None or is_work_day(self.today):
            return super()._targets(obs, estimate, hour, day)
        # A holiday: no comfort period today (the weekend path), whatever the schedule flag says.
        now_col, day_end = self.now_col, self.day_end
        self.now_col, self.day_end = None, self.day_start
        try:
            return super()._targets(obs, estimate, hour, day)
        finally:
            self.now_col, self.day_end = now_col, day_end


_WEATHER = None


def _weather_cached():
    global _WEATHER
    if _WEATHER is None:
        _WEATHER = _weather()
    return _WEATHER


WEATHER_B64 = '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'


class TunedPolicy(HolidayTrackedHBD):
    def __init__(self, building_meta_data, action_spec=None):
        super().__init__(building_meta_data, action_spec, {**REGIME_PARAMS, "tracker": TRACKER})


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
