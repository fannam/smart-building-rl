"""RegimeHBD with a per-zone occupancy tracker (PLAN.md, Dec 11).

Each zone's HVAC heat is reconstructed exactly from the observation (`zone_heat.ZoneHeat`). A per-zone linear model,
learned online by recursive least squares, predicts the zone's next temperature change from that heat (plus 70 W per
person it believes is there), its own temperature lags, the comfort schedule (internal gains), the outside temperature
and the other zones' mean. An arrival or departure leaves a one-step pulse of about one person in its zone's
prediction error, one step after the building's num_occupants count moves. The tracker assigns the count change to
the zones with the largest pulses, keeping integer per-zone counts that are reset whenever the building is empty.

The release rule is the one whose ceiling was measured with true occupancy (sbx/analytical/oracle/occupancy_hbd.py): a zone is
released once everyone who came in today has left ("gone"), and with `never_hour` also when nobody has entered it by
that hour. Until the model is trustworthy (a day of data and a low pulse noise, armed at an empty building), and for
while RegimeHBD runs its cold set (`cold_off`), the parent's own sensing decides. An ambiguous assignment (the
chosen zones beat the next candidate by less than `min_margin` persons) blocks the zones involved for the day. With
`min_outside_c`, the tracker stands aside while the 24 h mean outdoor temperature is below 0 °C, where its assignment
accuracy fell (fairbanks_8: 100% above 0 °C, 93% at -10..0 °C, 80% below -10 °C). With `heating_off`, releases are used only if the building's reheat over the last 24 h averaged below one occupant's heat
(70 W): on the 30-day kit, tracker releases helped on heating-free weekdays and were neutral to harmful otherwise.

`neighbors` (PLAN.md, Dec 17) adds the neighbouring zones to each zone's model: the gap to them, and their temperature
change in the same step and the one before, weighted by shared wall length (read from the floor plan in the metadata).
Without it, a neighbour whose heat is switched off looks like an occupant leaving. `pulse_ar` measures a pulse against
that share of the previous error instead of the mean of the last three. `zone_noise` keeps a noise level per zone: it
widens that zone's likelihood in the hypotheses, and a zone whose level passed this limit today is not released by the
tracker (fairbanks_1 day 16: a few zones were 20 times noisier than the rest, and wrong releases there cost about 1% of the month).

params["tracker"] = {"mode": "gone" | "gone+never", "never_hour": 12.0, "warmup_rows": 288, "max_noise": 0.25}
"""
from __future__ import annotations

import numpy as np

from sbx.analytical.controller.hbd_regime import RegimeHBD
from sbx.analytical.controller.zone_heat import PERSON_W, ZoneHeat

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
