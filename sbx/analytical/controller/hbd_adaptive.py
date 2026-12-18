"""Plant constants checked online, on top of WarmupHBD (PLAN.md, Dec 16).

HBD hard-codes the kit's plant. The kit's generator fixes these values, so this is insurance, not a score gain: with
the kit's constants the policy is WarmupHBD bit for bit (tests/test_hbd_adaptive.py).

- Reheat water constant (no sensor). Each candidate scale gives another coil heat for every zone. One least-squares zone
  model per candidate (the tracker's own features, only the coil term replaced) predicts the next temperatures; the
  candidate with the smallest pooled error while the coils run is the plant's. Old errors fade: a wrong constant keeps
  predicting badly, while the models' start-up noise does not (counting it all misfired on 7 normal test scenarios,
  up to -20.7%). The built-in value is replaced only if the best candidate's error is below `ratio` x that of the value
  in use, after `min_steps` real heating steps. On 41 normal plants that ratio never fell below 0.81; on 9 modified ones
  it passes 0.5 within three working days (results/m62_rule.py). Once the plant is known not to be the kit's,
  `ratio_again` lets a first pick be refined.
- Recirculation cap: the observation reports the clipped command, so a clipped command shows the cap.
- Box airflow: the observation lists it; the zone heat replica now uses it too.
"""
from __future__ import annotations

import numpy as np

from sbx.analytical.controller.hbd_tracked import LAGS, Q_SCALE
from sbx.analytical.controller.hbd_warmup import WarmupHBD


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
