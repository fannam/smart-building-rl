"""Constants of the mild set that follow the outdoor average, on top of WarmupHBD (p23): experiment of Dec 25 (PLAN.md).

RegimeHBD switches between a `mild` and a deep-cold set. The mild set covers both a Phoenix summer and an Atlanta winter, and the best
thermal-mass constants of the observer differ between them (results/m116_mild.py). Here some constants of the mild set are replaced
while the 24 h average of the outside air is in a band where nights cool the building (`warm`), and others move gradually from
their cold-weather to their mild-weather value as it rises, like the outdoor reset of a boiler (`reset`).

params["warm"] = {"above_c": 16.0,        # C, 24 h average; None: exactly WarmupHBD
                  "below_c": None,        # C, upper end of the band; None: no upper end
                  "hysteresis_k": 4.0,    # on above above_c + 2, off below above_c - 2
                  "set": {...}}           # constants that differ from the mild set
params["reset"] = {"from_c": None, "to_c": 9.0, "set": {...}}   # mild set at from_c and colder, `set` at to_c and warmer; None: off
"""
from __future__ import annotations

from sbx.analytical.controller.hbd_tunable import PARAMS
from sbx.analytical.controller.hbd_warmup import WarmupHBD


class SeasonHBD(WarmupHBD):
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
