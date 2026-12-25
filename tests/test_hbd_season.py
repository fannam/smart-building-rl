"""SeasonHBD: warm-weather constants switch on the 24 h average, with hysteresis, and never touch the deep-cold set."""
import json
import os

import numpy as np
import pytest

from sbx import paths
from sbx.analytical.controller.hbd_season import SeasonHBD
from sbx.analytical.controller.hbd_warmup import WarmupHBD

SLOW = pytest.mark.skipif(not os.environ.get("SBX_SLOW"), reason="set SBX_SLOW=1 (rolls out the simulator)")
P23 = paths.RESULTS / "m105_cold" / "params" / "obsH.json"


def bare(monkeypatch, reset={}, **warm):
    monkeypatch.setattr(WarmupHBD, "_decide", lambda self, obs: None)
    p = object.__new__(SeasonHBD)
    p.slide = {**SeasonHBD.RESET, **reset}
    p.season = {**SeasonHBD.WARM, "above_c": 16.0, "set": {"MASS_W_PER_M2K": 5.0}, **warm}
    p.sets = {"mild": {"MASS_W_PER_M2K": 11.0}, "cold": {"MASS_W_PER_M2K": 8.5}}
    p.regime, p.warm, p.area, p.regime_steps = "mild", False, np.array([10.0, 20.0]), {"mild": 500, "cold": 0}
    p._set_constants(p.sets["mild"])
    p.coupling = p.MASS_W_PER_M2K * p.area
    return p


def at(p, celsius):
    p.outside_ema = 273.15 + celsius
    p._decide(None)
    return p.warm, p.MASS_W_PER_M2K, p.coupling[0]


def test_switches_with_hysteresis(monkeypatch):
    p = bare(monkeypatch)
    assert at(p, 17.0) == (False, 11.0, 110.0)
    assert at(p, 18.5) == (True, 5.0, 50.0)
    assert at(p, 15.0) == (True, 5.0, 50.0)
    assert at(p, 13.5) == (False, 11.0, 110.0)


def test_first_average_decides_without_hysteresis(monkeypatch):
    p = bare(monkeypatch)
    p.regime_steps = {"mild": 1, "cold": 0}
    assert at(p, 16.5)[0]


def test_deep_cold_set_is_left_alone(monkeypatch):
    p = bare(monkeypatch)
    p.regime = "cold"
    p._set_constants(p.sets["cold"])
    assert at(p, 30.0)[:2] == (False, 8.5)


def test_band_has_an_upper_end(monkeypatch):
    p = bare(monkeypatch, below_c=26.0, hysteresis_k=2.0)
    assert at(p, 20.0)[0] and at(p, 26.5)[0]
    assert at(p, 27.5) == (False, 11.0, 110.0)
    assert not at(p, 25.5)[0] and at(p, 24.5)[0]


def test_reset_moves_gradually(monkeypatch):
    p = bare(monkeypatch, reset={"from_c": 5.0, "to_c": 9.0, "set": {"HOT_WATER_ACTIVE": 312.0}}, above_c=None)
    p.sets["mild"]["HOT_WATER_ACTIVE"] = 320.0
    seen = []
    for c in (-3.0, 5.0, 7.0, 9.0, 30.0, 4.0):
        at(p, c)
        seen.append(p.HOT_WATER_ACTIVE)
    assert seen == [320.0, 320.0, 316.0, 312.0, 312.0, 320.0]
    p.regime = "cold"
    p.HOT_WATER_ACTIVE = 325.0
    at(p, 20.0)
    assert p.HOT_WATER_ACTIVE == 325.0


def test_unknown_constants_are_refused():
    for name in ("NOPE", "ZONE_J_PER_M2K"):
        with pytest.raises(ValueError):
            SeasonHBD(None, None, {"warm": {"set": {name: 1.0}}})


@SLOW
def test_without_a_warm_set_it_is_p23():
    from sbx.env import load_env

    env, meta, spec = load_env(paths.discover(paths.TRAINING_SCENARIOS, ["building_train_7/phoenix_*"])[0], paths.KIT)
    obs, _ = env.reset()
    params = json.loads(P23.read_text())["params"]
    a, b = WarmupHBD(meta, spec, params), SeasonHBD(meta, spec, params)
    for _ in range(420):
        x, y = a.get_action(obs), b.get_action(obs)
        for k in x:
            assert np.array_equal(x[k], y[k])
        obs, *_ = env.step(x)
