import json
import os

import numpy as np
import pytest

from sbx import paths
from sbx.analytical.controller.hbd_regime import RegimeHBD
from sbx.analytical.controller.hbd_tunable import TunableHBD
from sbx.policies import resolve

PARAM_FILES = sorted((paths.RESULTS / "m6_regime" / "params").glob("*.json"))


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError):
        RegimeHBD({}, None, {"warm": {}})
    with pytest.raises(ValueError):
        RegimeHBD({}, None, {"mild": {"no_such_parameter": 1.0}})


@pytest.mark.parametrize("path", PARAM_FILES, ids=lambda p: p.stem)
def test_param_files_resolve(path):
    """The shipped regime files load through the same path sbx.evaluate uses on Vertex."""
    resolve(f"sbx.analytical.controller.hbd_regime:RegimeHBD@{path}")
    cfg = json.loads(path.read_text())["params"]
    assert set(cfg) <= {"mild", "cold", "threshold_c", "tau_hours", "hysteresis_k", "tracker", "holiday", "flush"}


def _first_shipped_scenario():
    shipped = sorted({d.parent for d in paths.TRAINING_SCENARIOS.glob("*/*/") if d.is_dir()})
    return sorted(shipped[0].iterdir())[0]


def _same_actions(a, b, steps=288):
    from sbx.env import load_env
    env, meta, spec = load_env(_first_shipped_scenario(), paths.KIT)
    obs, _ = env.reset()
    pa, pb = a(meta, spec), b(meta, spec)
    for _ in range(steps):
        x, y = pa.get_action(obs), pb.get_action(obs)
        assert all(np.array_equal(np.asarray(x[k]), np.asarray(y[k])) for k in x)
        obs, *_ = env.step(x)
    return pa


@pytest.mark.skipif(not os.environ.get("SBX_SLOW"), reason="set SBX_SLOW=1 (rolls out the simulator)")
def test_identical_sets_reproduce_tunable_hbd():
    p = {"ELECTRIC_WEIGHT": 2.2, "ZONE_J_PER_M2K": 3900.0, "MASS_W_PER_M2K": 12.0}
    _same_actions(lambda m, s: RegimeHBD(m, s, {"mild": p, "cold": p}), lambda m, s: TunableHBD(m, s, p))


@pytest.mark.skipif(not os.environ.get("SBX_SLOW"), reason="set SBX_SLOW=1 (rolls out the simulator)")
@pytest.mark.parametrize("regime", ["mild", "cold"])
def test_a_regime_held_from_the_start_is_that_set(regime):
    """Threshold far above or below the weather: the policy is the chosen set from step one, switch path included."""
    p = {"ELECTRIC_WEIGHT": 2.2, "ZONE_J_PER_M2K": 3900.0, "MASS_W_PER_M2K": 12.0, "SETBACK_COLD": 14.0}
    cfg = {"mild": {} if regime == "cold" else p, "cold": p if regime == "cold" else {},
           "threshold_c": 100.0 if regime == "cold" else -100.0}
    pol = _same_actions(lambda m, s: RegimeHBD(m, s, cfg), lambda m, s: TunableHBD(m, s, p))
    assert pol.regime == regime


def test_mild_and_cold_variants_put_params_on_one_side():
    from sbx.analytical.controller.hbd_regime import _checked
    from sbx.analytical.controller.hbd_regime_tune import RegimeColdHBD, RegimeMildHBD, base_regime

    cfg, p = base_regime(), {"SETBACK_WARM": 7.0}
    for cls, side, other in ((RegimeMildHBD, "mild", "cold"), (RegimeColdHBD, "cold", "mild")):
        obj = object.__new__(cls)
        try:
            cls.__init__(obj, {}, None, p)
        except Exception:
            pass  # the base constructor fails on empty metadata, after the sets are configured
        assert obj.sets[side] == _checked(p, side) and obj.sets[other] == _checked(cfg[other], other)
        assert obj.threshold_k == 273.15 + float(cfg["threshold_c"])


def test_regime_cold_share_window():
    from sbx.scenarios import load_manifest, regime_cold_share, scenario_dir

    s = next((s for s in load_manifest()["scenarios"] if s["building"] == "building_1026"
              and s["weather"] == "fairbanks_1119"), None)
    if s is None or not scenario_dir(s).exists():
        pytest.skip("suite scenarios not generated")
    assert regime_cold_share(scenario_dir(s)) == 1.0  # RegimeHBD ran this week on its cold set throughout
    assert regime_cold_share(scenario_dir(s), threshold_c=-60.0) == 0.0
