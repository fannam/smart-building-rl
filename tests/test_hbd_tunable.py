import os

import numpy as np
import pytest

from sbx import paths
from sbx.analytical.controller.hbd_tunable import BASE, DEFAULTS, PARAMS, TunableHBD


def test_defaults_mirror_the_notebook_constants():
    for k, s in PARAMS.items():
        assert s.low <= s.default <= s.high, k
        assert s.default == getattr(BASE, k), k
    assert set(DEFAULTS) == set(PARAMS)


def test_unknown_parameter_is_rejected():
    with pytest.raises(ValueError):
        TunableHBD({}, None, {"no_such_parameter": 1.0})


def test_tune_loads_the_policy_tables():
    from sbx.analytical.tune import decode, encode, load_policy

    cls, params, defaults = load_policy("sbx.analytical.controller.hbd_tunable:TunableHBD")
    assert cls is TunableHBD and params is PARAMS
    names = list(PARAMS)
    back = decode(encode(defaults, names, params), names, defaults, params)
    assert all(np.isclose(back[k], defaults[k]) for k in names)


def _first_shipped_scenario():
    shipped = sorted({d.parent for d in paths.TRAINING_SCENARIOS.glob("*/*/") if d.is_dir()})
    return sorted(shipped[0].iterdir())[0]


@pytest.mark.skipif(not os.environ.get("SBX_SLOW"), reason="set SBX_SLOW=1 (rolls out the simulator)")
def test_default_params_reproduce_notebook_actions():
    from sbx.env import load_env

    env, meta, spec = load_env(_first_shipped_scenario(), paths.KIT)
    obs, _ = env.reset()
    a, b = BASE(meta, spec), TunableHBD(meta, spec)
    for _ in range(288):
        x, y = a.get_action(obs), b.get_action(obs)
        assert all(np.array_equal(np.asarray(x[k]), np.asarray(y[k])) for k in x)
        obs, *_ = env.step(x)


@pytest.mark.skipif(not os.environ.get("SBX_SLOW"), reason="set SBX_SLOW=1 (rolls out the simulator)")
@pytest.mark.parametrize("corner", ["low", "high"])
def test_extreme_params_give_valid_actions(corner):
    from sbx.env import Sanitizer, load_env

    params = {k: (s.low if corner == "low" else s.high) for k, s in PARAMS.items()}
    env, meta, spec = load_env(_first_shipped_scenario(), paths.KIT)
    obs, _ = env.reset()
    pol, san = TunableHBD(meta, spec, params), Sanitizer(spec)
    for _ in range(288):
        action = pol.get_action(obs)
        assert np.all(np.isfinite(action["continuous_action"]))
        obs, *_ = env.step(san(action))
    assert sum(san.fixes.values()) == 0, san.fixes
