"""The RL residual starts as p12 exactly, and any residual still gives valid actions."""
import json
import os

import numpy as np
import pytest

from sbx import paths

P12 = paths.RESULTS / "m6_regime" / "params" / "tracked_mht5_m10.json"
SLOW = pytest.mark.skipif(not os.environ.get("SBX_SLOW"), reason="set SBX_SLOW=1 (rolls out the simulator)")


def _params():
    return json.loads(P12.read_text())["params"]


def _scenario(pattern):
    return paths.discover(paths.TRAINING_SCENARIOS, [pattern])[0]


def _env(pattern):
    from sbx.env import load_env
    return load_env(_scenario(pattern), paths.KIT)


@SLOW
@pytest.mark.parametrize("pattern", ["building_train_1/fairbanks_*", "building_train_7/phoenix_*"])
def test_zero_residual_is_p12(pattern):
    """Zero action (and no action) reproduce TrackedRegimeHBD bit-exactly through a warm-up and the regime path."""
    from sbx.analytical.controller.hbd_tracked import TrackedRegimeHBD
    from sbx.rl.residual import ResidualHBD

    env, meta, spec = _env(pattern)
    obs, _ = env.reset()
    base, zero, none = TrackedRegimeHBD(meta, spec, _params()), ResidualHBD(meta, spec, _params()), ResidualHBD(meta, spec, _params())
    for _ in range(600):
        zf, gf = zero.features(obs)
        assert zf.shape == (zero.nz, 12) and gf.shape == (20,) and np.isfinite(zf).all() and np.isfinite(gf).all()
        zero.rl_action = (np.zeros((zero.nz, 2)), np.zeros(3))
        x, y, z = base.get_action(obs), zero.get_action(obs), none.get_action(obs)
        for k in x:
            assert np.array_equal(x[k], y[k]) and np.array_equal(x[k], z[k])
        obs, *_ = env.step(x)
    assert zero.COMFORT_W_PER_K == base.COMFORT_W_PER_K and zero.HOT_WATER_IDLE == base.HOT_WATER_IDLE


@SLOW
def test_fresh_network_policy_is_p12(tmp_path):
    from sbx.analytical.controller.hbd_tracked import TrackedRegimeHBD
    from sbx.rl.nets import ResidualNet, save
    from sbx.rl.policy import RLPolicy

    ck = tmp_path / "fresh.pt"
    save(ck, ResidualNet(), {"base_params": _params()})
    env, meta, spec = _env("building_train_1/fairbanks_*")
    obs, _ = env.reset()
    base, rl = TrackedRegimeHBD(meta, spec, _params()), RLPolicy(meta, spec, {"checkpoint": str(ck)})
    for _ in range(300):
        x, y = base.get_action(obs), rl.get_action(obs)
        for k in x:
            assert np.array_equal(x[k], y[k])
        obs, *_ = env.step(x)


@SLOW
def test_extreme_residuals_give_valid_actions_and_restore_constants():
    from sbx.env import Sanitizer
    from sbx.rl.residual import ResidualHBD

    env, meta, spec = _env("building_train_1/fairbanks_*")
    obs, _ = env.reset()
    pol = ResidualHBD(meta, spec, _params())
    san = Sanitizer(spec)
    rng = np.random.default_rng(0)
    for _ in range(400):
        before = (pol.COMFORT_W_PER_K, pol.HOT_WATER_ACTIVE, pol.regime)
        pol.rl_action = (rng.choice([-3.0, 3.0], size=(pol.nz, 2)), rng.choice([-3.0, 3.0], size=3))
        act = pol.get_action(obs)
        assert san(act) is not None
        after = (pol.COMFORT_W_PER_K, pol.HOT_WATER_ACTIVE, pol.regime)
        if before[2] == after[2]:
            assert before[:2] == after[:2]  # the step's offsets never leak into the stored constants
        obs, *_ = env.step(act)
    assert sum(san.fixes.values()) == 0
    assert pol.stats.get("guarded_steps", 0) == 0
