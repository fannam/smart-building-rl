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


def _built_module(tmp_path, scale):
    """The built submission for a random (non-zero) network, plus that network."""
    import importlib.util
    import sys

    import torch

    from sbx.rl.nets import ResidualNet, save
    from submission.rl.build import build_inference

    torch.manual_seed(0)
    net = ResidualNet()
    for head in (net.zone_head, net.glob_head):
        torch.nn.init.normal_(head[4].weight, std=scale)
    ck, path = tmp_path / "net.pt", tmp_path / "inference_rl.py"
    save(ck, net, {"base_params": _params()})
    path.write_text(build_inference(ck))
    spec = importlib.util.spec_from_file_location("inference_rl", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["inference_rl"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop("inference_rl", None)
    return mod, net, ck


def test_built_network_matches_torch(tmp_path):
    import torch

    mod, net, _ = _built_module(tmp_path, 0.1)
    rng = np.random.default_rng(0)
    for nz in (1, 30, 85):
        zf, gf = rng.normal(size=(nz, 12)).astype(np.float32), rng.normal(size=20).astype(np.float32)
        with torch.no_grad():
            zm, gm, _ = net(torch.from_numpy(zf)[None], torch.from_numpy(gf)[None])
        z, g = mod.ResidualNetNumpy(mod.WEIGHTS_B64)(zf, gf)
        assert np.abs(zm).max() > 1e-3
        np.testing.assert_allclose(z, zm[0].numpy(), atol=1e-5)
        np.testing.assert_allclose(g, gm[0].numpy(), atol=1e-5)


@SLOW
def test_built_submission_matches_rl_policy(tmp_path):
    from sbx.rl.policy import RLPolicy

    mod, _, ck = _built_module(tmp_path, 0.1)
    env, meta, spec = _env("building_train_1/fairbanks_*")
    obs, _ = env.reset()
    ours, built = RLPolicy(meta, spec, {"checkpoint": str(ck)}), mod.SafePolicy(meta, spec)
    for _ in range(600):
        x, y = ours.get_action(obs), built.get_action(obs)
        for k in x:
            np.testing.assert_allclose(y[k], x[k], atol=1e-3)
        obs, *_ = env.step(y)
    assert built.controller_errors == built.network_errors == 0 and not any(built._sanitize.fixes.values())
