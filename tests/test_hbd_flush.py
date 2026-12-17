import json
import os

import numpy as np
import pytest

from sbx import paths
from sbx.analytical.controller.hbd_flush import FlushHBD
from sbx.analytical.controller.hbd_tracked import TrackedRegimeHBD

SLOW = pytest.mark.skipif(not os.environ.get("SBX_SLOW"), reason="set SBX_SLOW=1 (rolls out the simulator)")
PARAMS = paths.RESULTS / "m6_regime" / "params" / "flush_f3.json"


def _setup(pattern):
    from sbx.env import load_env

    env, meta, spec = load_env(paths.discover(paths.TRAINING_SCENARIOS, [pattern])[0], paths.KIT)
    obs, _ = env.reset()
    params = json.loads(PARAMS.read_text())["params"]
    return env, meta, spec, obs, params, {k: v for k, v in params.items() if k != "flush"}


@SLOW
def test_no_flush_before_a_working_day_is_seen_and_flush_after():
    """Equal to the parent until Monday night, then fan-only plans at full outside air."""
    env, meta, spec, obs, params, plain = _setup("building_train_8/denver_6")
    a, b = FlushHBD(meta, spec, params), TrackedRegimeHBD(meta, spec, plain)
    for k in range(700):
        x = a.get_action(obs)
        if a.fstats["night_steps"] == 0:
            y = b.get_action(obs)
            assert all(np.array_equal(x[n], y[n]) for n in x)
        elif a.phase == "night":
            assert a.applied[-1][2].sum() == 0.0            # no coil heat while flushing
        obs, *_ = env.step(x)
    assert a.fstats["night_steps"] > 0 and a.stats.get("guarded_steps", 0) == 0


@SLOW
def test_built_submission_matches_evaluated_controller(tmp_path):
    import importlib.util
    import sys

    from submission.analytical.build import build_inference

    env, meta, spec, obs, params, plain = _setup("building_train_8/denver_6")
    regime = {k: v for k, v in plain.items() if k != "tracker"}
    path = tmp_path / "inference_flush.py"
    path.write_text(build_inference(regime=regime, tracker=plain["tracker"], flush=params["flush"]))
    s = importlib.util.spec_from_file_location("inference_flush", path)
    mod = importlib.util.module_from_spec(s)
    sys.modules["inference_flush"] = mod
    s.loader.exec_module(mod)
    ours, built = FlushHBD(meta, spec, params), mod.SafePolicy(meta, spec)
    for _ in range(700):
        x, y = ours.get_action(obs), built.get_action(obs)
        assert all(np.allclose(x[k], y[k], atol=1e-6) for k in x)
        obs, *_ = env.step(y)
    assert built.fstats["night_steps"] > 0
    assert built.controller_errors == 0 and not any(built._sanitize.fixes.values())
