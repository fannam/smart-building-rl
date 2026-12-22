"""The daily bandit starts as p23 exactly, keeps the controller's state clean, and its learner finds a known rule."""
import json
import os

import numpy as np
import pytest

from sbx import paths
from sbx.rl import daily

SLOW = pytest.mark.skipif(not os.environ.get("SBX_SLOW"), reason="set SBX_SLOW=1 (rolls out the simulator)")


def _params():
    return json.loads(daily.P23.read_text())["params"]


def _env(pattern):
    from sbx.env import load_env
    return load_env(paths.discover(paths.TRAINING_SCENARIOS, [pattern])[0], paths.KIT)


def _days(rule, n=240, seed=0):
    """Days on 12 buildings where arm 1 gains 3% if `rule` holds and loses 3% otherwise; arm 2 always loses 1%."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 20))
    base = rng.uniform(0.5, 2.0, n)
    good = rule(X, rng)
    return X, np.stack([base, base * np.where(good, 0.97, 1.03), base * 1.01], axis=1), np.repeat(np.arange(12), n // 12)


def test_learner_finds_a_rule_on_unseen_buildings():
    r = daily.cross_validate(*_days(lambda X, rng: X[:, 3] > 0), arms=[(0, 0, 1), (0, 0, -1)])
    assert r["learned"] > 1.0 > abs(r["fixed"]) and r["oracle"] >= r["learned"]


def test_learner_reports_no_gain_on_noise():
    gains = [daily.cross_validate(*_days(lambda X, rng: rng.random(len(X)) > 0.5, seed=s), arms=[(0, 0, 1), (0, 0, -1)])["learned"]
             for s in range(8)]
    assert np.mean(gains) < 0.25      # the ceiling is about 1.5% here: a leak in the split would show up as a gain


def test_policy_takes_the_predicted_best_arm_or_stays_on_p23():
    X, L, _ = _days(lambda X, rng: X[:, 3] > 0)
    m = json.loads(json.dumps(daily.fit(X, 100.0 * (1.0 - L[:, 1:] / L[:, :1]), L[:, 0], [(0, 0, 1), (0, 0, -1)])))
    pol = daily.DailyResidual.__new__(daily.DailyResidual)
    pol.daily = {"model": m}
    x = np.zeros(20)
    x[3] = 2.0
    assert tuple(pol._choose(x)) == (0, 0, 1) and tuple(pol._choose(-x)) == (0.0, 0.0, 0.0)


@SLOW
@pytest.mark.parametrize("pattern", ["building_train_1/fairbanks_*", "building_train_7/phoenix_*"])
def test_zero_arm_is_p23(pattern):
    from sbx.analytical.controller.hbd_warmup import WarmupHBD

    env, meta, spec = _env(pattern)
    obs, _ = env.reset()
    base, ours = WarmupHBD(meta, spec, _params()), daily.DailyResidual(meta, spec, _params())
    zero = daily.DailyResidual(meta, spec, _params())
    for _ in range(420):                       # past Monday's warm-up and its lead update
        zero.rl_action = (np.zeros((zero.nz, 2)), np.zeros(3))      # through the residual path, not around it
        x, y, z = base.get_action(obs), ours.get_action(obs), zero.get_action(obs)
        for k in x:
            assert np.array_equal(x[k], y[k]) and np.array_equal(x[k], z[k])
        obs, *_ = env.step(x)
    assert len(ours.decisions) == 1 and ours.lead_scale == base.lead_scale


@SLOW
def test_lead_arm_moves_the_deep_cold_warmup_and_restores_state():
    env, meta, spec = _env("building_train_1/fairbanks_*")
    obs, _ = env.reset()
    pols = {f: daily.DailyResidual(meta, spec, {**_params(), "daily": {"arm": [0, 0, f]}}) for f in (-1.0, 0.0, 1.0)}
    before = {f: (p.LEAD_MIN_HOURS, p.LEAD_MAX_HOURS, dict(p.wu)) for f, p in pols.items()}
    first = {}
    for i in range(288):                       # up to Monday's start, all three on the base controller's building
        for p in pols.values():
            p.deep_gap = 20.0                  # as after a deep-cold weekend: WarmupHBD asks for 0.6 h/K x 8 K = 4.8 h
        acts = {f: p.get_action(obs) for f, p in pols.items()}
        for f, p in pols.items():
            if p.last_engaged:
                first.setdefault(f, i)
            assert (p.LEAD_MIN_HOURS, p.LEAD_MAX_HOURS, p.wu) == before[f]
        obs, *_ = env.step(acts[0.0])
    for f, lead in ((-1.0, 2.4), (0.0, 4.8), (1.0, 9.6)):
        assert 0.0 <= lead - (288 - first[f]) / 12.0 < 1.0 / 12.0      # the first step inside the lead
    assert all(p.stats.get("guarded_steps", 0) == 0 for p in pols.values())
