"""Neighbour terms of the zone tracker: shared walls from the floor plan, and their starting values."""
import numpy as np

from sbx.analytical.controller.hbd_tracked import WALL_PRIOR, WALL_PRIOR_P, TrackedRegimeHBD


def _tracker(zones):
    t = object.__new__(TrackedRegimeHBD)
    t.zones, t.nz = zones, len(zones)
    return t


def _plan():
    # Three rooms: 1 and 2 side by side, 3 below both with a wall twice as long to room 1 as to room 2.
    m = np.ones((10, 14), dtype=int)
    m[1:4, 1:9] = 0
    m[1:4, 10:13] = 0
    m[5:9, 1:13] = 0
    return m


def test_shared_walls_rows_sum_to_one_and_follow_wall_length():
    w = _tracker(["VAV_1", "VAV_2", "VAV_3"])._shared_walls(_plan())
    assert np.allclose(w.sum(1), 1.0) and np.allclose(np.diag(w), 0.0)
    assert np.isclose(w[0, 1], 3 / 11) and np.isclose(w[0, 2], 8 / 11)
    assert np.isclose(w[2, 0], 8 / 11) and np.isclose(w[2, 1], 3 / 11)


def test_shared_walls_follow_the_zone_order():
    a = _tracker(["VAV_1", "VAV_2", "VAV_3"])._shared_walls(_plan())
    b = _tracker(["VAV_3", "VAV_1", "VAV_2"])._shared_walls(_plan())
    assert np.allclose(b, a[np.ix_([2, 0, 1], [2, 0, 1])])


def test_a_plan_that_does_not_fit_turns_the_terms_off():
    assert _tracker(["VAV_1", "VAV_2"])._shared_walls(_plan()) is None
    assert _tracker(["VAV_1"])._shared_walls(None) is None


def test_prior_fills_only_the_last_three_terms():
    t = _tracker(["VAV_1", "VAV_2"])
    t.dim, t.wall = 16, np.eye(2)
    theta, cov = np.zeros((4, 2, 16)), np.broadcast_to(np.eye(16) * 1e3, (4, 2, 16, 16)).copy()
    t._wall_prior(theta, cov)
    assert np.allclose(theta[..., -3:], WALL_PRIOR) and not theta[..., :-3].any()
    assert np.allclose(cov[3, 1].diagonal()[-3:], WALL_PRIOR_P) and np.allclose(cov[3, 1].diagonal()[:-3], 1e3)
    t.wall, theta = None, np.zeros((2, 16))
    t._wall_prior(theta, cov)
    assert not theta.any()


def test_typical_start_fills_only_the_model_terms():
    from sbx.analytical.controller.hbd_tracked import LAGS
    t = _tracker(["VAV_1", "VAV_2"])
    t.dim, t.gain, t.tracker_cfg = 16, np.array([1e-4, 2e-4]), {"heat_prior": 1000.0}
    theta, cov = np.zeros((2, 16)), np.repeat(np.eye(16)[None] * 1e3, 2, axis=0)
    cov[:, 0, 0] = 7.0
    t._heat_prior(theta, cov)
    assert np.allclose(theta[:, 0], [0.05, 0.1]) and np.allclose(theta[:, 1], [-0.05, -0.1]) and not theta[:, 2].any()
    assert np.allclose(theta[:, LAGS:LAGS + 2], [0.5, -0.5]) and not theta[:, -3:].any()
    assert np.allclose(cov[:, 0, 0], 1000.0)
    t.tracker_cfg, theta = {"heat_prior": None}, np.zeros((2, 16))
    t._heat_prior(theta, cov)
    assert not theta.any()
