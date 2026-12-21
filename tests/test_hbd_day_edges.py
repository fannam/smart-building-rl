"""WarmupHBD options from Dec 18: the comfort day's last step left alone (`eos`), a morning lead per air handler
(`ahu_lead`), and the lead's shrink after an early morning (`shrink`)."""
import numpy as np
import pytest

from sbx.analytical.controller.hbd_flush import FlushHBD
from sbx.analytical.controller.hbd_warmup import LEADS, WarmupHBD


def bare(**cfg):
    p = object.__new__(WarmupHBD)
    p.wu = {**WarmupHBD.WARMUP, **cfg}
    p.comfort, p.nz, p.now_col, p.outside_col, p.obs_norm = (294.0, 297.0), 4, 0, [1], {}
    p.deep_gap, p.night_gap, p.night_out = 0.0, 0.0, np.inf
    p.morning_checked, p.lead_scale = True, 1.0
    p.day_start, p.day_end = 6.0, 19.0
    p.SETBACK_COLD, p.SETBACK_WARM = 5.0, 5.0
    p.BASE_MARGIN, p.MARGIN_SIGMA, p.MAX_MARGIN, p.noise = 0.0, 0.0, 0.0, np.zeros(4)
    p.LEAD_BASE_HOURS, p.LEAD_HOURS_PER_K, p.LEAD_MIN_HOURS, p.LEAD_MAX_HOURS = 0.0, 1.0, 0.0, 10.0
    p.members = [np.array([0, 1]), np.array([2, 3])]
    return p


@pytest.fixture
def base(monkeypatch):
    calls = []

    def targets(self, obs, est, hour, day):
        calls.append(hour)
        return np.full(4, 294.0), np.full(4, 297.0), bool(obs[0] > 0.5), True

    monkeypatch.setattr(FlushHBD, "_targets", targets)
    return calls


def test_last_step_is_left_alone(base):
    p = bare(eos=1)
    low, high, now, engaged = p._targets(np.array([1.0, 280.0]), np.full(4, 295.0), 18 + 11 / 12, 1)
    assert now and not engaged and base == [18 + 11 / 12] and (low == 289.0).all() and (high == 302.0).all()
    assert p._targets(np.array([1.0, 280.0]), np.full(4, 295.0), 18 + 10 / 12, 1)[3]
    assert bare()._targets(np.array([1.0, 280.0]), np.full(4, 295.0), 18 + 11 / 12, 1)[3]    # off by default
    assert all(getattr(p, k) == getattr(bare(), k) for k in LEADS)


def test_each_handler_starts_by_its_own_worst_zone(base, monkeypatch):
    monkeypatch.setattr(WarmupHBD, "_hours_to_start", lambda self, hour, day: 2.0)
    est = np.array([291.0, 293.0, 293.5, 293.5])          # handler 0 is 3 K short (lead 3 h), handler 1 0.5 K (0.5 h)
    p = bare(ahu_lead=True)
    low, high, now, engaged = p._targets(np.array([0.0, 280.0]), est, 4.0, 1)
    assert engaged and (low[2:] == 289.0).all() and (low[:2] > 289.0).all()
    assert (bare()._targets(np.array([0.0, 280.0]), est, 4.0, 1)[0] > 289.0).all()   # off: all start together
    p = bare(ahu_lead=True, ahu_lead_out=-20.0)
    p.outside_ema = 273.15                                 # warmer than the limit: building lead
    assert (p._targets(np.array([0.0, 280.0]), est, 4.0, 1)[0] > 289.0).all()


def test_shrink_after_an_early_morning(monkeypatch):
    def targets(self, obs, est, hour, day):
        self.morning_checked, self.lead_scale = True, self.lead_scale * 0.96
        return est, est, True, True

    monkeypatch.setattr(FlushHBD, "_targets", targets)
    p = bare(shrink=0.92)
    p.morning_checked, p.lead_scale = False, 2.0
    p._targets(np.array([1.0, 280.0]), np.full(4, 295.0), 6.0, 1)
    assert p.lead_scale == pytest.approx(1.84)
