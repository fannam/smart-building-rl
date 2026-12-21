"""Shorter lead on easy mornings (WarmupHBD `easy*`): which mornings count, and that a ramp under way keeps its lead."""
import numpy as np
import pytest

from sbx.analytical.controller.hbd_flush import FlushHBD
from sbx.analytical.controller.hbd_warmup import LEADS, WarmupHBD


@pytest.fixture
def leads(monkeypatch):
    """Run (gap K, outside C) steps of one closed night and return the lead each step saw, as a share of the usual one."""
    monkeypatch.setattr(FlushHBD, "_targets", lambda self, obs, est, hour, day: (est, est, self.LEAD_MIN_HOURS, False))

    def run(steps, **cfg):
        p = object.__new__(WarmupHBD)
        p.wu = {**WarmupHBD.WARMUP, "easy": 0.5, "easy_out": 0.0, "easy_hold": True, **cfg}
        p.comfort, p.nz, p.now_col, p.outside_col, p.obs_norm = (294.0, 297.0), 3, 0, [1], {}
        p.deep_gap, p.night_gap, p.night_out = 0.0, 0.0, np.inf
        p.morning_checked, p.lead_scale = True, 1.0
        for k in LEADS:
            setattr(p, k, 1.0)
        out = [p._targets(np.array([0.0, o + 273.15]), np.full(3, 294.0 - g), 4.0, 1)[2] for g, o in steps]
        assert all(getattr(p, k) == 1.0 for k in LEADS)
        return out

    return run


def test_easy_mornings_only(leads):
    assert leads([(3.0, 5.0)]) == [0.5]
    assert leads([(3.0, -2.0)]) == [1.0]                        # too cold outside
    assert leads([(6.0, 5.0)]) == [1.0]                         # too far from comfort
    assert leads([(3.0, 5.0)], easy=1.0) == [1.0]


def test_a_ramp_under_way_keeps_its_lead(leads):
    ramp = [(7.0, 5.0), (5.5, 5.0), (4.5, 5.0), (2.0, 5.0)]
    assert leads(ramp) == [1.0] * 4
    assert leads(ramp, easy_hold=False) == [1.0, 1.0, 0.5, 0.5]  # the flaw this guards against
