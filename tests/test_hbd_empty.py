"""EmptyDayHBD: a small building waits longer before the day is called empty; `usual` 0 changes nothing."""
import numpy as np

from sbx.analytical.controller.hbd_empty import EmptyDayHBD
from sbx.analytical.controller.hbd_warmup import WarmupHBD


def bare(**cfg):
    p = object.__new__(EmptyDayHBD)
    p.em = {**EmptyDayHBD.EMPTY, **cfg}
    p.now_col, p.count_col, p.day_start, p.day_end, p.EMPTY_CONFIRM_HOURS = 0, 1, 6.0, 19.0, 0.25
    p.today, p.mornings = {}, []
    return p


def decided(p, day):
    """Step at which an empty building would be set back; the day is then closed."""
    waits = [p._empty_wait(np.array([1.0, n]), 6.0 + k / 12.0) for k, n in enumerate(day)]
    p._empty_wait(np.array([0.0, 0.0]), 20.0)
    return next(k for k, w in enumerate(waits) if k / 12.0 >= w)


NOBODY = [0] * 26


def test_waits_until_people_would_usually_be_in():
    p = bare(usual=4.0)
    assert decided(p, NOBODY) == 6 and not p.mornings                 # nothing learned yet: half an hour
    decided(p, [k // 2 for k in range(26)])                           # a small building: 4 people at 06:40
    assert decided(p, NOBODY) == 8 and decided(p, NOBODY) == 8        # and an empty day teaches nothing
    p = bare(usual=4.0)
    decided(p, [4 * k for k in range(26)])
    assert decided(p, NOBODY) == 3                                    # a large building still needs 15 minutes only


def test_constant_is_restored_and_zero_changes_nothing(monkeypatch):
    seen = []
    monkeypatch.setattr(WarmupHBD, "_targets", lambda self, *a: seen.append(self.EMPTY_CONFIRM_HOURS))
    for usual in (0.0, 4.0):
        p = bare(usual=usual)
        p._targets(np.array([1.0, 0.0]), None, 6.1, 0)
        assert p.EMPTY_CONFIRM_HOURS == 0.25
    assert seen == [0.25, 0.5]
