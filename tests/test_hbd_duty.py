"""DutyHBD: when a handler alternates, and that each zone learns its overshoot from the last off step."""
import numpy as np
import pytest

from sbx.analytical.controller.hbd_duty import DutyHBD
from sbx.analytical.controller.hbd_warmup import WarmupHBD


@pytest.fixture
def step(monkeypatch):
    calls = []

    def dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        calls.append((low.copy(), high.copy(), engaged))
        n = len(group)
        return {"run": int(engaged), "conductance": np.full(n, 100.0), "supply": np.full(n, 285.0), "coil": np.zeros(n)}

    monkeypatch.setattr(WarmupHBD, "_dispatch", dispatch)
    p = object.__new__(DutyHBD)
    p.duty, p.nz, p.day_on = dict(DutyHBD.DUTY), 4, True
    p.over_low, p.over_high, p.steady_w = np.zeros(4), np.zeros(4), np.zeros(4)
    p.phase_of, p.dstats = {}, {"on": 0, "off": 0}

    def run(temp, gone=(False, True, True, True), engaged=True):
        p.released = np.array(gone)
        p._dispatch(np.arange(4), np.full(4, temp), np.full(4, 294.0), np.full(4, 297.0), 0, 0, 300.0, 330.0, 1.0, engaged)
        return calls[-1]

    return p, run


def test_alternates_only_once_enough_zones_are_released(step):
    p, run = step
    assert [run(297.0, (False, False, False, True))[2] for _ in range(3)] == [True] * 3
    assert [run(297.0)[2] for _ in range(4)] == [True, False, True, False]
    p.day_on = False
    assert [run(297.0)[2] for _ in range(2)] == [True] * 2
    p.day_on = True
    assert [run(297.0, (True,) * 4)[2] for _ in range(2)] == [True] * 2      # nobody left: HBD's own logic
    assert run(297.0, engaged=False)[2] is False


def test_overshoot_starts_from_the_load_and_is_learned(step):
    p, run = step
    run(297.0, (False,) * 4)                                                  # steady: -1.2 kW a zone
    low, high, _ = run(297.0)
    assert high[0] == pytest.approx(297.0 - 0.6) and (high[1:] == 297.0).all() and low[0] == 294.0
    run(296.4)                                                                # off
    assert run(297.2)[1][0] == pytest.approx(297.0 - 0.6 - 0.7 * 0.2)          # 0.2 K past the limit: deeper
    run(296.4)
    assert run(296.8)[1][0] == pytest.approx(297.0 - 0.74 + 0.7 * 0.2)         # 0.2 K left over: shallower


def test_no_attribute_of_the_controllers_below_is_overwritten():
    """`self.heat` once replaced the tracker's heat model, which silently stopped every release."""
    import inspect
    import re
    names = set(re.findall(r"self\.(\w+)\b[^=\n]*=[^=]", inspect.getsource(DutyHBD)))
    below = "".join(inspect.getsource(c) for c in DutyHBD.__mro__[1:-1])
    assert {"steady_w", "phase_of", "duty"} <= names
    assert not {n for n in names if re.search(rf"self\.{n}\b", below)}
