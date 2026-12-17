import numpy as np
from gymnasium.spaces import Box

from submission.analytical import build

SPEC = {
    "continuous_action": Box(-1.0, 1.0, (4,), np.float32),
    "discrete_action": Box(0, 1, (2,), np.int32),
}


def _safe_policy_class(controller_src: str):
    """Exec the submission wrapper around a stand-in controller, the way inference.py is assembled."""
    ns: dict = {}
    code = ("import numpy as np\n" + controller_src
            + build.WRAPPER.format(sanitizer=build.inspect.getsource(build.sbx_env.Sanitizer).rstrip(),
                                   controller="Controller"))
    exec(compile(code, "<inference>", "exec"), ns)
    return ns["SafePolicy"]


CONTROLLER = '''
class Controller:
    def __init__(self, meta, spec):
        self.calls = 0
    def get_action(self, obs):
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("boom")
        if self.calls == 3:
            return {"continuous_action": [np.nan, 5.0, -5.0, 0.1], "discrete_action": [0.7, 3]}
        return {"continuous_action": np.full(4, 0.25), "discrete_action": [1, 0]}
'''


def test_safe_policy_falls_back_and_sanitizes():
    p = _safe_policy_class(CONTROLLER)({}, SPEC)
    a1 = p.get_action(None)
    a2 = p.get_action(None)  # controller raises -> repeat the last valid action
    a3 = p.get_action(None)  # garbage -> sanitized
    assert np.array_equal(a2["continuous_action"], a1["continuous_action"])
    assert p.controller_errors == 1
    assert np.all(np.isfinite(a3["continuous_action"])) and np.all(np.abs(a3["continuous_action"]) <= 1)
    assert a3["discrete_action"].tolist() == [1, 1] and a3["discrete_action"].dtype == np.int32


def test_safe_policy_first_step_error_gives_neutral_action():
    src = "class Controller:\n    def __init__(self, m, s): pass\n    def get_action(self, obs): raise ValueError\n"
    a = _safe_policy_class(src)({}, SPEC).get_action(None)
    assert np.allclose(a["continuous_action"], 0.0) and a["discrete_action"].tolist() == [0, 0]


def test_built_inference_is_current():
    """submission/analytical/inference.py must be regenerated after changing the controller or the sanitizer."""
    import ast
    import json
    import re

    text = (build.HERE / "inference.py").read_text()
    # A tuned build embeds its parameters; rebuild with the same ones.
    r = re.search(r"^REGIME_PARAMS = (\{.*?^\})", text, re.S | re.M)
    if r:
        # Tracker and flush builds embed their own settings too.
        extra = {}
        for name in ("TRACKER", "FLUSH", "WARMUP"):
            m = re.search(rf"^{name} = (\{{.*\}})$", text, re.M)
            if m:
                extra[name.lower()] = ast.literal_eval(m.group(1))
        holiday = "class HolidayTrackedHBD" in text
        assert text == build.build_inference(regime=json.loads(r.group(1)), holiday=holiday,
                                            adapt="class AdaptiveHBD" in text, **extra)
        return
    m = re.search(r"^TUNED_PARAMS = (\{.*?^\})", text, re.S | re.M)
    hbd = f"class {build.HBD_CLASS}" in text
    assert text == build.build_inference(json.loads(m.group(1)) if m else None, hbd)


def test_tuned_inference_matches_tunable_policy(tmp_path):
    """The inlined TunablePolicy + TUNED_PARAMS must be the same controller as sbx.analytical.controller.tunable."""
    import importlib.util

    params = {"early_lead_hours": 1.5, "MIN_PRESSURE": 300.0, "standby_minimum": 280.0}
    path = tmp_path / "inference_tuned.py"
    path.write_text(build.build_inference(params))
    spec = importlib.util.spec_from_file_location("inference_tuned", path)
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod  # dataclasses look their module up here
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    from sbx.analytical.controller import tunable
    assert mod.TUNED_PARAMS == params
    assert set(mod.PARAMS) == set(tunable.PARAMS) and mod.TunablePolicy.__mro__[1].__name__ == tunable.BASE.__name__
    assert issubclass(mod.SafePolicy, mod.TunedPolicy)


def _load_module(path, name):
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look their module up here
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


def test_hbd_inference_sets_the_same_constants_as_tunable_hbd(tmp_path):
    """The inlined TunedPolicy must configure HeatBalanceDispatchPolicy exactly as TunableHBD does."""
    from sbx.analytical.controller.hbd_tunable import DEFAULTS, PARAMS, TunableHBD

    params = {k: (s.low + s.high) / 2 for k, s in PARAMS.items()}
    params["SETBACK_COLD"] = DEFAULTS["SETBACK_COLD"]  # an unchanged value stays a class attribute
    path = tmp_path / "inference_hbd.py"
    path.write_text(build.build_inference(params, hbd=True))
    mod = _load_module(path, "inference_hbd")
    assert mod.TUNED_PARAMS == params and issubclass(mod.SafePolicy, mod.TunedPolicy)
    probe, ref = object.__new__(mod.TunedPolicy), object.__new__(TunableHBD)
    for cls, obj in ((mod.TunedPolicy, probe), (TunableHBD, ref)):
        try:
            cls.__init__(obj, {}, None, params) if cls is TunableHBD else cls.__init__(obj, {}, None)
        except Exception:
            pass  # the base constructor fails on empty metadata, after the constants are set
    assert {k: getattr(probe, k) for k in PARAMS} == {k: getattr(ref, k) for k in PARAMS} == params
    assert "SETBACK_COLD" not in vars(probe)


def test_regime_inference_matches_regime_hbd(tmp_path):
    """The inlined RegimeHBD must hold the same sets and switching settings as sbx.analytical.controller.hbd_regime."""
    from sbx.analytical.controller.hbd_regime import RegimeHBD
    from sbx.analytical.controller.hbd_tunable import DEFAULTS, PARAMS

    cfg = build.load_regime(build.ROOT / "results" / "m6_regime" / "params" / "regime_m16_lead.json")
    path = tmp_path / "inference_regime.py"
    path.write_text(build.build_inference(regime=cfg))
    mod = _load_module(path, "inference_regime")
    assert mod.REGIME_PARAMS == cfg and issubclass(mod.SafePolicy, mod.TunedPolicy)
    assert sorted(mod.PARAMS) == sorted(PARAMS) and mod.DEFAULTS == DEFAULTS
    probe, ref = object.__new__(mod.TunedPolicy), object.__new__(RegimeHBD)
    for cls, obj in ((mod.TunedPolicy, probe), (RegimeHBD, ref)):
        try:
            cls.__init__(obj, {}, None, cfg) if cls is RegimeHBD else cls.__init__(obj, {}, None)
        except Exception:
            pass  # the base constructor fails on empty metadata, after the regime is configured
    for attr in ("sets", "threshold_k", "hysteresis_k", "alpha", "regime"):
        assert getattr(probe, attr) == getattr(ref, attr), attr
    assert {k: getattr(probe, k) for k in PARAMS} == {k: getattr(ref, k) for k in PARAMS}
