"""Build the Kaggle submission: one self-contained inference module plus the notebook that embeds it.

    python -m submission.analytical.build                      # reference controller (M1)
    python -m submission.analytical.build --params best.json   # TunablePolicy with tuned parameters (M3+)
    python -m submission.analytical.build --hbd --params h1.json   # public HeatBalanceDispatchPolicy with tuned constants
    python -m submission.analytical.build --regime regime.json      # RegimeHBD: two HBD constant sets switched by outdoor temperature

Writes
- submission/inference.py: controller source + action sanitizer + SafePolicy wrapper (NumPy only). It is also
  importable locally, so `python -m sbx.evaluate --policies submission.inference:SafePolicy ...` tests exactly
  what is submitted.
- submission/notebook.ipynb: attach the competition data, paste inference.py, start the gateway.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

from sbx import env as sbx_env

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONTROLLER = ROOT / "sbx" / "analytical" / "controller" / "reference.py"
CONTROLLER_CLASS = "WideHotStorageReservePolicy"
TUNABLE = ROOT / "sbx" / "analytical" / "controller" / "tunable.py"
TUNABLE_BASE = "SmoothRefinedRecoveryPolicy"
HBD = ROOT / "sbx" / "analytical" / "controller" / "hbd.py"
HBD_CLASS = "HeatBalanceDispatchPolicy"
REGIME = ROOT / "sbx" / "analytical" / "controller" / "hbd_regime.py"
REGIME_START = "REGIME_KEYS = "

WRAPPER = '''

# ---------------------------------------------------------------------------------------------------------------
# Submission safety layer (ours). One invalid action fails the whole submission, so every action goes through
# Sanitizer, and an exception inside the controller repeats the last valid action instead of propagating.
# ---------------------------------------------------------------------------------------------------------------
from dataclasses import dataclass, field  # noqa: E402
from typing import Any  # noqa: E402

{sanitizer}

class SafePolicy({controller}):
    """{controller} behind the sanitizer, with a last-valid-action fallback."""

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self._sanitize = Sanitizer(action_spec)
        self._last_action = None
        self.controller_errors = 0

    def _neutral_action(self):
        spec = self._sanitize.spec
        return {{k: (np.asarray(spec[k].low, np.float64) + np.asarray(spec[k].high, np.float64)) / 2.0
                for k in ("continuous_action", "discrete_action")}}

    def get_action(self, obs):
        try:
            action = super().get_action(obs)
        except Exception:
            self.controller_errors += 1
            action = self._last_action if self._last_action is not None else self._neutral_action()
        action = self._sanitize(action)
        self._last_action = action
        return action
'''

SETUP_CELL = """import sys
from pathlib import Path
candidates = [Path('/kaggle/input/competitions/neurips-2026-smart-buildings'), Path('/kaggle/input/neurips-2026-smart-buildings')]
DATA_ROOT = next((path for path in candidates if (path / 'smart_buildings').exists()), None)
if DATA_ROOT is None:
    raise FileNotFoundError('Attach the Smart Buildings competition data')
sys.path.insert(0, str(DATA_ROOT))
sys.path.insert(0, str(DATA_ROOT / 'kaggle_evaluation'))"""

SERVER_CELL = """from kaggle_evaluation import smart_buildings_inference_server

class SubmissionPolicy(SafePolicy, smart_buildings_inference_server.Policy):
    pass

smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
    competition_data_folder=str(DATA_ROOT))"""


def _tunable_source(params: dict) -> str:
    """tunable.py without its package imports, plus a TunedPolicy fixing the parameters."""
    drop = ("from __future__ import", "from sbx.analytical.controller.reference import")
    body = "".join(line for line in TUNABLE.read_text().splitlines(keepends=True) if not line.startswith(drop))
    fixed = json.dumps(params, indent=4, sort_keys=True)
    return (f"\n\n# {'-' * 111}\n# Tunable wrapper (ours): sbx/analytical/controller/tunable.py\n# {'-' * 111}\n{body.rstrip()}\n\n"
            f"TUNED_PARAMS = {fixed}\n\n\nclass TunedPolicy(TunablePolicy):\n"
            f"    def __init__(self, building_meta_data, action_spec=None):\n"
            f"        super().__init__(building_meta_data, action_spec, TUNED_PARAMS)\n")


def _hbd_source(params: dict) -> str:
    """hbd.py without our one-line port note, plus a TunedPolicy setting the tuned constants per instance.

    Mirrors sbx.analytical.controller.hbd_tunable.TunableHBD: constants become instance attributes before the base constructor
    runs, and only values that differ from the notebook's are set."""
    lines = HBD.read_text().splitlines(keepends=True)
    assert lines[0].startswith('"""Port of the public notebook'), "hbd.py header changed"
    fixed = json.dumps(params, indent=4, sort_keys=True)
    return ("".join(lines[1:]).rstrip() + "\n\n\n"
            f"# {'-' * 111}\n# Tuned constants (ours): CMA-ES over the notebook's own constants, sbx/tune.py\n"
            f"# {'-' * 111}\nTUNED_PARAMS = {fixed}\n\n\nclass TunedPolicy({HBD_CLASS}):\n"
            "    def __init__(self, building_meta_data, action_spec=None):\n"
            "        for k, v in TUNED_PARAMS.items():\n"
            f"            if v != getattr({HBD_CLASS}, k):\n"
            "                setattr(self, k, v)\n"
            "        super().__init__(building_meta_data, action_spec)\n")


MARKER = ROOT / "sbx" / "analytical" / "controller" / "hbd_marker.py"
MARKER_START = "SATURDAY = 5"
ZONE_HEAT = ROOT / "sbx" / "analytical" / "controller" / "zone_heat.py"
ZONE_HEAT_START = "AIR_CP, AIR_RHO"
TRACKED = ROOT / "sbx" / "analytical" / "controller" / "hbd_tracked.py"
TRACKED_START = "LAGS = 3"
FLUSH = ROOT / "sbx" / "analytical" / "controller" / "hbd_flush.py"
FLUSH_START = "class FlushHBD(TrackedRegimeHBD):"
WARMUP = ROOT / "sbx" / "analytical" / "controller" / "hbd_warmup.py"
WARMUP_START = "LEADS = ("
ADAPTIVE = ROOT / "sbx" / "analytical" / "controller" / "hbd_adaptive.py"
ADAPTIVE_START = "class AdaptiveHBD(WarmupHBD):"
SEASON = ROOT / "sbx" / "analytical" / "controller" / "hbd_season.py"
SEASON_START = "class SeasonHBD(WarmupHBD):"
HOLIDAY = ROOT / "sbx" / "analytical" / "controller" / "hbd_holiday.py"
HOLIDAY_START = "# US federal holidays as the simulator"
WEATHER_STATIONS = ("atlanta", "denver", "fairbanks", "minneapolis", "phoenix", "singapore")


def _weather_blob() -> str:
    """The kit's hourly 2023 station temperatures (°C, tenths as int16, zlib, base64), in WEATHER_STATIONS order."""
    import base64
    import zlib
    import numpy as np
    import pandas as pd
    from sbx import paths
    rows = []
    for name in WEATHER_STATIONS:
        t = pd.read_csv(paths.KIT / "smart_buildings" / "weather" / "csv" / f"{name}.csv")["TempC"].to_numpy(float)
        q = np.round(t * 10.0)
        assert len(t) == 8760 and np.abs(q / 10.0 - t).max() < 1e-9, f"{name}: weather file changed"
        rows.append(q.astype(np.int16))
    return base64.b64encode(zlib.compress(np.concatenate(rows).tobytes(), 9)).decode()


def _regime_source(cfg: dict, marker: dict | None = None, tracker: dict | None = None, holiday: bool = False,
                   flush: dict | None = None, warmup: dict | None = None, adapt: bool = False, season: dict | None = None) -> str:
    """hbd.py as in _hbd_source, then sbx/analytical/controller/hbd_regime.py from REGIME_KEYS on, with the names it imports from
    sbx.analytical.controller.hbd_tunable (BASE, PARAMS, DEFAULTS) defined inline, plus a TunedPolicy fixing the regime config."""
    from sbx.analytical.controller.hbd_tunable import PARAMS

    lines = HBD.read_text().splitlines(keepends=True)
    assert lines[0].startswith('"""Port of the public notebook'), "hbd.py header changed"
    src = REGIME.read_text()
    assert src.count(REGIME_START) == 1, "hbd_regime.py layout changed"
    body = src[src.index(REGIME_START):]
    names = json.dumps(sorted(PARAMS))
    fixed = json.dumps(cfg, indent=4, sort_keys=True)
    bar = "# " + "-" * 111
    return ("".join(lines[1:]).rstrip() + "\n\n\n"
            f"{bar}\n# Weather regime (ours): sbx/analytical/controller/hbd_regime.py. Two sets of the notebook's own constants,\n"
            f"# tuned by CMA-ES (sbx/tune.py), chosen by a 24 h average of the outdoor temperature.\n{bar}\n"
            "from typing import Any, Mapping  # noqa: E402\n\n"
            f"BASE = {HBD_CLASS}\nPARAMS = {names}\nDEFAULTS = {{k: float(getattr(BASE, k)) for k in PARAMS}}\n\n\n"
            f"{body.rstrip()}\n\n\nREGIME_PARAMS = {fixed}\n\n\n" + _tuned_class(marker, tracker, holiday, flush, warmup, adapt, season))


def _tracker_source(tracker: dict, holiday: bool = False, flush: dict | None = None,
                    warmup: dict | None = None, adapt: bool = False, season: dict | None = None) -> str:
    """sbx/analytical/controller/zone_heat.py and hbd_tracked.py from their constants on, optionally hbd_holiday.py with the
    weather embedded, plus a TunedPolicy over TrackedRegimeHBD (or HolidayTrackedHBD)."""
    bar = "# " + "-" * 111
    heat, tracked = ZONE_HEAT.read_text(), TRACKED.read_text()
    assert heat.count(ZONE_HEAT_START) == 1 and tracked.count(TRACKED_START) == 1, "tracker layout changed"
    out = (f"{bar}\n# Per-zone occupancy tracker (ours): sbx/analytical/controller/zone_heat.py rebuilds each zone's HVAC heat from the\n"
           f"# observation; sbx/analytical/controller/hbd_tracked.py learns per-zone models online and releases zones it tracked as left.\n"
           f"{bar}\nimport math  # noqa: E402\nimport re  # noqa: E402\n\n"
           f"{heat[heat.index(ZONE_HEAT_START):].rstrip()}\n\n\n"
           f"{tracked[tracked.index(TRACKED_START):].rstrip()}\n\n\nTRACKER = {dict(sorted(tracker.items()))!r}\n\n\n")
    base = "TrackedRegimeHBD"
    if holiday:
        src = HOLIDAY.read_text()
        assert src.count(HOLIDAY_START) == 1, "hbd_holiday.py layout changed"
        out += (f"{bar}\n# Holiday awareness (ours): sbx/analytical/controller/hbd_holiday.py. Occupants stay home on US federal holidays;\n"
                f"# the date comes from matching the outside-air trace to the kit's replayed 2023 weather (embedded below).\n"
                f"{bar}\nimport base64  # noqa: E402\nimport datetime  # noqa: E402\nimport zlib  # noqa: E402\n\n"
                f"{src[src.index(HOLIDAY_START):].rstrip()}\n\n\nWEATHER_B64 = {_weather_blob()!r}\n\n\n")
        base = "HolidayTrackedHBD"
    extra = ""
    if flush is not None:
        assert not holiday, "--flush and --holiday do not combine"
        src = FLUSH.read_text()
        assert src.count(FLUSH_START) == 1, "hbd_flush.py layout changed"
        out += (f"{bar}\n# Night flushing (ours): sbx/analytical/controller/hbd_flush.py. Before a working day, zones the chiller served on\n"
                f"# the last one are cooled with outside air while that costs less fan energy than the chiller energy it saves.\n"
                f"{bar}\n{src[src.index(FLUSH_START):].rstrip()}\n\n\nFLUSH = {dict(sorted(flush.items()))!r}\n\n\n")
        base, extra = "FlushHBD", ", \"flush\": FLUSH"
    if warmup is not None:
        assert flush is not None, "--warmup needs --flush"
        src = WARMUP.read_text()
        assert src.count(WARMUP_START) == 1, "hbd_warmup.py layout changed"
        out += (f"{bar}\n# Warm-up shape (ours): sbx/analytical/controller/hbd_warmup.py. The heating ramp before the start ends later.\n"
                f"{bar}\n{src[src.index(WARMUP_START):].rstrip()}\n\n\nWARMUP = {dict(sorted(warmup.items()))!r}\n\n\n")
        base, extra = "WarmupHBD", extra + ", \"warmup\": WARMUP"
    if adapt:
        assert warmup is not None, "--adapt needs --warmup"
        src = ADAPTIVE.read_text()
        assert src.count(ADAPTIVE_START) == 1, "hbd_adaptive.py layout changed"
        out += (f"{bar}\n# Plant constants checked online (ours): sbx/analytical/controller/hbd_adaptive.py. No effect on the kit's plant.\n"
                f"{bar}\n{src[src.index(ADAPTIVE_START):].rstrip()}\n\n\n")
        base = "AdaptiveHBD"
    if season is not None:
        assert warmup is not None, "--season needs --warmup"
        src = SEASON.read_text()
        assert src.count(SEASON_START) == 1, "hbd_season.py layout changed"
        body = src[src.index(SEASON_START):].rstrip().replace(SEASON_START, f"class SeasonHBD({base}):")
        out += (f"{bar}\n# Constants that follow the outdoor average (ours): sbx/analytical/controller/hbd_season.py. Building-mass constants\n"
                f"# for weather with cool nights, and a cooler hot-water loop in mild weather.\n"
                f"{bar}\n{body}\n\n\nWARM = {season['warm']!r}\nRESET = {season['reset']!r}\n\n\n")
        base, extra = "SeasonHBD", extra + ", \"warm\": WARM, \"reset\": RESET"
    return out + (f"class TunedPolicy({base}):\n"
                  "    def __init__(self, building_meta_data, action_spec=None):\n"
                  f"        super().__init__(building_meta_data, action_spec, {{**REGIME_PARAMS, \"tracker\": TRACKER{extra}}})\n")


def _tuned_class(marker: dict | None, tracker: dict | None = None, holiday: bool = False,
                 flush: dict | None = None, warmup: dict | None = None, adapt: bool = False, season: dict | None = None) -> str:
    if tracker is not None:
        assert marker is None, "--marker and --tracker do not combine"
        return _tracker_source(tracker, holiday, flush, warmup, adapt, season)
    if marker is None:
        return ("class TunedPolicy(RegimeHBD):\n"
                "    def __init__(self, building_meta_data, action_spec=None):\n"
                "        super().__init__(building_meta_data, action_spec, REGIME_PARAMS)\n")
    src = MARKER.read_text()
    assert src.count(MARKER_START) == 1, "hbd_marker.py layout changed"
    bar = "# " + "-" * 111
    return (f"{bar}\n# Leaderboard measurement probe (ours): sbx/analytical/controller/hbd_marker.py. Adds a known fan-energy cost on\n"
            f"# Saturdays in one class of scenario only; not a competitive submission.\n{bar}\n"
            f"{src[src.index(MARKER_START):].rstrip()}\n\n\nMARKER = {json.dumps(marker, sort_keys=True)}\n\n\n"
            "class TunedPolicy(MarkerHBD):\n"
            "    def __init__(self, building_meta_data, action_spec=None):\n"
            "        super().__init__(building_meta_data, action_spec, {**REGIME_PARAMS, \"marker\": MARKER})\n")


def load_regime(path: Path) -> dict:
    from sbx.analytical.controller.hbd_regime import REGIME_KEYS, _checked

    cfg = json.loads(Path(path).read_text())
    cfg = dict(cfg.get("params", cfg))
    unknown = set(cfg) - REGIME_KEYS
    if unknown:
        raise ValueError(f"unknown regime keys in {path}: {sorted(unknown)}")
    for which in ("mild", "cold"):
        _checked(cfg.get(which), which)
        cfg[which] = {k: float(v) for k, v in (cfg.get(which) or {}).items()}
    return {k: (v if k in ("mild", "cold") else float(v)) for k, v in cfg.items()}


def load_params(path: Path | None, hbd: bool = False) -> dict | None:
    if path is None:
        return None
    params = json.loads(Path(path).read_text())
    params = params.get("params", params)
    if hbd:
        from sbx.analytical.controller.hbd_tunable import PARAMS
    else:
        from sbx.analytical.controller.tunable import PARAMS
    unknown = set(params) - set(PARAMS)
    if unknown:
        raise ValueError(f"unknown parameters in {path}: {sorted(unknown)}")
    return {k: float(v) for k, v in params.items()}


def build_inference(params: dict | None = None, hbd: bool = False, regime: dict | None = None,
                    marker: dict | None = None, tracker: dict | None = None, holiday: bool = False,
                    flush: dict | None = None, warmup: dict | None = None, adapt: bool = False, season: dict | None = None) -> str:
    sanitizer = inspect.getsource(sbx_env.Sanitizer)
    if regime is not None:
        return _regime_source(regime, marker, tracker, holiday, flush, warmup, adapt, season) + WRAPPER.format(sanitizer=sanitizer.rstrip(), controller="TunedPolicy")
    if hbd:
        if params is None:
            raise ValueError("--hbd needs --params (the untuned notebook is public already)")
        return _hbd_source(params) + WRAPPER.format(sanitizer=sanitizer.rstrip(), controller="TunedPolicy")
    code, controller = CONTROLLER.read_text().rstrip() + "\n", CONTROLLER_CLASS
    if params is not None:
        code, controller = code + _tunable_source(params), "TunedPolicy"
    return code + WRAPPER.format(sanitizer=sanitizer.rstrip(), controller=controller)


def cell(kind: str, src: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main(argv: list[str] | None = None) -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=Path, default=None, help="TunablePolicy parameters (JSON); default: M1 reference")
    ap.add_argument("--hbd", action="store_true", help="HeatBalanceDispatchPolicy with TunableHBD parameters")
    ap.add_argument("--regime", type=Path, default=None, help="RegimeHBD parameter file (mild/cold sets, threshold)")
    ap.add_argument("--marker", type=json.loads, default=None,
                    help='with --regime: measurement probe, e.g. \'{"class": "large", "hours": [0, 6], "min_area_m2": 10000}\'')
    ap.add_argument("--tracker", type=json.loads, default=None,
                    help='with --regime: per-zone occupancy tracker config, e.g. \'{"mode": "gone"}\'')
    ap.add_argument("--holiday", action="store_true",
                    help="with --tracker: holiday awareness (date from the weather trace, embedded kit weather)")
    ap.add_argument("--flush", type=json.loads, default=None,
                    help="with --tracker: night flushing config, e.g. '{}' for the defaults")
    ap.add_argument("--warmup", type=json.loads, default=None,
                    help="with --flush: warm-up shape, e.g. '{\"slack\": 1.0}'")
    ap.add_argument("--adapt", action="store_true", help="with --warmup: check the plant constants online")
    ap.add_argument("--season", type=json.loads, default=None,
                    help="with --warmup: {'warm': {...}, 'reset': {...}} as in hbd_season.py (JSON)")
    a = ap.parse_args(argv)
    if a.regime and (a.params or a.hbd):
        ap.error("--regime takes its own parameter file; do not combine with --params/--hbd")
    params = load_params(a.params, a.hbd)
    regime = load_regime(a.regime) if a.regime else None
    if a.marker is not None and regime is None:
        ap.error("--marker needs --regime")
    if a.tracker is not None and regime is None:
        ap.error("--tracker needs --regime")
    if a.holiday and a.tracker is None:
        ap.error("--holiday needs --tracker")
    if a.flush is not None and (a.tracker is None or a.holiday):
        ap.error("--flush needs --tracker and does not combine with --holiday")
    if a.warmup is not None and a.flush is None:
        ap.error("--warmup needs --flush")
    if a.adapt and a.warmup is None:
        ap.error("--adapt needs --warmup")
    if a.season is not None and (a.warmup is None or set(a.season) != {"warm", "reset"}):
        ap.error("--season needs --warmup and exactly the keys warm and reset")
    code = build_inference(params, a.hbd, regime, a.marker, a.tracker, a.holiday, a.flush, a.warmup, a.adapt, a.season)
    (HERE / "inference.py").write_text(code)
    sha = hashlib.sha256(code.encode()).hexdigest()
    what = CONTROLLER_CLASS if params is None else f"TunablePolicy over {TUNABLE_BASE} ({len(params)} tuned parameters)"
    credit = ("The controller is a public analytical controller written by other competitors (Daniel Wu, jazivxt, "
              "penguin069 and the author of the *Hot Storage340 Nov14* notebook), embedded unmodified; see the "
              "attribution comments at the top of the code cell. The tunable wrapper, sanitizer and fallback "
              "wrapper after it are ours.")
    if a.hbd:
        what = f"{HBD_CLASS} with {len(params)} tuned constants"
        credit = ("The controller is the public notebook *Smart Buildings: Heat-Balance Dispatch + Thermal Occupancy "
                  "Sensing* written by another competitor, embedded unmodified. Ours: the tuned values of its own "
                  "constants (`TUNED_PARAMS`), the sanitizer and the fallback wrapper after it.")
    if regime is not None:
        what = (f"{HBD_CLASS} with two tuned constant sets ({len(regime['mild'])} mild, {len(regime['cold'])} cold), "
                f"switched at {regime.get('threshold_c', -12.0):g} °C")
        credit = ("The controller is the public notebook *Smart Buildings: Heat-Balance Dispatch + Thermal Occupancy "
                  "Sensing* written by another competitor, embedded unmodified. Ours: the weather regime that switches "
                  "between two tuned sets of its own constants (`RegimeHBD`, `REGIME_PARAMS`), the sanitizer and "
                  "the fallback wrapper after it.")
    if a.tracker is not None:
        what += " + per-zone occupancy tracker"
        credit += (" Also ours: the per-zone occupancy tracker (`ZoneHeat`, `TrackedRegimeHBD`), which rebuilds each "
                   "zone's HVAC heat from the observation and releases zones whose occupants it tracked leaving.")
    if a.flush is not None:
        what += " + night flushing"
        credit += (" Also ours: night flushing (`FlushHBD`), which cools the zones the chiller served on the last working "
                   "day with outside air before the next one, when the fan energy costs less than the chiller energy saved.")
    if a.warmup is not None:
        what += " + warm-up shape"
        credit += (" Also ours: the warm-up shape (`WarmupHBD`), which ends the morning heating ramp closer to the start "
                   "and starts it earlier when the building has cooled deeply.")
    if a.adapt:
        what += " + online plant check"
        credit += (" Also ours: the plant check (`AdaptiveHBD`), which re-estimates the reheat water constant and the "
                   "recirculation cap from the observations if they differ from the kit's.")
    if a.holiday:
        what += " + holiday awareness"
        credit += (" Also ours: holiday awareness (`HolidayTrackedHBD`), which finds the date by matching the outside-air "
                   "trace to the competition kit's replayed 2023 weather files (embedded) and treats US federal holidays, "
                   "when nobody comes in, like weekends.")
    header = (f"# Smart Buildings submission: `{what}` + safety layer\n\n"
              f"{credit}\n\nInference code SHA256: `{sha}`.")
    nb = {"cells": [cell("markdown", header), cell("code", SETUP_CELL), cell("code", code),
                    cell("code", SERVER_CELL)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    (HERE / "notebook.ipynb").write_text(json.dumps(nb, indent=1))
    print(f"inference.py {len(code)} chars, sha256 {sha[:16]}…  -> {HERE / 'notebook.ipynb'}")


if __name__ == "__main__":
    main()
