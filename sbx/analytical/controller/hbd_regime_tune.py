"""RegimeHBD with one constant set tunable and the other fixed, for sbx.analytical.tune.

    python -m sbx.analytical.tune --run h2_mild --policy sbx.analytical.controller.hbd_regime_tune:RegimeMildHBD --regime-filter mild ...
    python -m sbx.analytical.tune --run h2_cold --policy sbx.analytical.controller.hbd_regime_tune:RegimeColdHBD --regime-filter cold ...

The objective is the shipped policy itself: the fixed set, threshold and switching settings come from the shipped
regime file (REGIME_BASE, overridable with SBX_REGIME_BASE), so on a week that switches part-way the score includes
both sets exactly as submitted. Kept out of hbd_regime.py, whose source the submission embeds.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from sbx.analytical.controller.hbd_regime import RegimeHBD
from sbx.analytical.controller.hbd_tunable import DEFAULTS, PARAMS  # noqa: F401  (sbx.analytical.tune reads them from this module)

REGIME_BASE = Path(os.environ.get(
    "SBX_REGIME_BASE",
    Path(__file__).resolve().parents[3] / "results" / "m6_regime" / "params" / "regime_m16_lead.json"))


def base_regime() -> dict[str, Any]:
    cfg = json.loads(Path(REGIME_BASE).read_text())
    return dict(cfg.get("params", cfg))


class RegimeMildHBD(RegimeHBD):
    """RegimeHBD from REGIME_BASE with `params` as its mild set (the cold set stays fixed)."""

    TUNED = "mild"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None,
                 params: Mapping[str, float] | None = None) -> None:
        cfg = base_regime()
        cfg[self.TUNED] = dict(params or {})
        super().__init__(building_meta_data, action_spec, cfg)


class RegimeColdHBD(RegimeMildHBD):
    """RegimeHBD from REGIME_BASE with `params` as its cold set (the mild set stays fixed)."""

    TUNED = "cold"
