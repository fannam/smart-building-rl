"""Stress suite: kit scenarios with device constants the kit holds fixed changed (hidden buildings may differ).

    python results/stress/build.py   -> results/stress/scenarios/<variant>_<building>/<weather>/
"""
import re
import shutil
from pathlib import Path

KIT = Path("starter-kit/smart_buildings/training_scenarios")
OUT = Path("results/stress/scenarios")
BASES = ["building_train_7/atlanta_8", "building_train_8/fairbanks_8", "building_train_1/phoenix_5",
         "building_train_8/denver_6", "building_train_1/singapore_8", "building_train_7/fairbanks_7"]
# variant -> list of (regex on a gin line, replacement)
VARIANTS = {
    "base": [],
    "vav1": [(r"^vav_max_air_flowrate = .*$", "vav_max_air_flowrate = 1.0")],
    "vav4": [(r"^vav_max_air_flowrate = .*$", "vav_max_air_flowrate = 4.0")],
    "wat05": [(r"^vav_reheat_water_flowrate = .*$", "vav_reheat_water_flowrate = 0.054")],
    "wat06": [(r"^vav_reheat_water_flowrate = .*$", "vav_reheat_water_flowrate = 0.065")],
    "wat2": [(r"^vav_reheat_water_flowrate = .*$", "vav_reheat_water_flowrate = 0.216")],
    "fan6": [(r"^fan_efficiency = .*$", "fan_efficiency = 0.6")],
    "rec5": [(r"^max_recirculation = .*$", "max_recirculation = 0.5")],
    "ahu6": [(r"^  max_air_flow_rate = 20.0$", "  max_air_flow_rate = 6.0")],
}

if __name__ == "__main__":
    for v, subs in VARIANTS.items():
        for b in BASES:
            bld, wx = b.split("/")
            dst = OUT / f"{v}_{bld}" / wx
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(KIT / b, dst)
            g = dst / "config.gin"
            text = g.read_text()
            for pat, rep in subs:
                text, n = re.subn(pat, rep, text, flags=re.M)
                assert n >= 1, (v, b, pat)
            g.write_text(text)
    print("built", len(VARIANTS) * len(BASES), "scenarios in", OUT)
