#!/bin/bash
cd "$(dirname "$0")/.."; export PYTHONPATH=.
.venv/bin/python results/m107_mass.py --workers ${W:-6} --out results/m105_cold --arms ${ARMS:-T1 T2 gr0 mr06} --scenarios building_1001/fairbanks_0108 building_1070/fairbanks_0108 building_1006/fairbanks_0108 building_1031/fairbanks_0115 building_1047/fairbanks_0115 building_1061/fairbanks_0115 building_1066/minneapolis_0122 building_1018/fairbanks_0122
