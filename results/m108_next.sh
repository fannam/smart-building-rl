#!/bin/bash
# Dec 22: (a) obsH on the deep-cold kit scenarios for 30 days; (b) the same constants in the mild set on ordinary heating weeks of the tune split.
cd "$(dirname "$0")/.."; export PYTHONPATH=.; R=".venv/bin/python results/m107_mass.py"
$R --workers 3 --steps 8640 --out results/m108_kit --arms obsH --scenarios building_train_1/fairbanks_1 building_train_8/fairbanks_8 building_train_2/fairbanks_2 &
$R --workers 3 --out results/m108_mild --arms base mildH mildmr --scenarios building_1007/atlanta_0212 building_1024/atlanta_0108 building_1003/denver_0101 building_1056/denver_0108 building_1073/denver_0219 building_1018/minneapolis_0101 building_1030/fairbanks_1112 building_1066/fairbanks_0226 & wait
