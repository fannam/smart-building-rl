#!/bin/bash
# Dec 22: the built p23 file = the evaluated controller? Same steps as the existing runs: deep-cold kit (30-day runs' first 1308 steps), one mild and one hot kit scenario against p22, two unseen deep-cold ones.
cd "$(dirname "$0")/.."; P=results.probes.p23_coldobs.inference:SafePolicy; E=".venv/bin/python -m sbx.evaluate --workers 3 --steps 1308 --run m110_p23 --policies $P"
$E --scenarios building_train_1/fairbanks_1 building_train_2/fairbanks_2 building_train_7/atlanta_8 building_train_8/phoenix_4 & $E --split test --scenarios building_1040/fairbanks_0205 building_1065/fairbanks_1126 & wait
