#!/bin/bash
# Dec 19: the optimum (m90) starts later on mornings 5-10 K below comfort. Wider limit for the short-lead rule, 5 kit scenarios x 9.5 d (two Mondays).
cd "$(dirname "$0")/.."; C=sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m92_gap/params
.venv/bin/python -m sbx.evaluate --workers ${W:-3} --steps 2736 --run m92_gap --policies $C/g8.json $C/g10.json $C/g8e4.json --scenarios building_train_7/atlanta_8 building_train_4/denver_2 building_train_8/atlanta_1 building_train_5/denver_3 building_train_7/fairbanks_7
