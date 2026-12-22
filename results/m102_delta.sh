#!/bin/bash
# Dec 21: tracker certainty 0.98 (p21) / 0.90 / 0.80 on eight other kit scenarios, two new occupancy draws, five workdays (to Saturday 06:00).
cd "$(dirname "$0")/.."; W=sbx.analytical.controller.hbd_warmup:WarmupHBD@results
one() { .venv/bin/python -m sbx.evaluate --workers 3 --steps 1728 --scenario-root "$PWD/results/seed$1/scenarios" --run m102_seed$1 --policies $W/m100_hot/params/p21.json $W/m101_seeds/params/d10.json $W/m101_seeds/params/d20.json --scenarios building_train_2/fairbanks_2 building_train_7/fairbanks_7 building_train_2/phoenix_6 building_train_7/phoenix_3 building_train_4/atlanta_5 building_train_5/denver_3 building_train_1/singapore_8 building_train_4/denver_2; }
one 202 & one 303 & wait
