#!/bin/bash
# Dec 18: directional test, comfort weight x0.5 / x0.25 vs w7 (p18), 8 kit scenarios x 4 days.
cd "$(dirname "$0")/.."
.venv/bin/python -m sbx.evaluate --workers ${W:-6} --steps 1152 --run m76_prior --policies sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/cw50.json sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/cw25.json --scenarios building_train_8/phoenix_4 building_train_1/singapore_8 building_train_7/atlanta_8 building_train_7/denver_5 building_train_5/denver_3 building_train_4/atlanta_5 building_train_2/phoenix_6 building_train_8/fairbanks_8
