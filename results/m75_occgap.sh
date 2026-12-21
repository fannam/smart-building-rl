#!/bin/bash
# Dec 18: what perfect occupancy sensing (no foresight) still adds over p18, 10 days, 8 kit scenarios.
cd "$(dirname "$0")/.."
.venv/bin/python -m sbx.analytical.oracle.future_occ --params results/m54_warmup/params/w7.json --arms past --steps 2880 --workers ${W:-6} \
  --out results/m75_occgap --scenarios building_train_1/fairbanks_1 building_train_8/fairbanks_8 building_train_2/fairbanks_2 \
  building_train_7/denver_5 building_train_7/atlanta_8 building_train_8/phoenix_4 building_train_1/singapore_8 building_train_5/denver_3
