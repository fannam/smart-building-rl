#!/bin/bash
# Dec 16: the built p16 code (SafePolicy) on the kit scenarios the deep rule was not yet run on, and on the test split.
cd "$(dirname "$0")/.."; S=submission.analytical.inference:SafePolicy
.venv/bin/python -m sbx.evaluate --workers 4 --steps 8640 --run m61_p16 --policies $S --scenarios \
  building_train_4/phoenix_8 building_train_2/denver_8 building_train_2/atlanta_3 building_train_5/denver_3 building_train_5/fairbanks_5 \
  building_train_5/phoenix_1 building_train_7/atlanta_8 building_train_8/atlanta_1 building_train_8/denver_6
.venv/bin/python -m sbx.evaluate --workers 4 --steps 2016 --split test --run m61_p16 --policies $S
