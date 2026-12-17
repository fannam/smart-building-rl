#!/bin/bash
# Dec 16: warm-up slack (heating: s1) and cooling slack (s1h1, h0); p14 on the 14 kit scenarios only run 4 days so far.
cd "$(dirname "$0")/.."; P=.venv/bin/python
W=sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params
F=sbx.analytical.controller.hbd_flush:FlushHBD@results/m6_regime/params/flush_f3.json
$P -m sbx.evaluate --workers 4 --steps 2016 --run m55_cool --policies $W/s1h1.json $W/h0.json \
  --scenarios building_train_8/phoenix_4 building_train_4/atlanta_5 building_train_4/singapore_3 building_train_7/denver_5
$P -m sbx.evaluate --workers 4 --steps 8640 --run m7_30d --policies $W/s1.json \
  --scenarios building_train_1/fairbanks_1 building_train_8/fairbanks_8 building_train_2/fairbanks_2 building_train_7/fairbanks_7
$P -m sbx.evaluate --workers 4 --steps 8640 --run m7_30d --policies $F
touch results/m55_fix.done
