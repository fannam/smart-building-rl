#!/bin/bash
# Dec 16: deep_k 0.6 (d6) vs s1: test split cold strips, 12 days (two Mondays); then 30-day kit winter scenarios.
cd "$(dirname "$0")/.."; W=sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params
.venv/bin/python -m sbx.evaluate --workers 4 --steps 8640 --run m7_30d --policies $W/d6.json \
  --scenarios building_train_1/fairbanks_1 building_train_8/fairbanks_8 building_train_2/fairbanks_2 building_train_7/fairbanks_7
.venv/bin/python -m sbx.evaluate --workers 4 --steps 3456 --split test --run m60_deep --policies $W/d6.json $W/s1.json \
  --scenarios '*/fairbanks_0205' '*/fairbanks_1126' '*/minneapolis_0205' '*/denver_0205'
