#!/bin/bash
# Dec 18: outdoor limit of the easy-morning lead (with the hold): none, -10, 0 C (eb), against d6. Validation, cold months only.
cd "$(dirname "$0")/.."
.venv/bin/python -m sbx.evaluate --workers ${W:-3} --steps 2016 --split val --run m73_easyout --policies sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/d6.json sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/eb.json sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/eo_none.json sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/eo_m10.json --scenarios \
  '*/fairbanks_01*' '*/fairbanks_03*' '*/fairbanks_04*' '*/fairbanks_10*' '*/fairbanks_11*' '*/minneapolis_01*' '*/minneapolis_03*' '*/minneapolis_04*' '*/minneapolis_10*' '*/minneapolis_11*'
