#!/bin/bash
# Dec 18: zone models started from typical values (heat_prior), first 4 days of all 30 kit scenarios, vs w7 (= p18).
cd "$(dirname "$0")/.."
.venv/bin/python -m sbx.evaluate --workers ${W:-6} --steps 1152 --run m76_prior --policies sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/w7.json sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/h10.json sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/h1000.json
