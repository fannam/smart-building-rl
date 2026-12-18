#!/bin/bash
# Dec 18: same outdoor-limit variants on the validation denver/atlanta scenarios (d6 and eb already in m69_easy).
cd "$(dirname "$0")/.."
.venv/bin/python -m sbx.evaluate --workers ${W:-3} --steps 2016 --split val --scenarios '*/denver_*' '*/atlanta_*' --run m69_easy --policies sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/eo_none.json sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/eo_m10.json
