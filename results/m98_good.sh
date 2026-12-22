#!/bin/bash
# Dec 21: the same on kit scenarios where correct releases earn most (Sun-Tue).
cd "$(dirname "$0")/.."
.venv/bin/python -m sbx.evaluate --workers 3 --steps 864 --run m98_good --policies sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m98_floor/params/d1.json sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m98_floor/params/d2.json --scenarios building_train_7/denver_5 building_train_7/atlanta_8 building_train_7/phoenix_3
