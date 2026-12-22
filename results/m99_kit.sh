#!/bin/bash
# Dec 21: the same on the coldest kit scenario.
cd "$(dirname "$0")/.."
.venv/bin/python -m sbx.evaluate --workers 2 --steps 864 --run m99_kit --policies sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m98_floor/params/c1.json sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m98_floor/params/c2.json --scenarios building_train_1/fairbanks_1
