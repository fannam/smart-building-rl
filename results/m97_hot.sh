#!/bin/bash
# Dec 21: cooling ramp ending 1/2 steps before the start (p20: 3); kit, Sunday 06:00 to Tuesday noon.
cd "$(dirname "$0")/.."; C=sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m97_aim/params
.venv/bin/python -m sbx.evaluate --workers 3 --steps 648 --run m97_hot --policies $C/h1.json $C/h2.json --scenarios building_train_8/phoenix_4 building_train_1/singapore_8 building_train_4/singapore_3
