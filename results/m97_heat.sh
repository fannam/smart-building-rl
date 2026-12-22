#!/bin/bash
# Dec 21: late warm-up ending 2 steps before the start (p20: 1, linear); validation, Sunday 06:00 to Tuesday noon.
cd "$(dirname "$0")/.."; C=sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m97_aim/params
.venv/bin/python -m sbx.evaluate --workers 3 --steps 648 --split val --run m97_heat --policies $C/s2p6.json $C/s2p8.json --scenarios building_1019/minneapolis_0129 building_1075/denver_0129 building_1019/fairbanks_0423
