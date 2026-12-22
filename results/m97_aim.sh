#!/bin/bash
# Dec 21: late, hard warm-up that ends earlier (slack 4/5/6 steps before the start instead of 3); validation, Sunday 06:00 to Tuesday noon.
cd "$(dirname "$0")/.."; C=sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m97_aim/params
.venv/bin/python -m sbx.evaluate --workers ${W:-10} --steps 648 --split val --run m97_aim --policies $C/s4p6.json $C/s5p4.json $C/s6p2.json --scenarios building_1004/fairbanks_0312 building_1019/minneapolis_0129 building_1075/denver_0129 building_1026/fairbanks_1119 building_1019/fairbanks_0423
