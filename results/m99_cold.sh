#!/bin/bash
# Dec 21: released zones held within 1 / 2 K of comfort in the deep-cold set only (below -16 C average); unseen deep-cold scenarios, Sun-Tue.
cd "$(dirname "$0")/.."
.venv/bin/python -m sbx.evaluate --workers 5 --steps 864 --split val test --run m99_cold --policies sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m98_floor/params/c1.json sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m98_floor/params/c2.json --scenarios building_1004/fairbanks_0129 building_1019/minneapolis_0129 building_1040/fairbanks_0205 building_1012/fairbanks_0205
