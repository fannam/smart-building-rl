#!/bin/bash
# Dec 21: released zones held within 1 / 2 K of comfort (p20: about 7 K cold, 10 K warm); scenarios with a wrong release (Sun-Tue).
cd "$(dirname "$0")/.."
.venv/bin/python -m sbx.evaluate --workers 3 --steps 864 --split val test --run m98_bad --policies sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m98_floor/params/d1.json sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m98_floor/params/d2.json --scenarios building_1020/atlanta_1126 building_1055/denver_0205 building_1009/fairbanks_0129
