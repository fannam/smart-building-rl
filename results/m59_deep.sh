#!/bin/bash
# Dec 16: longer warm-up after cold weekends (deep_k), chosen on kit fairbanks_1/8 + val; 12 days = two Mondays.
cd "$(dirname "$0")/.."; W=sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params
.venv/bin/python -m sbx.evaluate --workers 3 --steps 3456 --run m59_deep --split val --policies $W/d35.json $W/s1.json $W/d2.json $W/d6.json \
  --scenarios building_1004/fairbanks_0129 building_1035/fairbanks_1119 building_1075/minneapolis_0129
.venv/bin/python -m sbx.evaluate --workers 3 --steps 3456 --run m59_deep --policies $W/d35.json $W/d2.json $W/d6.json $W/s1.json \
  --scenarios building_train_8/fairbanks_8 building_train_1/fairbanks_1
