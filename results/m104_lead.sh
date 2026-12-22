#!/bin/bash
# Dec 21: shorter warm-up in the deep-cold set only (lead x0.7 / 0.5 / 0.3; the longer lead after cold weekends stays). Sunday to Thursday 19:00.
cd "$(dirname "$0")/.."; C=sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m104_lead/params; A="$C/base.json $C/x07.json $C/x05.json $C/x03.json"
.venv/bin/python -m sbx.evaluate --workers 3 --steps 1308 --run m104_kit --policies $A --scenarios building_train_1/fairbanks_1 building_train_2/fairbanks_2 &
.venv/bin/python -m sbx.evaluate --workers 4 --steps 1308 --split val --run m104_val --policies $A --scenarios building_1004/fairbanks_0129 building_1009/fairbanks_0129 building_1019/minneapolis_0129 & wait
