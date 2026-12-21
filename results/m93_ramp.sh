#!/bin/bash
# Dec 19: the optimum (m90, fairbanks_1) warms late and hard. Over g8 (m92): back-loaded ramp (push < 1), shorter lead after cold weekends (deep_k).
cd "$(dirname "$0")/.."; C=sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m93_ramp/params
.venv/bin/python -m sbx.evaluate --workers ${W:-7} --steps 2736 --run m93_ramp --policies $C/p6.json $C/p4.json $C/d45.json $C/d45p7.json --scenarios building_train_1/fairbanks_1 building_train_8/fairbanks_8 building_train_2/fairbanks_2 building_train_7/fairbanks_7 building_train_7/atlanta_8
