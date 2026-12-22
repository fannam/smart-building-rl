#!/bin/bash
# Dec 22: H2's observer constants in the deep-cold set (obsH, +0.95% on 8 tune scenarios, 8/0) against p22 on buildings not used to choose them.
cd "$(dirname "$0")/.."; C=sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m105_cold/params; E=".venv/bin/python -m sbx.evaluate --steps 1308 --policies $C/base.json $C/obsH.json"
$E --workers 4 --split val --run m106_val --scenarios building_1063/fairbanks_1119 building_1026/fairbanks_1119 building_1035/fairbanks_1119 building_1050/fairbanks_1119 building_1004/fairbanks_0129 building_1009/fairbanks_0129 &
$E --workers 4 --split test --run m106_test --scenarios building_10??/fairbanks_0205 building_10??/fairbanks_1126 & wait
