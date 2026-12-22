#!/bin/bash
# Dec 22: is p22's deep-cold constant set (untouched since Dec 8, before the warm-up and tracker layers) still right? Tune split, Sunday to Thursday 19:00.
cd "$(dirname "$0")/.."; C=sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m105_cold/params
.venv/bin/python -m sbx.evaluate --workers ${W:-6} --steps 1308 --split tune --run m105_cold --policies $(for v in ${V:-base cmild h2k obsH obsM marM cw06 cw15}; do echo $C/$v.json; done) \
  --scenarios building_1001/fairbanks_0108 building_1070/fairbanks_0108 building_1006/fairbanks_0108 building_1031/fairbanks_0115 building_1047/fairbanks_0115 building_1061/fairbanks_0115 building_1066/minneapolis_0122 building_1018/fairbanks_0122
