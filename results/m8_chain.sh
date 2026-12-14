#!/bin/bash
# Waits for the large-cold baseline runs, then validates the H2 sets: 30-day kit runs and 7-day large cold.
cd /home/fannam/workspace/smart-building-rl; export PYTHONPATH=$PWD
until [ $(ls results/m8_large_cold/*/*.json 2>/dev/null | wc -l) -ge 28 ]; do sleep 20; done
python -m sbx.evaluate --policies sbx.analytical.controller.hbd_regime:RegimeHBD@results/m6_regime/params/regime_h2.json sbx.analytical.controller.hbd_regime:RegimeHBD@results/m6_regime/params/regime_h2_mild.json --scenarios 'building_train_7/*' 'building_train_8/*' 'building_train_1/*' --until-done --workers 10 --run m7_30d > results/m7_30d_h2.log 2>&1
python -m sbx.evaluate --split test_large --scenarios '*/fairbanks_1126' '*/fairbanks_1015' '*/fairbanks_0205' '*/fairbanks_0319' '*/minneapolis_0205' '*/minneapolis_1126' --policies sbx.analytical.controller.hbd_regime:RegimeHBD@results/m6_regime/params/regime_h2.json --steps 2016 --workers 10 --run m8_large_cold > results/m8_large_cold_h2.log 2>&1
echo done > results/m8_chain.done
