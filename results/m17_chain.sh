#!/bin/bash
# Waits for the 30-day energy breakdown, then runs the perfect-occupancy-sensing ceiling (15 kit scenarios x 2 modes).
cd "$(dirname "$0")/.."
until [ -f results/energy/h2mild_30d.json ]; do sleep 30; done
python -m sbx.analytical.oracle.occupancy_hbd --params results/m6_regime/params/regime_h2_mild.json \
  --scenarios 'building_train_7/*' 'building_train_8/*' 'building_train_1/*' --workers 15 --out results/m17_occ \
  > results/m17_occ.log 2>&1
touch results/m17_occ.done
