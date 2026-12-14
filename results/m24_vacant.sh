#!/bin/bash
# Ceiling of releasing every currently empty zone (pre-arrival too), after m23 (PLAN.md, Dec 11).
cd "$(dirname "$0")/.."
until [ -f results/m23_never2.done ]; do sleep 30; done
python -m sbx.analytical.oracle.occupancy_hbd --params results/m6_regime/params/regime_h2_mild.json --modes vacant \
  --scenarios 'building_train_7/*' 'building_train_8/*' 'building_train_1/*' --workers 15 --out results/m17_occ \
  > results/m24_vacant.log 2>&1
touch results/m24_vacant.done
