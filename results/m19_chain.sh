#!/bin/bash
# Perfect-occupancy ceiling ("gone") again, now saving per-step rewards for a per-day breakdown (PLAN.md, Dec 11).
cd "$(dirname "$0")/.."
python -m sbx.analytical.oracle.occupancy_hbd --params results/m6_regime/params/regime_h2_mild.json --modes gone \
  --scenarios 'building_train_7/*' 'building_train_8/*' 'building_train_1/*' --workers 15 --out results/m17_occ \
  > results/m19_occ_daily.log 2>&1
touch results/m19_occ_daily.done
