#!/bin/bash
# Ceiling of p6's own rule: true occupancy, never-entered released from 13:00, with and without p6's 2 extra steps of delay (PLAN.md, Dec 12).
cd "$(dirname "$0")/.."
python -m sbx.analytical.oracle.occupancy_hbd --params results/m6_regime/params/regime_h2_mild.json --modes 'gone+never@13' 'gone+never@13~2' \
  --scenarios 'building_train_7/*' 'building_train_8/*' 'building_train_1/*' --workers 15 --out results/m17_occ \
  > results/m28_ceil13.log 2>&1
touch results/m28_ceil13.done
