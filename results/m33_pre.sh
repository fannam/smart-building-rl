#!/bin/bash
# Ceiling of a shallow pre-arrival relaxation (zones nobody has entered yet held 0.5/1/2 K outside comfort), on top of p6's rule and timing (PLAN.md, Dec 12).
cd "$(dirname "$0")/.."
python -m sbx.analytical.oracle.occupancy_hbd --params results/m6_regime/params/regime_h2_mild.json --modes 'gone+never@13~2%0.5' 'gone+never@13~2%1' 'gone+never@13~2%2' \
  --scenarios 'building_train_7/*' 'building_train_8/*' 'building_train_1/*' --workers 15 --out results/m17_occ > results/m33_pre.log 2>&1
touch results/m33_pre.done
