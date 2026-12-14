#!/bin/bash
# Ceiling of a deeper release (released zones set back like idle zones), after m21 finishes (PLAN.md, Dec 11).
cd "$(dirname "$0")/.."
until [ -f results/m21_never.done ]; do sleep 30; done
python -m sbx.analytical.oracle.occupancy_hbd --params results/m6_regime/params/regime_h2_mild_deeprel.json --modes gone \
  --scenarios 'building_train_7/*' 'building_train_8/*' 'building_train_1/*' --workers 15 --out results/m22_deep \
  > results/m22_deep.log 2>&1
touch results/m22_deep.done
