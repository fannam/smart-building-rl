#!/bin/bash
# Holdout check (PLAN.md, Dec 11): the 15 kit scenarios not used for any tracker decision (train_2/4/5), 30 days.
cd "$(dirname "$0")/.."
python -m sbx.evaluate --policies "sbx.analytical.controller.hbd_regime:RegimeHBD@results/m6_regime/params/regime_h2_mild.json" \
  "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_gone_warm.json" \
  --scenarios 'building_train_2/*' 'building_train_4/*' 'building_train_5/*' --steps 8640 --workers 15 --run m7_30d \
  > results/m20_holdout.log 2>&1
touch results/m20_holdout.done
