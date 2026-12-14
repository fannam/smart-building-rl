#!/bin/bash
# Holdout train_2/4/5 for gone+never from 13:00 (PLAN.md, Dec 11).
cd "$(dirname "$0")/.."
python -m sbx.evaluate --policies "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_never13_warm.json" \
  --scenarios 'building_train_2/*' 'building_train_4/*' 'building_train_5/*' --steps 8640 --workers 15 --run m7_30d \
  > results/m26_holdout_never13.log 2>&1
touch results/m26_holdout_never13.done
