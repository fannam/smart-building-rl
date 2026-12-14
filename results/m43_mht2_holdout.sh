#!/bin/bash
# MHT tracker (mht2) on the holdout split train_2/4/5 (PLAN.md, Dec 14).
cd "$(dirname "$0")/.."
python -m sbx.evaluate --policies "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_mht2.json" \
  --scenarios 'building_train_2/*' 'building_train_4/*' 'building_train_5/*' --steps 8640 --workers 15 --run m7_30d > results/m43_mht2_holdout.log 2>&1
touch results/m43_mht2_holdout.done
