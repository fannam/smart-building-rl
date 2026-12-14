#!/bin/bash
# gone+never with the release fix and the 0 °C gate, 30-day kit train_1/7/8 (PLAN.md, Dec 11).
cd "$(dirname "$0")/.."
python -m sbx.evaluate --policies "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_never_warm.json" \
  --scenarios 'building_train_7/*' 'building_train_8/*' 'building_train_1/*' --steps 8640 --workers 15 --run m7_30d \
  > results/m21_never.log 2>&1
touch results/m21_never.done
