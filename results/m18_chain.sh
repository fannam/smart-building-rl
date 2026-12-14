#!/bin/bash
# 30-day kit check of the per-zone occupancy tracker (PLAN.md, Dec 11), with and without the heating gate.
cd "$(dirname "$0")/.."
python -m sbx.evaluate --policies "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_gone_warm.json" \
  \
  --scenarios 'building_train_7/*' 'building_train_8/*' 'building_train_1/*' --steps 8640 --workers 15 --run m7_30d \
  > results/m18_tracked.log 2>&1
touch results/m18_tracked.done
