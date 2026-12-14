#!/bin/bash
# Multi-hypothesis occupancy assignment instead of day-blocking ambiguous zones, on p7 (PLAN.md, Dec 14). 30-day kit.
cd "$(dirname "$0")/.."
python -m sbx.evaluate --policies "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_mht_d02.json" \
  "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_mht_d005.json" \
  --scenarios 'building_train_7/*' 'building_train_8/*' 'building_train_1/*' --steps 8640 --workers 15 --run m7_30d > results/m41_mht.log 2>&1
touch results/m41_mht.done
