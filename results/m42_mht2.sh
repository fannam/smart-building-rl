#!/bin/bash
# MHT + ghost departures + weak-arrival guard + log-space likelihood: occupancy assignment instead of day-blocking ambiguous zones, on p7 (PLAN.md, Dec 14). 30-day kit.
cd "$(dirname "$0")/.."
python -m sbx.evaluate --policies "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_mht2.json" \
  "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_mht2_noghost.json" \
  --scenarios 'building_train_7/*' 'building_train_8/*' 'building_train_1/*' --steps 8640 --workers 15 --run m7_30d > results/m42_mht2.log 2>&1
touch results/m42_mht2.done
