#!/bin/bash
# MHT tracker (mht4_ka_w200) with the cold gates opened: all temperatures, or down to -10 C; fairbanks scenarios (PLAN.md, Dec 14).
cd "$(dirname "$0")/.."
python -m sbx.evaluate --policies "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_mht5_cold.json" \
  "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_mht5_m10.json" \
  --scenarios 'building_train_*/fairbanks_*' --steps 8640 --workers 12 --run m7_30d > results/m48_mht_cold.log 2>&1
touch results/m48_mht_cold.done
