#!/bin/bash
# MHT tracker + suspect zones after weak arrivals (no never- or short-gone release), kit and holdout (PLAN.md, Dec 14).
cd "$(dirname "$0")/.."
python -m sbx.evaluate --policies "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_mht4.json" \
  --scenarios 'building_train_*/*' --steps 8640 --workers 15 --run m7_30d > results/m45_mht4.log 2>&1
touch results/m45_mht4.done
