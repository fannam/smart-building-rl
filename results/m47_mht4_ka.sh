#!/bin/bash
# mht4 + tracker armed on Sunday night (200 rows) and kept armed through noise spikes, kit and holdout (PLAN.md, Dec 14).
cd "$(dirname "$0")/.."
python -m sbx.evaluate --policies "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_mht4_ka_w200.json" \
  --scenarios 'building_train_*/*' --steps 8640 --workers 15 --run m7_30d > results/m47_mht4_ka.log 2>&1
touch results/m47_mht4_ka.done
