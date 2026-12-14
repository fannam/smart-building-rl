#!/bin/bash
# gone+never with arrival evidence (never-entered zones need no arrival pulse >= 0.3 today), after m22 (PLAN.md, Dec 11).
cd "$(dirname "$0")/.."
until [ -f results/m22_deep.done ]; do sleep 30; done
python -m sbx.evaluate --policies "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_never_warm.json" \
  --scenarios 'building_train_7/*' 'building_train_8/*' 'building_train_1/*' --steps 8640 --workers 15 --run m7_30d \
  > results/m23_never2.log 2>&1
touch results/m23_never2.done
