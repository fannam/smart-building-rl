#!/bin/bash
# gone+never released from 13:00 (arrival window closes), arrival evidence, after m24 (PLAN.md, Dec 11).
cd "$(dirname "$0")/.."
until [ -f results/m24_vacant.done ]; do sleep 30; done
python -m sbx.evaluate --policies "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_never13_warm.json" \
  --scenarios 'building_train_7/*' 'building_train_8/*' 'building_train_1/*' --steps 8640 --workers 15 --run m7_30d \
  > results/m25_never13.log 2>&1
touch results/m25_never13.done
