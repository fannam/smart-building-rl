#!/bin/bash
# p8 + regime enters cold on the forecast, leaves on the plain average, fairbanks scenarios (PLAN.md, Dec 13).
cd "$(dirname "$0")/.."
python -m sbx.evaluate --policies "sbx.analytical.controller.hbd_holiday:HolidayTrackedHBD@results/m6_regime/params/holiday_fcold.json" \
  --scenarios 'building_train_*/fairbanks_*' --steps 8640 --workers 6 --run m7_30d > results/m40_fcold.log 2>&1
touch results/m40_fcold.done
