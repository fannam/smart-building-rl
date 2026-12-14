#!/bin/bash
# p8 + regime on the true past/next-12 h mean outside temperature, fairbanks scenarios (PLAN.md, Dec 13).
cd "$(dirname "$0")/.."
python -m sbx.evaluate --policies "sbx.analytical.controller.hbd_holiday:HolidayTrackedHBD@results/m6_regime/params/holiday_fcast24.json" \
  --scenarios 'building_train_*/fairbanks_*' --steps 8640 --workers 6 --run m7_30d > results/m39_fcast.log 2>&1
touch results/m39_fcast.done
