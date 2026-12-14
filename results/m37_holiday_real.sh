#!/bin/bash
# Holiday awareness with the date found from the weather trace (no oracle), kit then holdout (PLAN.md, Dec 13).
cd "$(dirname "$0")/.."
P="sbx.analytical.controller.hbd_holiday:HolidayTrackedHBD@results/m6_regime/params/holiday_p7.json"
python -m sbx.evaluate --policies "$P" --scenarios 'building_train_7/*' 'building_train_8/*' 'building_train_1/*' 'building_train_2/*' 'building_train_4/*' 'building_train_5/*' --steps 8640 --workers 15 --run m7_30d > results/m37_holiday_real.log 2>&1
touch results/m37_holiday_real.done
