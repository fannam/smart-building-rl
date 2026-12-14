#!/bin/bash
# Holiday-awareness ceiling: p7 told the true start date, holidays treated as weekend days (PLAN.md, Dec 12).
cd "$(dirname "$0")/.."
python -m sbx.analytical.oracle.holiday_run --params results/m6_regime/params/tracked_never13_short.json \
  --scenarios 'building_train_*/*' --workers 15 --out results/m36_holiday > results/m36_holiday.log 2>&1
touch results/m36_holiday.done
