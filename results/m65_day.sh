#!/bin/bash
# Dec 17: whole-day oracle with daytime arms on p16's controller (d6), 46 h lookahead. 6 cooling + 6 heating scenarios, 12 workers.
cd "$(dirname "$0")/.."; V=$PWD/data/scenarios; O=results/m65_day
run() { .venv/bin/python -m sbx.analytical.oracle.day --params results/m54_warmup/params/d6.json --lookahead-hours 46 --workers 6 --out $O "$@"; }
run --days 8 --arms base am_in1 noon_in1 day_in.5 day_out.3 late_out.5 late_out2 cw.4 cw2.5 ew1.6 sat289 rec.5 night_ac lead0.7 \
  --scenarios building_train_1/phoenix_5 building_train_8/phoenix_4 building_train_4/singapore_3 building_train_4/atlanta_5 \
  building_train_7/phoenix_3 building_train_7/denver_5 > results/m65_hot.log 2>&1 &
run --days 10 --arms base am_in1 day_in.5 day_out.3 late_out.5 late_out2 cw.4 cw2.5 hw315 hw345 rate.3 rate.7 lead0.7 lead1.5 \
  --scenarios building_train_1/fairbanks_1 building_train_8/fairbanks_8 building_train_2/fairbanks_2 building_train_7/atlanta_8 \
  building_train_5/denver_3 $V/building_1004/fairbanks_0129 > results/m65_cold.log 2>&1 &
wait; echo finished
