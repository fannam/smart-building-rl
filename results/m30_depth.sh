#!/bin/bash
# Release depth 2 / 3.5 K: oracle ceiling (p6 rule and timing) and p6 itself, 5 scenarios (PLAN.md, Dec 12).
cd "$(dirname "$0")/.."
for dep in 2 3.5; do
  python -m sbx.analytical.oracle.occupancy_hbd --params results/m6_regime/params/regime_h2_mild_rel$dep.json --modes 'gone+never@13~2' \
    --scenarios building_train_7/phoenix_3 building_train_7/denver_5 building_train_7/atlanta_8 building_train_1/atlanta_2 building_train_1/phoenix_5 --workers 5 --out results/m30_depth_$dep > results/m30_depth_oracle_$dep.log 2>&1 &
done
python -m sbx.evaluate --policies "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_never13_rel2.json" \
  "sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_never13_rel3.5.json" \
  --scenarios building_train_7/phoenix_3 building_train_7/denver_5 building_train_7/atlanta_8 building_train_1/atlanta_2 building_train_1/phoenix_5 --steps 8640 --workers 10 --run m7_30d > results/m30_depth_p6.log 2>&1
wait
touch results/m30_depth.done
