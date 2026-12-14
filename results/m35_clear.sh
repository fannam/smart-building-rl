#!/bin/bash
# Clear-departure release: 30-day kit, then holdout (PLAN.md, Dec 12).
cd "$(dirname "$0")/.."
until [ -f results/m33_pre.done ]; do sleep 30; done
P="sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_never13_clear.json"
python -m sbx.evaluate --policies "$P" --scenarios 'building_train_7/*' 'building_train_8/*' 'building_train_1/*' --steps 8640 --workers 15 --run m7_30d > results/m35_clear.log 2>&1
touch results/m35_clear_kit.done
python -m sbx.evaluate --policies "$P" --scenarios 'building_train_2/*' 'building_train_4/*' 'building_train_5/*' --steps 8640 --workers 15 --run m7_30d >> results/m35_clear.log 2>&1
touch results/m35_clear.done
