#!/bin/bash
# Dec 23: the same rule on two other occupancy draws (evaluation only: the policy never sees the seed), building 7, full 30 days, against p23.
cd "$(dirname "$0")/.."; while pgrep -f 'run m115_empty/kit' >/dev/null; do sleep 5; done
for s in 202 303; do .venv/bin/python -m sbx.evaluate --workers ${W:-2} --steps 8640 --run m115_empty/seed$s --scenario-root "$PWD/results/seed$s/scenarios" \
  --policies sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m105_cold/params/obsH.json sbx.analytical.controller.hbd_empty:EmptyDayHBD@results/m115_empty/params/em6.json --scenarios 'building_train_7/*'; done
