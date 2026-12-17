#!/bin/bash
# Dec 17: p16 with the corrected water check (built code): test split, then modified plants. 4 workers.
cd "$(dirname "$0")/.."; S=submission.analytical.inference:SafePolicy
.venv/bin/python -m sbx.evaluate --workers 4 --steps 2016 --split test --run m63_p16 --policies $S
.venv/bin/python -m sbx.evaluate --workers 4 --steps 2016 --run m63_stress --policies $S --scenario-root $PWD/results/stress/scenarios \
  --scenarios 'wat*_building_train_7/*' 'wat*_building_train_8/fairbanks_8' 'rec5_*/*'
