#!/bin/bash
# Vertex job (Dec 9): wide clairvoyant oracle (sbx/oracle/wide.py) over regime_h2_mild (public best 0.00935) on the
# most expensive deep-cold scenarios: 7 large buildings (test_large) + 3 small ones (test). Question: is there a
# >= 5% structural gain where the public mean is decided? Expected ~5-7 h on 10 cores (one scenario per core,
# ~0.25 s/step for large buildings). Each scenario checkpoints to <name>.partial.json after every decision, so a
# job stopped at its time limit still leaves usable results.
#
#   bash results/m13_oracle/run.sh            # then zip results/m13_oracle and results/m13_oracle.log
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-10}
$PY -m sbx.scenarios generate --splits test_large test
S=data/scenarios
$PY -m sbx.oracle.wide --params results/m6_regime/params/regime_h2_mild.json \
  --scenarios $S/building_2000/fairbanks_1126 $S/building_2006/fairbanks_0205 $S/building_2007/fairbanks_1126 \
              $S/building_2004/fairbanks_0205 $S/building_2005/fairbanks_0205 $S/building_2001/fairbanks_1015 \
              $S/building_2006/minneapolis_0205 \
              $S/building_1027/fairbanks_0205 $S/building_1040/fairbanks_0205 $S/building_1012/fairbanks_0205 \
  --arms base shift- hw320 hw350 cw0.3 ew2 coast preheat floor15 \
  --days 7 --lookahead-hours 6 --decision-hours 1 --first-hour 2 --last-hour 19 \
  --workers "$WORKERS" --out results/m13_oracle/out 2>&1 | tee results/m13_oracle.log
