#!/bin/bash
# Vertex job (Dec 9): wide clairvoyant oracle (sbx/analytical/oracle/wide.py) over regime_h2_mild (public best 0.00935) on the
# most expensive deep-cold scenarios: 7 large buildings (test_large) + 3 small ones (test). Question: is there a
# >= 5% structural gain where the public mean is decided? Expected ~5-7 h on 10 cores (one scenario per core,
# ~0.25 s/step for large buildings). Each scenario checkpoints to <name>.partial.json after every decision, so a
# job stopped at its time limit still leaves usable results.
#
#   bash results/m13_oracle/run.sh                      # 10 scenarios, 10 workers (PY=python by default)
#   SET=wide WORKERS=30 bash results/m13_oracle/run.sh  # 30 scenarios, 30 workers (~30-45 GB RAM)
# then zip results/m13_oracle and results/m13_oracle.log
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}   # the active environment; set PY=.venv/bin/python to use the repo venv
WORKERS=${WORKERS:-10}
SET=${SET:-core}   # core = the 10 below; wide = core + 20 more (use with WORKERS=30)
$PY -m sbx.scenarios generate --splits test_large test
S=$PWD/data/scenarios
EXTRA=""
if [ "$SET" = wide ]; then
  # 20 more: other large / small cold scenarios, plus hot and mild ones for contrast.
  for x in building_2002/fairbanks_1015 building_2003/fairbanks_1015 building_2004/fairbanks_0319 \
           building_2005/fairbanks_1015 building_2006/fairbanks_1015 building_2007/fairbanks_1015 \
           building_2007/minneapolis_1126 building_1040/fairbanks_1126 building_1055/fairbanks_0205 \
           building_1065/fairbanks_1126 building_1055/fairbanks_1126 building_1005/fairbanks_1126 \
           building_1076/fairbanks_1015 building_1027/fairbanks_0319 building_1005/phoenix_0723 \
           building_1040/singapore_0423 building_1076/phoenix_0430 building_1040/atlanta_0611 \
           building_1076/denver_0319 building_1055/minneapolis_0205; do EXTRA="$EXTRA $S/$x"; done
fi
$PY -m sbx.analytical.oracle.wide --params results/m6_regime/params/regime_h2_mild.json \
  --scenarios $S/building_2000/fairbanks_1126 $S/building_2006/fairbanks_0205 $S/building_2007/fairbanks_1126 \
              $S/building_2004/fairbanks_0205 $S/building_2005/fairbanks_0205 $S/building_2001/fairbanks_1015 \
              $S/building_2006/minneapolis_0205 \
              $S/building_1027/fairbanks_0205 $S/building_1040/fairbanks_0205 $S/building_1012/fairbanks_0205 \
              ${EXTRA} \
  --arms base shift- hw320 hw350 cw0.3 ew2 coast preheat floor15 \
  --days 7 --lookahead-hours 6 --decision-hours 1 --first-hour 2 --last-hour 19 \
  --workers "$WORKERS" --out results/m13_oracle/out 2>&1 | tee results/m13_oracle.log
