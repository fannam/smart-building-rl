#!/bin/bash
# H3 (Dec 10): CMA-ES on RegimeHBD's mild set, scored on full 30-day windows (H2 used 7-day windows, which run ~4x
# optimistic; 30-day kit runs have predicted the last three public results). Starts from the current public best
# (regime_h2_mild, 0.00935); the cold set, threshold and switching stay as shipped. Tune split, mild-active scenarios
# only, cold-weighted draw, 8 scenarios x popsize 14 = 112 thirty-day rollouts per generation.
# Expected ~25-35 min per generation on 30 cores; --max-hours stops cleanly between generations, and re-running the
# same command resumes from results/tune/h3_mild/state.pkl.
#
#   bash results/h3/run.sh                    # WORKERS=30, PY=python by default
#   bash results/h3/run.sh                    # again to resume after a stop
# then zip results/tune/h3_mild and results/h3.log
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
WORKERS=${WORKERS:-30}
HOURS=${HOURS:-11}
$PY -m sbx.scenarios generate --splits tune
export SBX_REGIME_BASE=$PWD/results/m6_regime/params/regime_h2_mild.json
$PY -m sbx.analytical.tune --run h3_mild --policy sbx.analytical.controller.hbd_regime_tune:RegimeMildHBD --regime-filter mild \
  --split tune:8 --days 30 --popsize 14 --generations 30 --sigma 0.05 \
  --init results/h3/init_mild.json --workers "$WORKERS" --max-hours "$HOURS" 2>&1 | tee -a results/h3.log
$PY -m sbx.analytical.tune --run h3_mild --policy sbx.analytical.controller.hbd_regime_tune:RegimeMildHBD --regime-filter mild \
  --split tune:8 --days 30 --popsize 14 --generations 30 --sigma 0.05 --init results/h3/init_mild.json --report \
  2>&1 | tee -a results/h3.log
