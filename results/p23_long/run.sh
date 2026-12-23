#!/bin/bash
# Vertex job (Dec 23): the submitted p23 for 30 days on every unseen building, against p12 and p22. See run.py for the pass marks.
# About 10 h on 30 workers (313 runs; at the ~70-90 steps/s of earlier Vertex runs). Stops cleanly at HOURS; run it again to resume.
#
#   bash results/p23_long/run.sh                 # WORKERS=30 HOURS=11 PY=python by default
# RAM: ~1-1.4 GB per worker. Then zip results/p23_long/out and results/p23_long/run.log
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
WORKERS=${WORKERS:-30}
$PY -m sbx.scenarios generate --splits val test test_large --workers "$WORKERS"
$PY results/p23_long/run.py --workers "$WORKERS" --hours "${HOURS:-11}" 2>&1 | tee -a results/p23_long/run.log
