#!/bin/bash
# Vertex job (Dec 14): long PPO run of the residual on p12's targets (sbx/rl/, PLAN.md "Approach B").
# Resumes from the local 304k-step checkpoint (results/rl/start_304k.pt; *.pt is gitignored, copy it over with the
# code) or starts from p12 (zero residual) if it is missing. Trains for HOURS of wall time, saving every 500k steps,
# then scores p12 and the last EVAL_LAST checkpoints on the val split (56 scenarios x 7 days, as the local run).
# Gate: a checkpoint must beat p12 by >= 1% on val.
#
#   WORKERS=30 HOURS=10 bash results/rl_long.sh      # PY=python by default; PY=.venv/bin/python for the repo venv
# RAM: ~0.9 GB per worker. Then zip results/rl/long1, results/rl_long1_val7 and results/rl_long1_*.log
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
WORKERS=${WORKERS:-30}
HOURS=${HOURS:-10}
RUN=${RUN:-long1}
EVAL_LAST=${EVAL_LAST:-3}
INIT=${INIT:-results/rl/start_304k.pt}
$PY -c "import torch" 2>/dev/null || { echo "torch missing: $PY -m pip install torch --index-url https://download.pytorch.org/whl/cpu"; exit 1; }
$PY -m sbx.scenarios generate --splits tune val --workers "$WORKERS"
INIT_ARG=""
[ -f "$INIT" ] && INIT_ARG="--init $INIT" || echo "no $INIT: starting from p12 (zero residual)"
# lr 1e-3 / 10 epochs moved the policy where 3e-4 / 4 epochs did not (local run); decay it to 1e-4 over 10M steps.
$PY -m sbx.rl.train --run "$RUN" $INIT_ARG --split tune --workers "$WORKERS" --n-steps 512 \
  --total-steps 10000000 --episode-steps 2016 --save-every 500000 --epochs 10 --lr 1e-3 --lr-final 1e-4 \
  --max-hours "$HOURS" --seed 2 > "results/rl_${RUN}_train.log" 2>&1
P12="sbx.analytical.controller.hbd_tracked:TrackedRegimeHBD@results/m6_regime/params/tracked_mht5_m10.json"
CKPTS=$(ls results/rl/$RUN/eval_*.json | sort -V | tail -n "$EVAL_LAST" | sed 's|^|sbx.rl.policy:RLPolicy@|')
$PY -m sbx.evaluate --policies "$P12" $CKPTS --split val --steps 2016 --workers "$WORKERS" --run "rl_${RUN}_val7" \
  > "results/rl_${RUN}_val.log" 2>&1
touch "results/rl_${RUN}.done"
