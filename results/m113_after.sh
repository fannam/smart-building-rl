#!/bin/bash
# After the tuning: judge the optimizer's mean (not the best-looking candidate) on val + test, then on the kit if it passes.
cd "$(dirname "$0")/.."; export PYTHONPATH=.
while pgrep -f 'm112_tune.py --hours' >/dev/null; do sleep 3; done
.venv/bin/python - <<'P'
import json; p=json.load(open('results/m105_cold/params/obsH.json')); p['params']['cold'].update(json.load(open('results/m112_tune/mean.json'))); json.dump(p,open('results/m112_tune/tuned.json','w'),indent=1)
P
.venv/bin/python results/m113_confirm.py results/m112_tune/tuned.json --workers 12
