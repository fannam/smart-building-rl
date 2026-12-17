#!/bin/bash
# Dec 16: warm-up slack 1 (s1) vs p14: untouched test split (56 x 7 d), then the rest of the 30-day kit. Runs after m55_fix.
cd "$(dirname "$0")/.."; P=.venv/bin/python
W=sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/s1.json
F=sbx.analytical.controller.hbd_flush:FlushHBD@results/m6_regime/params/flush_f3.json
until [ -e results/m55_fix.done ]; do sleep 5; done
$P -m sbx.evaluate --workers 4 --steps 2016 --split test --run m53_test --policies $W $F
$P -m sbx.evaluate --workers 4 --steps 8640 --run m7_30d --policies $W
touch results/m56_slack.done
