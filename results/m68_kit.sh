#!/bin/bash
# Dec 17: neighbour-aware tracker with per-zone noise, also in deep cold (w2), 30-day kit; then unseen test split. Baselines: m7_30d d6/s1, m53_test s1.
cd "$(dirname "$0")/.."; C=sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params
.venv/bin/python -m sbx.evaluate --workers ${W:-14} --run m7_30d --policies $C/w2.json
.venv/bin/python -m sbx.evaluate --workers ${W:-14} --steps 2016 --split test --run m53_test --policies $C/w5.json
