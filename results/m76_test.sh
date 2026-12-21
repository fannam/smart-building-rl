#!/bin/bash
# Dec 18: h1000 (zone models started from typical values, loose) on the unseen test split, 56 x 7 d; compare with built p18 (m74 + m70).
cd "$(dirname "$0")/.."
.venv/bin/python -m sbx.evaluate --workers ${W:-8} --steps 2016 --split test --run m76_test --policies sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/h1000.json
