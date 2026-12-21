#!/bin/bash
# Dec 18: confirm on the unseen test split (56 x 7 d), against m76_test's p19 (h1000): last-step skip alone, and with the per-handler lead.
cd "$(dirname "$0")/.."
.venv/bin/python -m sbx.evaluate --workers ${W:-7} --steps 2016 --split test --run m76_test --policies sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/n_eos.json sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/n_both.json
