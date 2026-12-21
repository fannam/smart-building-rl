#!/bin/bash
# Dec 18: last-step skip (n_eos = p19 + eos 1) on the full kit, 30 x 30 d, against m76_kit's p19.
cd "$(dirname "$0")/.."
.venv/bin/python -m sbx.evaluate --workers ${W:-7} --run m76_kit --policies sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/n_eos.json
