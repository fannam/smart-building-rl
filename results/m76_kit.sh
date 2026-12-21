#!/bin/bash
# Dec 18: h1000 on the full 30-day kit; compare with built p18/p17 (m74_p18_kit heating + m70_p17_kit hot).
cd "$(dirname "$0")/.."
.venv/bin/python -m sbx.evaluate --workers ${W:-8} --run m76_kit --policies sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/h1000.json
