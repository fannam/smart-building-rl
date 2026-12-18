#!/bin/bash
# Dec 17: easy-morning lead with an outdoor limit (ea), judged by the worst value since closing (eb), same with gap < 7 K (ec). Validation only.
cd "$(dirname "$0")/.."
.venv/bin/python -m sbx.evaluate --workers ${W:-16} --steps 2016 --split val --scenarios '*/denver_*' '*/atlanta_*' --run m69_easy --policies sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/ea.json sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/eb.json sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/ec.json
