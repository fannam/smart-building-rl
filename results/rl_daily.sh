#!/bin/bash
cd "$(dirname "$0")/.."; .venv/bin/python -m sbx.rl.daily collect --out results/rl/daily1 --split tune --max-scenarios ${N:-24} --workers ${W:-5}
