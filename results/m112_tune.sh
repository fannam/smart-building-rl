#!/bin/bash
cd "$(dirname "$0")/.."; export PYTHONPATH=.; .venv/bin/python results/m112_tune.py --hours ${H:-3} --workers ${W:-10}
