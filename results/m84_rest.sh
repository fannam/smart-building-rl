#!/bin/bash
cd "$(dirname "$0")/.."; export PYTHONPATH=.
printf '%s\n' building_train_4/singapore_3 building_train_1/phoenix_5 building_train_7/atlanta_8 building_train_1/fairbanks_1 | xargs -P 4 -I{} .venv/bin/python -u results/m84_setup.py {} 2
