#!/bin/bash
cd "$(dirname "$0")/.."; export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for x in 1 8; do .venv/bin/python -u results/m90_lp.py building_train_2/fairbanks_2 $x > results/m90/lp_fairbanks_2_$x.txt 2>&1 & done; wait
