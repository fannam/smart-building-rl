#!/bin/bash
# Dec 21: is heating slack zones (at the airflow floor) above their limit worth it? Same optimum with zones free / held at limit + 0.1 K.
cd "$(dirname "$0")/.."; export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ONLY=gone
for x in "1/fairbanks_1 4" "1/fairbanks_1 9" "8/fairbanks_8 9" "7/atlanta_8 8" "4/denver_2 8"; do for c in free 0.1; do echo "$x $c"; done; done | xargs -P 10 -L 1 sh -c 'CAPT=${2#free} .venv/bin/python -u results/m90_lp.py building_train_$0 $1 > results/m95/$(basename $0)_$1_cap$2.txt 2>&1'
