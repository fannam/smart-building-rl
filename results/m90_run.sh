#!/bin/bash
# Dec 19: traces (9.5 days) and causal heat responses for the Monday / deep-cold optimum study.
cd "$(dirname "$0")/.."; export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
S="building_train_1/fairbanks_1 building_train_8/fairbanks_8 building_train_2/fairbanks_2 building_train_7/atlanta_8 building_train_4/denver_2 building_train_8/phoenix_4"
( for s in $S; do echo "m90_setup.py $s 2"; done; for s in $S; do echo "m90_ledger.py $s 2760"; done ) | xargs -P ${W:-9} -L 1 sh -c '.venv/bin/python results/"$0" "$1" "$2"'
