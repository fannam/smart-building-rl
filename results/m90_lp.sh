#!/bin/bash
cd "$(dirname "$0")/.."; export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
[ -f results/m90/resp_building_train_2__fairbanks_2.npz ] || .venv/bin/python results/m90_setup.py building_train_2/fairbanks_2 2 > results/m90/setup_fb2.log 2>&1 &
for x in "7/atlanta_8 8" "8/fairbanks_8 8" "8/fairbanks_8 1" "8/phoenix_4 8" "1/fairbanks_1 8" "1/fairbanks_1 4" "4/denver_2 8" "7/atlanta_8 1" "8/fairbanks_8 9" "1/fairbanks_1 9" "8/phoenix_4 9" "7/atlanta_8 9" "4/denver_2 1"; do echo "$x"; done | xargs -P ${W:-7} -L 1 sh -c '.venv/bin/python -u results/m90_lp.py building_train_$0 $1 > results/m90/lp_$(basename $0)_$1.txt 2>&1'
wait
