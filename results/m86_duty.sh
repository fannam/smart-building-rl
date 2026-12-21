#!/bin/bash
# Dec 19: learned on/off handlers late in the day (hbd_duty) at three release thresholds, 6 kit scenarios x 4 d, against p20's kit runs.
# First the control: with switching disabled the class must reproduce p20 exactly.
cd "$(dirname "$0")/.."; C=sbx.analytical.controller.hbd_duty:DutyHBD@results/m86_duty/params
.venv/bin/python -m sbx.evaluate --workers 2 --steps 576 --run m86_control --policies $C/off.json --scenarios building_train_8/phoenix_4 building_train_8/fairbanks_8
.venv/bin/python - <<'P' || exit 3
import glob, os, sys, numpy as np
fs = glob.glob('results/m86_control/DutyHBD@off/*.npz'); bad = 0
for f in fs:
    a, b = np.load(f)['reward'], np.load('results/m76_kit/WarmupHBD@n_eos/' + os.path.basename(f))['reward']; m = np.abs(a - b[:len(a)]).max(); bad += m > 1e-9; print('control', os.path.basename(f), 'max diff', m)
sys.exit(bool(bad or len(fs) < 2))
P
.venv/bin/python -m sbx.evaluate --workers ${W:-6} --steps 1152 --run m86_duty --policies $C/r7.json $C/r5.json $C/r85.json --scenarios building_train_8/phoenix_4 building_train_4/singapore_3 building_train_1/phoenix_5 building_train_8/fairbanks_8 building_train_1/fairbanks_1 building_train_7/atlanta_8
