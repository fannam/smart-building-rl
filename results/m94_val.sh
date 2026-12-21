#!/bin/bash
# Dec 19: g8 (short lead allowed up to 8 K below comfort) and p6 (g8 + back-loaded ramp) on the validation split, 56 x 7 d; baseline p20 = m78_nb n_eos.
# Then g8 alone on the three cold kit scenarios of m93, to separate it from the ramp.
cd "$(dirname "$0")/.."; C=sbx.analytical.controller.hbd_warmup:WarmupHBD@results
.venv/bin/python -m sbx.evaluate --workers ${W:-8} --steps 2736 --run m94_cold --policies $C/m92_gap/params/g8.json --scenarios building_train_1/fairbanks_1 building_train_8/fairbanks_8 building_train_2/fairbanks_2
.venv/bin/python -m sbx.evaluate --workers ${W:-8} --steps 2016 --split val --run m94_val --policies $C/m92_gap/params/g8.json $C/m93_ramp/params/p6.json
