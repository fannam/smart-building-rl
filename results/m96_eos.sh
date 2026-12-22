#!/bin/bash
# Dec 21: stop conditioning 10/15/20/30 min before closing (p20: 5 min); 5 kit scenarios x 3 d (Sun-Tue), against p20's saved kit run.
cd "$(dirname "$0")/.."; C=sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m96_eos/params
.venv/bin/python -m sbx.evaluate --workers ${W:-10} --steps 864 --run m96_eos --policies $C/e2.json $C/e3.json $C/e4.json $C/e6.json --scenarios building_train_8/fairbanks_8 building_train_8/phoenix_4 building_train_7/atlanta_8 building_train_1/singapore_8 building_train_7/denver_5
