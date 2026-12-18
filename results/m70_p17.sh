#!/bin/bash
# Dec 17: the built p17 file itself (sha 1st run, v1: 7938e66e, easy rule without limits -> results/m70_p17_test_v1). Heating climates first
# (the only ones the last change touches), 30-day kit, then the test split, then the rest.
cd "$(dirname "$0")/.."; S=results.probes.p17_neighbors.inference:SafePolicy; W=${W:-10}
.venv/bin/python -m sbx.evaluate --workers $W --run m70_p17_kit --policies $S --scenarios '*/fairbanks_*' '*/denver_*' '*/atlanta_*'
.venv/bin/python -m sbx.evaluate --workers $W --steps 2016 --split test --run m70_p17_test --policies $S --scenarios '*/fairbanks_*' '*/minneapolis_*' '*/denver_*' '*/atlanta_*'
.venv/bin/python -m sbx.evaluate --workers $W --run m70_p17_kit --policies $S --scenarios '*/phoenix_*' '*/singapore_*'
.venv/bin/python -m sbx.evaluate --workers $W --steps 2016 --split test --run m70_p17_test --policies $S --scenarios '*/phoenix_*' '*/singapore_*'
