#!/bin/bash
# Dec 18: the built p18 file (sha e48e984f) on the heating scenarios, test split (7 d) then the 30-day kit. Hot climates are p17 by
# construction (the change only acts on mornings at or below 0 C).
cd "$(dirname "$0")/.."; S=results.probes.p18_easy.inference:SafePolicy; W=${W:-5}
.venv/bin/python -m sbx.evaluate --workers $W --steps 2016 --split test --run m74_p18_test --policies $S --scenarios '*/fairbanks_*' '*/minneapolis_*' '*/denver_*' '*/atlanta_*'
.venv/bin/python -m sbx.evaluate --workers $W --run m74_p18_kit --policies $S --scenarios '*/fairbanks_*' '*/denver_*' '*/atlanta_*'
