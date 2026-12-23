#!/bin/bash
# Dec 23: call a day empty only once ~6 people would usually be in, instead of always after 15 min (hbd_empty.py). Building 7 first: the only one hit.
cd "$(dirname "$0")/.."; .venv/bin/python -m sbx.evaluate --workers ${W:-2} --steps 8640 --run m115_empty/kit --policies "sbx.analytical.controller.hbd_empty:EmptyDayHBD@results/m115_empty/params/em6.json" --scenarios $S
