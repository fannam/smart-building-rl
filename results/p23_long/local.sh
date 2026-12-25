#!/bin/bash
# Dec 25: the whole 30-day check on the local machine, most useful runs first. Run again to resume.
#   W=14 H=9 MIN_MB=3000 bash results/guard.sh results/p23_long/local.sh
cd "$(dirname "$0")/../.."; .venv/bin/python results/p23_long/run.py --workers ${W:-14} --hours ${H:-9}
