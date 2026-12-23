#!/bin/bash
# Dec 23: the local part of the 30-day check: p23 and p22 on the 33 cold and deep-cold val + test scenarios. Run again to resume.
cd "$(dirname "$0")/../.."; .venv/bin/python results/p23_long/run.py --cold --workers ${W:-2} --hours ${H:-3.1}
