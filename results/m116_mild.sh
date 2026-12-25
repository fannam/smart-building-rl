#!/bin/bash
cd "$(dirname "$0")/.."; .venv/bin/python results/m116_mild.py ${CMD:-run} --workers ${W:-5}
