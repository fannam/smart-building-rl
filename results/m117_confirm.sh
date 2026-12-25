#!/bin/bash
cd "$(dirname "$0")/.."; .venv/bin/python results/m117_confirm.py $STAGE $ARMS --workers ${W:-16}
