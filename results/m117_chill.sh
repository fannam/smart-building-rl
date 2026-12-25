#!/bin/bash
cd "$(dirname "$0")/.."; .venv/bin/python results/m117_confirm.py chill MW- MW+ MR- MR+ ZJ- ZJ+ BM- LM+ HA+ EW- EW+ --workers 17
