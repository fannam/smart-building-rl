#!/bin/bash
cd "$(dirname "$0")/.."; .venv/bin/python results/m117_confirm.py fresh R1 --workers 17 && touch results/m117_confirm/fresh/DONE
.venv/bin/python results/m117_confirm.py val p23 --workers 17 > /dev/null; .venv/bin/python results/m117_confirm.py seeds p23 --workers 17 > /dev/null
