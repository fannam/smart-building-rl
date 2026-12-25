#!/bin/bash
cd "$(dirname "$0")/.."; .venv/bin/python results/m117_confirm.py fresh R2 R3 --workers 17
