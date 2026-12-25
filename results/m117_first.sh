#!/bin/bash
cd "$(dirname "$0")/.."; .venv/bin/python results/m117_confirm.py other H1 S1 S3 --workers 12 & .venv/bin/python results/m117_confirm.py deep D1 D3 --workers 5 & wait
