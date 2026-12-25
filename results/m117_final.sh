#!/bin/bash
cd "$(dirname "$0")/.."; P=.venv/bin/python; D=results/m117_confirm
$P results/m117_confirm.py val R1 --workers 19 && touch $D/val/DONE
$P results/m117_confirm.py kit R1 --workers 15 && touch $D/kit/DONE
$P results/m117_confirm.py seeds R1 --workers 19 && touch $D/seeds/DONE
