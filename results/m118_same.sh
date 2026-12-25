#!/bin/bash
# Is the built file the tested controller? Same val weeks, same steps, compared reward by reward with results/m117_confirm/val/R1.
cd "$(dirname "$0")/.."; .venv/bin/python -m sbx.evaluate --workers 4 --steps 1308 --run m118_same --split val --policies results.probes.p24_outdoor.inference:SafePolicy --scenarios building_1035/phoenix_0122 building_1063/atlanta_0129 building_1026/minneapolis_1008 building_1035/atlanta_0423 building_1019/denver_1008 building_1009/denver_0604 building_1019/fairbanks_0423 building_1075/denver_0129
