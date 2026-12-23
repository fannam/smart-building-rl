#!/bin/bash
# Dec 23: p23's better deep-cold set was only switched on below -18 C (24 h average). Switch at -12 or -8 instead of -16? Weeks without holidays.
# Pass mark, set before any result: tune >= +0.3% plain with most weeks better, then the same on val + test with no week worse than -1.5%.
cd "$(dirname "$0")/.."; export PYTHONPATH=.; R=".venv/bin/python results/m107_mass.py --workers ${W:-2}"; b=building_
A="${b}1018/fairbanks_0226 ${b}1007/fairbanks_1029 ${b}1014/minneapolis_0122 ${b}1022/fairbanks_0122 ${b}1066/fairbanks_0226 ${b}1043/fairbanks_1029 ${b}1073/fairbanks_0409 ${b}1056/fairbanks_0226 ${b}1044/fairbanks_1029"
B="${b}1024/fairbanks_1112 ${b}1030/fairbanks_1112 ${b}1023/fairbanks_1105"   # -12 changes nothing there
V="${b}1075/fairbanks_0312 ${b}1004/fairbanks_0312 ${b}1019/fairbanks_0312 ${b}1019/minneapolis_0129 ${b}1063/minneapolis_0129 ${b}1075/minneapolis_0129 ${b}1004/minneapolis_0312 ${b}1004/fairbanks_0129 ${b}1009/fairbanks_0129 ${b}1075/denver_0129 ${b}1027/fairbanks_0319"
if [ "$1" = confirm ] || [ -n "$ARM" ]; then $R --out results/m114_switch/confirm --scenarios $V --arms obsH $ARM; exit; fi
for s in $A; do $R --out results/m114_switch/tune --scenarios $s --arms obsH sw12 sw8; done
for s in $B; do $R --out results/m114_switch/tune --scenarios $s --arms obsH sw8; done
