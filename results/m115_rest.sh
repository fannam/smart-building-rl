#!/bin/bash
# Dec 23: the rest of the kit where the new empty-day rule can act (scenarios with an empty weekday), 30 days: what does waiting longer on holidays cost?
cd "$(dirname "$0")/.."; while pgrep -f 'm115_seeds.sh|run m115_empty/seed' >/dev/null; do sleep 5; done
S="$(cat results/m115_empty/rest.txt)" bash results/m115_empty.sh
