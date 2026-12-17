#!/bin/bash
# Dec 16: AdaptiveHBD (plant constants checked online) vs WarmupHBD s1 on the stress suite, 7 d.
cd "$(dirname "$0")/.."; R=$PWD/results/stress/scenarios
A=sbx.analytical.controller.hbd_adaptive:AdaptiveHBD@results/m54_warmup/params/adapt.json
W=sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m54_warmup/params/s1.json
.venv/bin/python -m sbx.evaluate --policies $A $W --scenario-root $R --scenarios 'wat05_*/*' 'wat06_*/*' 'wat2_*/*' 'rec5_*/*' 'vav4_*/*' 'base_*/*' \
  --steps 2016 --workers 3 --run m58_stress
