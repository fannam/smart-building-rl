#!/bin/bash
# Stress suite: h2mild on all 48 variants (10 workers) + informed references (6 workers), 7 days each.
cd "$(dirname "$0")/../.."
R=$PWD/results/stress/scenarios
python -m sbx.evaluate --policies sbx.analytical.controller.hbd_regime:RegimeHBD@results/m6_regime/params/regime_h2_mild.json \
  --scenario-root $R --steps 2016 --workers 10 --run m12_stress > results/m12_stress_plain.log 2>&1 &
for v in wat05 wat2 fan6 rec5; do
  python -m sbx.evaluate --policies sbx.analytical.controller.hbd_informed:InformedRegimeHBD@results/stress/informed_$v.json \
    --scenario-root $R --scenarios "${v}_*/*" --steps 2016 --workers 6 --run m12_stress >> results/m12_stress_informed.log 2>&1
done
wait
touch results/m12_stress.done
