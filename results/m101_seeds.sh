#!/bin/bash
# Dec 21: evaluation on two new occupancy draws (seeds 202, 303; the policies never see the seed), 6 kit scenarios, Sun-Tue.
# p12 / p17 / p21 as built: are the gains real? p21 with less caution in the tracker (delta 0.05 / 0.10, no suspect band): does it pay?
cd "$(dirname "$0")/.."; C=sbx.analytical.controller.hbd_warmup:WarmupHBD@results/m101_seeds/params
one() { s=$1; ev() { .venv/bin/python -m sbx.evaluate --workers 3 --steps 864 --scenario-root "$PWD/results/seed$s/scenarios" "$@"; }
  for p in p21_cool p17_neighbors p12_mht_cold; do ev --run m101_seed$s/$p --policies results.probes.$p.inference:SafePolicy; done
  ev --run m101_seed$s/var --policies $C/d05.json $C/d10.json $C/nosus.json; }
one 202 & one 303 & wait
