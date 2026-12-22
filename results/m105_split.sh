#!/bin/bash
# The rest of m105_cold as three independent parts side by side, 9 workers in all (13 hit the memory guard; finished results are skipped).
cd "$(dirname "$0")/.."
W=3 V="base cmild h2k obsH" bash results/m105_cold.sh & W=3 V="obsM marM" bash results/m105_cold.sh & W=3 V="cw06 cw15" bash results/m105_cold.sh & wait
