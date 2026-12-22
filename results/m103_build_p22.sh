#!/bin/bash
# Build p22 (p21 + release certainty 0.90, mht.delta 0.10) from results/m101_seeds/params/d10.json into results/probes/p22_sure90.
set -e; cd "$(dirname "$0")/.."; export PYTHONPATH=.
.venv/bin/python - <<'P'
import json,subprocess,sys,tempfile
P=json.load(open('results/m101_seeds/params/d10.json'))['params']
x={k:P.pop(k) for k in('tracker','flush','warmup')}
with tempfile.NamedTemporaryFile('w',suffix='.json') as f:
    json.dump(P,f);f.flush()
    subprocess.run([sys.executable,'submission/analytical/build.py','--regime',f.name,*sum([[f'--{k}',json.dumps(v)] for k,v in x.items()],[]),'--adapt'],check=True)
P
mkdir -p results/probes/p22_sure90; cp submission/analytical/{inference.py,notebook.ipynb} results/probes/p22_sure90/
sha256sum results/probes/p22_sure90/inference.py
