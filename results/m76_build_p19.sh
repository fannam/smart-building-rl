#!/bin/bash
# Build p19 (p18 + zone models started from typical values) from results/m54_warmup/params/h1000.json into results/probes/p19_prior.
set -e; cd "$(dirname "$0")/.."; export PYTHONPATH=.
.venv/bin/python - <<'P'
import json,subprocess,sys,tempfile
P=json.load(open('results/m54_warmup/params/h1000.json'))['params']
x={k:P.pop(k) for k in('tracker','flush','warmup')}
with tempfile.NamedTemporaryFile('w',suffix='.json') as f:
    json.dump(P,f);f.flush()
    subprocess.run([sys.executable,'submission/analytical/build.py','--regime',f.name,*sum([[f'--{k}',json.dumps(v)] for k,v in x.items()],[]),'--adapt'],check=True)
P
mkdir -p results/probes/p19_prior; cp submission/analytical/{inference.py,notebook.ipynb} results/probes/p19_prior/
sha256sum results/probes/p19_prior/inference.py
