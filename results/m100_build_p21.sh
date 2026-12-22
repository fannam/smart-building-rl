#!/bin/bash
# Build p21 (p20 + cooling ramp ending 1 step before the start) from results/m100_hot/params/p21.json into results/probes/p21_cool.
set -e; cd "$(dirname "$0")/.."; export PYTHONPATH=.
.venv/bin/python - <<'P'
import json,subprocess,sys,tempfile
P=json.load(open('results/m100_hot/params/p21.json'))['params']
x={k:P.pop(k) for k in('tracker','flush','warmup')}
with tempfile.NamedTemporaryFile('w',suffix='.json') as f:
    json.dump(P,f);f.flush()
    subprocess.run([sys.executable,'submission/analytical/build.py','--regime',f.name,*sum([[f'--{k}',json.dumps(v)] for k,v in x.items()],[]),'--adapt'],check=True)
P
mkdir -p results/probes/p21_cool; cp submission/analytical/{inference.py,notebook.ipynb} results/probes/p21_cool/
sha256sum results/probes/p21_cool/inference.py
