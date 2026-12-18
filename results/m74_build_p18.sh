#!/bin/bash
# Build p18 (p17 without the 0 C limit on the easy-morning lead) from results/m54_warmup/params/w7.json into results/probes/p18_easy.
set -e; cd "$(dirname "$0")/.."; export PYTHONPATH=.
.venv/bin/python - <<'P'
import json,subprocess,sys,tempfile
P=json.load(open('results/m54_warmup/params/w7.json'))['params']
x={k:P.pop(k) for k in('tracker','flush','warmup')}
with tempfile.NamedTemporaryFile('w',suffix='.json') as f:
    json.dump(P,f);f.flush()
    subprocess.run([sys.executable,'submission/analytical/build.py','--regime',f.name,*sum([[f'--{k}',json.dumps(v)] for k,v in x.items()],[]),'--adapt'],check=True)
P
mkdir -p results/probes/p18_easy; cp submission/analytical/{inference.py,notebook.ipynb} results/probes/p18_easy/
sha256sum results/probes/p18_easy/inference.py
