#!/bin/bash
# Build p17 (p16 + neighbour-aware tracker + shorter lead on mild mornings) from results/m54_warmup/params/w6.json into results/probes/p17_neighbors.
set -e; cd "$(dirname "$0")/.."; export PYTHONPATH=.
.venv/bin/python - <<'P'
import json,subprocess,sys,tempfile
P=json.load(open('results/m54_warmup/params/w6.json'))['params']
x={k:P.pop(k) for k in('tracker','flush','warmup')}
with tempfile.NamedTemporaryFile('w',suffix='.json') as f:
    json.dump(P,f);f.flush()
    subprocess.run([sys.executable,'submission/analytical/build.py','--regime',f.name,*sum([[f'--{k}',json.dumps(v)] for k,v in x.items()],[]),'--adapt'],check=True)
P
mkdir -p results/probes/p17_neighbors; cp submission/analytical/{inference.py,notebook.ipynb} results/probes/p17_neighbors/
sha256sum results/probes/p17_neighbors/inference.py
