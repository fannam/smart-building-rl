#!/bin/bash
# Build p20 (p19 + last comfort step left unconditioned) from results/m54_warmup/params/n_eos.json into results/probes/p20_eos.
set -e; cd "$(dirname "$0")/.."; export PYTHONPATH=.
.venv/bin/python - <<'P'
import json,subprocess,sys,tempfile
P=json.load(open('results/m54_warmup/params/n_eos.json'))['params']
x={k:P.pop(k) for k in('tracker','flush','warmup')}
with tempfile.NamedTemporaryFile('w',suffix='.json') as f:
    json.dump(P,f);f.flush()
    subprocess.run([sys.executable,'submission/analytical/build.py','--regime',f.name,*sum([[f'--{k}',json.dumps(v)] for k,v in x.items()],[]),'--adapt'],check=True)
P
mkdir -p results/probes/p20_eos; cp submission/analytical/{inference.py,notebook.ipynb} results/probes/p20_eos/
sha256sum results/probes/p20_eos/inference.py
