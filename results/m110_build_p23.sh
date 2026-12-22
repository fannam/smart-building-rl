#!/bin/bash
# Build p23 (p22 + H2's observer constants in the deep-cold set) from results/m105_cold/params/obsH.json into results/probes/p23_coldobs; submission/ is put back to what it was.
set -e; cd "$(dirname "$0")/.."; export PYTHONPATH=.
K=$(mktemp -d); cp submission/analytical/{inference.py,notebook.ipynb} "$K"/; trap 'cp "$K"/{inference.py,notebook.ipynb} submission/analytical/; rm -r "$K"' EXIT
.venv/bin/python - <<'P'
import json,subprocess,sys,tempfile
P=json.load(open('results/m105_cold/params/obsH.json'))['params']
x={k:P.pop(k) for k in('tracker','flush','warmup')}
with tempfile.NamedTemporaryFile('w',suffix='.json') as f:
    json.dump(P,f);f.flush()
    subprocess.run([sys.executable,'submission/analytical/build.py','--regime',f.name,*sum([[f'--{k}',json.dumps(v)] for k,v in x.items()],[]),'--adapt'],check=True)
P
mkdir -p results/probes/p23_coldobs; cp submission/analytical/{inference.py,notebook.ipynb} results/probes/p23_coldobs/
sha256sum results/probes/p23_coldobs/inference.py
