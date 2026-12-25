#!/bin/bash
# Build a SeasonHBD parameter file into a probe folder; submission/ is put back to what it was.   bash results/m118_build_p24.sh PARAMS.json OUT_DIR
set -e; IN=$(realpath "$1"); OUT=$(realpath -m "$2"); cd "$(dirname "$0")/.."; export PYTHONPATH=.
K=$(mktemp -d); cp submission/analytical/{inference.py,notebook.ipynb} "$K"/; trap 'cp "$K"/{inference.py,notebook.ipynb} submission/analytical/; rm -r "$K"' EXIT
.venv/bin/python - "$IN" <<'P'
import json,subprocess,sys,tempfile
P=json.load(open(sys.argv[1]))['params']
x={k:P.pop(k) for k in('tracker','flush','warmup')}; s={k:P.pop(k) for k in('warm','reset') if k in P}
if s: x['season']=s
with tempfile.NamedTemporaryFile('w',suffix='.json') as f:
    json.dump(P,f);f.flush()
    subprocess.run([sys.executable,'submission/analytical/build.py','--regime',f.name,*sum([[f'--{k}',json.dumps(v)] for k,v in x.items()],[]),'--adapt'],check=True)
P
mkdir -p "$OUT"; cp submission/analytical/{inference.py,notebook.ipynb} "$OUT"/; sha256sum "$OUT"/inference.py
