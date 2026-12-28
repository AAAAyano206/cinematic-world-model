"""Retrospective regression audit. Never choose per-test winners using held-out pixels."""
from pathlib import Path
import json
base=Path(__file__).resolve().parent
test=json.loads((base/'results/reserve.json').read_text())
assert len(test)==6 and not set(test).intersection(json.loads((base/'regions.json').read_text())['holdout'])
result={}
for key in ('fixed','selective'):
    diff={k:round(e[key]-e['closest'],4) for k,e in test.items()}
    better=[k for k,v in diff.items() if v<0]
    worse=[k for k,v in diff.items() if v>0]
    result[key]=dict(delta=diff,better=better,worse=worse,accept=bool(better and not worse))
print(json.dumps(result,indent=2))
