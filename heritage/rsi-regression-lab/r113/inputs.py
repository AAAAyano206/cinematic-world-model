"""Export only support geometry and non-hub cues to the training job."""
from pathlib import Path
import json
d=Path(__file__).resolve().parent
m=json.loads((d.parent/'rig/bundle.json').read_text())['cases'][-2]
assert m['hold']==36
obs=json.loads((d.parent/'landmarks/points.json').read_text())
data=dict(shape=m['structure'],cues={i:{k:v for k,v in obs[i].items()if 'hub'not in k}for i in ('3','6')})
(d/'public-input.json').write_text(json.dumps(data,indent=2)+'\n')
