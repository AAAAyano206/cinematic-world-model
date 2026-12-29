"""Recompute the promotion path, refusing to reuse a child trained on a rejected parent."""
from pathlib import Path
import json
base=Path('out')
d=json.loads((base/'invalid.json').read_text())
parent='splat1'
for row in d['history']:
    assert row['parent']==parent
    def read(k):
        score=json.loads((base/'dev'/(k+'.json')).read_text())
        assert score['group']==1 and score['width']==768
        return score
    b=read(parent);a=read(row['name'])
    assert set(a['values'])==set(b['values']) and len(a['values'])==12
    a,b=a['mean'],b['mean']
    neg=[k for k in ('wheel','glass','shell','other')if a[k]>b[k]]
    ok=not neg and a['psnr']>b['psnr'] and a['sparse']<=b['sparse']+1e-7
    row.update(before=b,after=a,regressed=neg,accepted=ok)
    if ok:parent=row['name']
d['selected']=parent
(base/'revised.json').write_text(json.dumps(d,indent=2)+'\n')
print(parent)
