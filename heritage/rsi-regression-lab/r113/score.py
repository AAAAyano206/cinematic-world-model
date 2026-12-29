from pathlib import Path
import numpy as np,json
d=Path(__file__).resolve().parent
old=json.loads((d.parent/'rig/bundle.json').read_text())['cases']
p=json.loads((d.parent/'landmarks/points.json').read_text())
truth=np.array([[p[i][s+k+'_hub']for k in 'fr']for i,s in zip('36','lr')])
record=[]
files=sorted(d.glob('run-*.json'))
assert len(files)==5
raw=[json.loads(f.read_text())for f in files]
for j in (0,1):
    q=[x['fits'][j]for x in raw]
    estimates=np.array([v['xy']for v in q])
    pred=np.median(estimates,0)
    error=np.linalg.norm(pred-truth,axis=2)
    initial=np.array([[old[5+j]['views'][i]['err'][s+k+'_hub']for k in 'fr']for i,s in zip('36','lr')])
    real=np.linalg.norm(estimates-truth,axis=3)
    print(j,initial.round(2),error.round(2),[len(x['sim_dev'])-1 for x in q],real.mean((1,2)))
    record.append(dict(no_ground=bool(j),camera_only=initial.tolist(),xy=pred.tolist(),recursive=error.tolist(),by_seed=real.tolist(),promoted=[len(x['sim_dev'])-1 for x in q],accepted=bool(error.mean()<initial.mean()and error.max()<initial.max())))
(d/'verdict.json').write_text(json.dumps(record,indent=2)+'\n')
