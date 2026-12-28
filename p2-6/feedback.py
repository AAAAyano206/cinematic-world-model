"""Use the measured split-spoke texture as an anchor for the next exposure duration."""
from pathlib import Path
import sys,json,shutil
import numpy as np
import judge
import split as f
d=f.d;tag=f.name
previous=json.loads((d/'phase5.metrics').read_text())
control=float(sys.argv[4]);light=float(sys.argv[5])
logs=[];best=1e4
for generation in range(2):
    f.name=f'{tag}-{generation}'
    f.run(control,light,1.18)
    file=d/(f.name+'.mp4')
    rec,_=judge.check(file,file.with_suffix('.json'))
    loss=abs(rec['spoke_rms']-42.6)+abs(rec['door_min_corr']-.88)*8
    valid=rec['reverse']==0 and rec['spoke_min_corr']>.90 and rec['angle_max_deg']<.34 and rec['door_min_corr']>.70
    ok=valid and loss<best
    if ok:
        for ext in ['mp4','json']:shutil.copyfile(d/f'{f.name}.{ext}',d/f'{tag}.{ext}')
        previous=rec;best=loss
    logs.append(dict(id=f.name,score=loss,ok=ok,observed=rec))
    control=np.clip(previous['shutter']+.00027*(previous['spoke_rms']-42.6),.00125,.0034)
    light=np.clip(previous['light']+2*(previous['door_min_corr']-.88),.55,1.05)
    (d/f'{tag}-loop.json').write_text(json.dumps(logs,indent=2)+'\n')
    print(f.name,loss,ok,flush=True)
