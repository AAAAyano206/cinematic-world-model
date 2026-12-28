"""Closed-loop exposure and framing search. Keep every failed candidate."""
import json,sys,shutil
import numpy as np
import render as f,measure
tag=f.name
ledger=[];best=1e6;champ=None
for trial in range(4):
 f.name=f'{tag}-{trial}'
 if trial or not (f.d/(f.name+'.mp4')).exists():f.run()
 a=measure.check(f.d/(f.name+'.mp4'))
 # Match spoke texture with the same R115 wheel remapped in the short exposure control.
 cost=abs(a['rms']-38.3)+max(.96-a['min_corr'],0)*50+max(a['max_cond']-2.15,0)*10
 keep=bool(a['valid'] and cost<best)
 if keep:best=cost;champ=f.name
 ledger.append(dict(id=f.name,cost=cost,retain=keep,winner=champ,measure=a))
 (f.d/(tag+'-loop.json')).write_text(json.dumps(ledger,indent=2)+'\n')
 print(f.name,cost,keep,flush=True)
 if keep and cost<.85 and a['min_corr']>.94:break
 # Vary one control per step. Never trade a continuity failure for sharper spokes.
 if a['max_cond']>2.15 or a['border_px']<30:
    f.gain*=.76
 else:
    f.exposure=float(np.clip(f.exposure*np.clip(np.exp(.104*(a['rms']-38.3)),.40,1.50),.00079,.0047))
assert champ
for ext in ('.json','.mp4'):shutil.copyfile(f.d/(champ+ext),f.d/(tag+ext))
