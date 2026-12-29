"""Measure local contrast against a simultaneous inactive arm, never modify delivery pixels.
All branches are scored in the physical clock (including the late intervention)."""
from pathlib import Path
import cv2 as cv, numpy as np,json,sys
root=Path(__file__).resolve().parents[1]
cv.setNumThreads(1)
ref,active,*others=sys.argv[1:]
config=json.loads((root/'inputs'/(active+'.json')).read_text())
groups=json.loads((root/'ablation/offline.json').read_text())['nominal_token_frames_half_open']
caps={n:cv.VideoCapture(str(root/n/'normal.mp4'),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1]) for n in [ref,active,*others]}
for n in others:
 assert json.loads((root/'inputs'/(n+'.json')).read_text())['events']==config['events']
Y,X=np.mgrid[:24,:42]
rows=[]
for i in range(96):
 frames={n:c.read()[1] for n,c in caps.items()}
 assert all(f.shape==(768,1344,3) for f in frames.values())
 es=[e for e in config['events'] if e['window'][0]<=i<e['window'][1]]
 mask=np.zeros_like(X,dtype=bool)
 for e in es:
  x,y=e['xy'];mask|=(X-x)**2+(Y-y)**2<1.8**2
 data=dict(frame=i,kind=es[0]['kind'] if es else 'early' if i<35 else 'other',cells=int(mask.sum()))
 for name in [active,*others]:
  delta=cv.absdiff(frames[ref],frames[name]).reshape(24,32,42,32,3).mean((1,3,4))
  data[name]={'whole':float(delta.mean()),'out':float(delta[~mask].mean()),'projected':float(delta[mask].mean()) if es else None}
 rows.append(data)
out=dict(reference=ref,physical_windows_for=active,grid=[42,24],radius_cells=1.8,summary={},records=rows)
for k in ['early','wheel','roof']:
 a=[d for d in rows if d['kind']==k]
 out['summary'][k]=dict(frames=len(a))
 for n in [active,*others]:
  out['summary'][k][n]={j:round(float(np.mean([d[n][j] for d in a])),5) for j in a[0][n] if a[0][n][j] is not None}
for c in caps.values():c.release()
print(out['summary'])
(root/'review'/f'{active}-local.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
