"""Read back a complete take. Optimize the angle using silhouette distance and decoded visibility."""
from pathlib import Path
import json,sys,math
import cv2 as c,numpy as np
import render as r
d=r.d;tag=r.name
def grade(path):
 meta=json.loads(path.with_suffix('.json').read_text());frames=meta['frames']
 cap=c.VideoCapture(str(path));edge=np.array([p['edge'] for p in frames])
 t0=r.peak if r.events else int(np.argmin(edge))
 cov=np.array([p['coverage'] for p in frames])
 percentages=(cov[:,:2]/cov[:,2:4]).min(0)
 copper=[];delta=[];last=None
 for i in range(480):
    ok,f=cap.read();assert ok
    f=c.resize(f,(640,360),interpolation=c.INTER_AREA)
    grey=c.cvtColor(f,c.COLOR_BGR2GRAY)
    if last is not None:delta.append(float(c.absdiff(grey,last).mean()))
    last=grey
    mask=c.inRange(c.cvtColor(f,c.COLOR_BGR2HSV),(1,72,42),(23,255,254))
    copper.append(int(c.countNonZero(mask)))
 cap.release()
 match=float(np.median(edge[t0-1:t0+2]));closest=float(edge.min())
 target=-8. if r.events else 14.
 reliable=min(copper)>350 and min(delta)>.32 and min(percentages)>.87 and max(cov[:,-1])<1
 residual=match-target if r.events else closest-target
 score=abs(residual)+max(0,15-edge[0])+max(0,22-edge[-1])+100*(not reliable)
 ok=bool(reliable and abs(residual)<6 and edge[0]>12 and edge[-1]>20)
 return dict(azimuth=r.az,eye_m=r.height,at_event=match,min_edge=closest,min_frame=int(edge.argmin()),start=float(edge[0]),end=float(edge[-1]),min_show=percentages.tolist(),bronze_px_min=min(copper),grey_delta_min=min(delta),residual=residual,loss=float(score),pass_image_proxy=ok)
trials=[];best=math.inf
for j in range(4):
 r.name=f'{tag}-{j}';r.paths=r.rig();r.run()
 a=grade(d/(r.name+'.mp4'))
 a.update(name=r.name,improved=bool(a['loss']<best))
 trials.append(a);best=min(best,a['loss'])
 (d/(tag+'-loop.json')).write_text(json.dumps(trials,indent=2)+'\n');print(r.name,a['residual'],a['loss'],flush=True)
 if a['pass_image_proxy']:break
 # Secant update on the measured clearance. Bounded for the calibrated rear-quarter sector.
 gradient=1.25
 if len(trials)>1:
    p=trials[-2]
    if abs(r.az-p['azimuth'])>.01:gradient=max(.7,(a['residual']-p['residual'])/(r.az-p['azimuth']))
 proposed=np.clip(r.az-np.clip(a['residual']/gradient,-14,14),114.,153.)
 if abs(r.az-proposed)<.25:break
 r.az=float(proposed)
