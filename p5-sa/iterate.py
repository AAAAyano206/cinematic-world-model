"""Optimize a witness camera only. Full decode on each generation, keep rejected trials."""
import json,cv2 as cv,numpy as np
import render as r
from pathlib import Path
name=r.name
def score(path):
 f=json.loads(path.with_suffix('.json').read_text())['frames']
 d=np.array([q['edge']for q in f])
 m=np.array([q['coverage']for q in f])
 support=np.min(m[:,:2]/m[:,2:4])
 n=round(r.events[0]['t']*120)
 v=cv.VideoCapture(str(path));prev=None;deltas=[];color=[]
 for frame in range(480):
    ok,a=v.read();assert ok
    a=cv.resize(a,(320,180),interpolation=cv.INTER_AREA)
    color.append(cv.countNonZero(cv.inRange(cv.cvtColor(a,cv.COLOR_BGR2HSV),(0,74,48),(22,255,255))))
    grey=cv.cvtColor(a,cv.COLOR_BGR2GRAY)
    if prev is not None:deltas.append(cv.absdiff(grey,prev).mean())
    prev=grey
 v.release()
 error=np.median(d[n-1:n+2])+5
 guard=bool(min(color)>350 and min(deltas)>.32 and support>.91 and m[:,-1].max()<1 and d[0]>15 and d[-1]>55)
 return dict(tag=r.name,angle=r.az,event_frame=n,edge=float(error-5),min_edge=float(d.min()),color=min(color),delta=min(deltas),support=float(support),error=float(error),guard=guard,accept=bool(guard and abs(error)<=4))
history=[]
for j in range(4):
 r.name=f'{name}-{j}'
 r.paths=r.rig()
 r.run()
 v=score(r.d/(r.name+'.mp4'))
 history.append(v)
 (r.d/(name+'-loop.json')).write_text(json.dumps(history,indent=2)+'\n')
 if v['accept']:break
 slope=2.3
 if len(history)>1:
    z=history[-2];slope=np.clip((v['edge']-z['edge'])/(v['angle']-z['angle']),.6,5)
 next_angle=round(float(np.clip(r.az-np.clip(v['error']/slope,-18,18),114.,156.)),2)
 if next_angle in [x['angle']for x in history]:break
 r.az=next_angle
