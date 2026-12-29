"""Render, decode, independently check change and support, then revise framing."""
import sys,json
from pathlib import Path
import cv2 as cv, numpy as np
import render as r
d=r.d
def measurements(tag):
    t=json.loads((d/(tag+'.json')).read_text())['frames']
    cap=cv.VideoCapture(str(d/(tag+'.mp4')));prev=None;motion=[];paint=[]
    for i,q in enumerate(t):
        ok,img=cap.read();assert ok
        shot=cv.resize(img,(320,180),interpolation=cv.INTER_AREA)
        if i:motion.append(float(cv.absdiff(shot,prev).mean()))
        prev=shot;paint.append(int(cv.countNonZero(cv.inRange(cv.cvtColor(shot,cv.COLOR_BGR2HSV),(0,73,51),(22,255,255)))))
    cap.release()
    edge=max(q['coverage'][-1] for q in t)
    wheel=min(q['coverage'][k] for q in t for k in range(4,8))
    m=np.array([q['coverage'] for q in t])
    visible=float(np.min(m[:,:2]/np.maximum(m[:,2:4],1.)))
    if r.side:
        touch=float(np.median([q['a']['touch'][2] for q in t[208:218]]))
        exposed=sum(q['a'].get('window',{}).get('visible',0)>45 for q in t)
        valid=.46<=touch<=.92 and exposed>14
        change=float(np.clip((touch-.68)*33,-10,10))
    else:
        touch=float(t[205]['edge'])
        exposed=sum(q['b'].get('lip',{}).get('pixels',0)>28 and q['b']['lip']['free'] for q in t)
        valid=-4<=touch<=2 and exposed>=50
        change=float(np.clip((-1-touch)*.62,-5,5))
    framing=edge<2 and visible>.78 and min(paint)>215
    return dict(tag=tag,az=r.az,lens=r.level,edge=edge,wheel=wheel,visibility=visible,copper=min(paint),motion=min(motion),touch=touch,exposed=exposed,framing=bool(framing),contact=bool(valid),step=change,accept=bool(valid and framing and min(motion)>.22))
prefix=r.name;history=[]
for rev in range(4):
    r.name=prefix+'-'+str(rev)
    r.paths=r.rig();r.run()
    grade=measurements(r.name);history.append(grade)
    (d/(prefix+'-audit.json')).write_text(json.dumps(history,indent=2)+'\n')
    if grade['accept']:break
    if not grade['framing']:
        r.level=max(88,int(r.level*(.74 if grade['edge']>10 else .88)))
    if not grade['contact']:
        r.az=round(r.az+grade['step'],2)
    if any(q['lens']==r.level and q['az']==r.az for q in history):break
