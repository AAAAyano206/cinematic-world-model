"""Compare spoke texture to simulated rotation, reject obscured samples; also check decoded copper support."""
from pathlib import Path
import cv2 as cv,numpy as np,sys,hashlib,json
cv.setNumThreads(1)
def read(f):
 j=json.loads(f.with_suffix('.json').read_text())
 v=cv.VideoCapture(str(f));assert int(v.get(7))==480 and round(v.get(5))==120
 frames=j.pop('frames');assert len(frames)==480
 t=np.arange(256)*np.pi/128
 chart=np.stack([np.cos(t),np.sin(t)])[:,None,:]*np.linspace(.26,.69,9)[:,None]
 refs={};vals={};prev=None;motion=[];orange=[];sheet=[];edges=[]
 for i,m in enumerate(frames):
    ok,img=v.read();assert ok
    if i in (0,130,204,224,292,479):sheet.append(cv.resize(img,(464,261),interpolation=3))
    gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    f2=cv.resize(img,(320,180),interpolation=3)
    if i:motion.append(cv.absdiff(prev,f2).mean())
    prev=f2
    orange.append(cv.countNonZero(cv.inRange(cv.cvtColor(f2,cv.COLOR_BGR2HSV),(0,73,51),(22,255,255))))
    st=m['coverage'];edges.append(st[-1])
    for n,k in enumerate(('a','b')):
        for l,w in enumerate(m[k]['wheels']):
            key=k+str(l)
            if st[4+2*n+l]<.985:continue
            theta=w['phase'];c=np.cos(theta);s=np.sin(theta)
            uv=np.einsum('ij,jkl->ikl',np.array(w['axes'])@np.array([[c,s],[-s,c]]),chart)
            x,y=w['hub'];pix=cv.remap(gray,np.float32(x+uv[0]),np.float32(y+uv[1]),1).astype(float)
            pix-=pix.mean(1,keepdims=True);pix/=max(np.linalg.norm(pix),1)
            if key not in refs:refs[key]=pix
            vals.setdefault(key,[]).append((pix*refs[key]).sum())
 v.release()
 cov=np.array([p['coverage']for p in frames])
 a=cov[:,:2]/np.maximum(cov[:,2:4],1.e-6)
 j.update(name=f.stem,frames=480,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),min_visible=a.min(0).tolist(),min_visible_frame=a.argmin(0).tolist(),copper_min_px=min(orange),min_motion=float(min(motion)),max_motion=float(max(motion)),edge_px_max=max(edges),wheel_alignment={k:dict(samples=len(u),median=float(np.median(u)),p05=float(np.percentile(u,5))) for k,u in vals.items()})
 if frames[0].get('edge') is not None:
    g=[v['edge']for v in frames];j['screen_gap']=[g[0],min(g),g.index(min(g)),g[-1]]
 print(f.stem, np.round(j['min_visible'],2),round(float(max(edges)),1),min(orange),*[round(v['median'],2) for v in j['wheel_alignment'].values()],j.get('screen_gap',''),flush=True)
 f.with_suffix('.metrics').write_text(json.dumps(j,indent=2)+'\n')
 cv.imwrite(str(f.with_suffix('.jpg')),np.vstack([np.hstack(sheet[:3]),np.hstack(sheet[3:])]),[1,95])
if __name__=='__main__':
 for f in sys.argv[1:]:read(Path(f))
