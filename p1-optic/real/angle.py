"""Predetermined 15 degree source lock evaluated on additional, unseen photo pixels."""
from register_capture import read_camera,polygon_mask,read_obj,isolate_vehicle,rasterize,transfer
from pathlib import Path
import cv2 as cv, numpy as np,json,sys,hashlib
cv.setNumThreads(1)
base=Path(__file__).resolve().parent
cfg=json.loads((base/'regions.json').read_text())
orig,new,unseen,out=map(Path,sys.argv[1:])
add=[i['name'][6:11] for i in json.loads((base/'selection.json').read_text())]
train=list(cfg['source'])
test=sorted(p.stem[6:] for p in unseen.glob('frame_*.jpg'))
assert len(test)==6 and not set(train+add+list(cfg['holdout'])) & set(test)
C={p.stem[6:]:read_camera(p,480) for d in [orig,new] for p in d.glob('frame_*.jpg') if p.stem[6:] in train+add}
M={n:polygon_mask(C[n],poly,cfg['size']) for n,poly in cfg['source'].items()}
X,F=read_obj(orig/'export.obj')
crop,_=isolate_vehicle(X,F,[C[n] for n in train],M)
assert len(crop)==15096
Z={n:rasterize(X,F,C[n]) for n in train+add}
for n in add:M[n]=np.isfinite(rasterize(X,crop,C[n])).astype(np.uint8)
result={};rows=[]
for n in test:
    path=unseen/('frame_'+n+'.jpg')
    cam=read_camera(path,480);td=rasterize(X,crop,cam)
    def render(group):return transfer(cam,td,[C[v] for v in group],Z,{v:M[v] for v in group})
    a,ma=render(train);b,mb=render(train+add)
    frozen=b.copy();frozen[ma>=0]=a[ma>=0]
    y,x=np.where(ma>=0)
    xyz=np.array([x,y,np.ones(len(x))]).T@np.linalg.inv(cam.k).T*td[y,x,None]
    T=np.linalg.inv(cam.w2c);world=xyz@T[:3,:3].T+T[:3,3]
    def unit(v):return v/np.linalg.norm(v,axis=1)[:,None]
    rays=unit(np.array([C[i].c2w_ar[:3,3] for i in train])[ma[y,x]]-world)
    lock=(rays*unit(cam.c2w_ar[:3,3]-world)).sum(1)>=np.cos(np.deg2rad(15))
    selective=b.copy();selective[y[lock],x[lock]]=a[y[lock],x[lock]]
    valid=mb>=0
    def err(v):return round(float(np.mean((v[valid].astype(float)-cam.image[valid])**2)**.5),4)
    result[n]=dict(visible=int(valid.sum()),locked=int(lock.sum()),closest=err(b),fixed=err(frozen),selective=err(selective),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    rows.append(np.hstack([cam.image,b,frozen,selective]))
print(result,flush=True)
(out/'reserve.json').write_text(json.dumps(result,indent=2)+'\n')
cv.imwrite(str(out/'reserve.jpg'),np.vstack(rows))
