"""Ablation: retain visible source texels, permit new cameras to fill only previously unseen rays."""
import json,sys,cv2 as cv,numpy as np
from pathlib import Path
from register_capture import read_camera,read_obj,isolate_vehicle,polygon_mask,rasterize,transfer
cv.setNumThreads(1)
root=Path(__file__).resolve().parent
cfg=json.loads((root/'regions.json').read_text())
orig,extra,new,out=map(Path,sys.argv[1:])
out.mkdir(exist_ok=True)
add=[i['name'][6:11] for i in json.loads((new/'selection.json').read_text())]
train=list(cfg['source']);test=list(cfg['holdout'])
assert not set(train+add)&set(test) and len(set(train+add))==8
C={p.stem[6:]:read_camera(p,480) for d in [orig,extra,new] for p in d.glob('frame_*.jpg')}
M={n:polygon_mask(C[n],poly,cfg['size']) for n,poly in {**cfg['source'],**cfg['holdout']}.items() if poly}
X,F=read_obj(orig/'export.obj')
crop,plane=isolate_vehicle(X,F,[C[n] for n in train],M)
assert len(crop)==15096
Z={n:rasterize(X,F,C[n]) for n in train+add}
for n in add:M[n]=np.isfinite(rasterize(X,crop,C[n])).astype(np.uint8)
history={};rows=[]
for n in test:
    td=rasterize(X,crop,C[n])
    def render(group):return transfer(C[n],td,[C[v] for v in group],Z,{v:M[v] for v in group})
    a,ma=render(train);b,mb=render(train+add)
    c=b.copy();c[ma>=0]=a[ma>=0]
    assert np.array_equal(c[ma>=0],a[ma>=0])
    region=M[n].astype(bool) if n in M else np.isfinite(td)
    fresh=region&(ma<0)&(mb>=0)
    def rmse(img,m):
        if not m.any():return None
        return round(float(np.mean((img[m].astype(float)-C[n].image[m])**2)**.5),3)
    history[n]=dict(region='proxy' if n not in M else 'outline',pixels=int(region.sum()),added=int(fresh.sum()),new_rmse=rmse(c,fresh),old_changed=int(np.any((a!=c)&(ma>=0)[:,:,None],axis=2).sum()),updated_rmse=rmse(b,region&(mb>=0)),locked_rmse=rmse(c,region&(mb>=0)),initial_coverage=float((region&(ma>=0)).sum()/region.sum()),final_coverage=float((region&(mb>=0)).sum()/region.sum()))
    rows.append(np.hstack([C[n].image,a,b,c]))
(out/'freeze.json').write_text(json.dumps(history,indent=2)+'\n')
cv.imwrite(str(out/'freeze.jpg'),np.vstack(rows))
