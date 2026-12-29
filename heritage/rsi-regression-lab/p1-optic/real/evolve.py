"""Sequential extra views, fixed vehicle mesh. Blind image evaluation only after source choice."""
from register_capture import *
import sys
cv2.setNumThreads(1)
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
for n in add:
    M[n]=np.isfinite(rasterize(X,crop,C[n])).astype(np.uint8)
T={n:rasterize(X,crop,C[n]) for n in test}
report=[];base={};final={}
for k in range(5):
    names=train+add[:k];result={}
    for n in test:
        pred,sel=transfer(C[n],T[n],[C[v] for v in names],Z,{v:M[v] for v in names})
        row,measure=section(C[n],T[n],pred,sel,M.get(n),names)
        if k==0:base[n]=(pred,sel>=0)
        if k==4:final[n]=pred
        if n in M:
            shared=base[n][1] & (sel>=0) & M[n].astype(bool)
            def rmse(y):return round(float(np.mean((y[shared].astype(float)-C[n].image[shared])**2)**.5),3)
            measure['shared_baseline_rmse']=rmse(base[n][0])
            measure['shared_result_rmse']=rmse(pred)
        result[n]=measure
    report.append(dict(sources=names,holdout=result))
    print(k,[(n,round(v['reference_color_coverage']*100,1),v['shared_result_rmse']) for n,v in result.items() if n in M],flush=True)
(out/'growth.json').write_text(json.dumps(report,indent=2)+'\n')
cv2.imwrite(str(out/'review.jpg'),np.vstack([np.hstack([C[n].image,base[n][0],final[n]]) for n in test]))
