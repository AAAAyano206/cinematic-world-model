"""Predict on a file with only history + known parameters. No engine or future arrays."""
import numpy as np,torch as t,hashlib,json
from train import Net
from pathlib import Path

@t.no_grad()
def run(name):
    raw=np.load(name+'.npz')
    h,p=[t.tensor(raw[k]) for k in ('h','p')]
    assert h.shape==(len(p),8,25) and p.shape[1]==5
    t.set_num_threads(4)
    report={};data={}
    for m in ['flat','graph','memory','factor']:
        pool=[]
        for path in sorted(Path('out').glob(m+'*.pt')):
            ck=t.load(path,map_location='cpu',weights_only=True)
            assert ck['mode']==m
            model=Net(m)
            model.load_state_dict(ck.pop('net'));model.eval()
            # Intervention check: hold steering fixed, invert roof parameters.
            changed=p.clone()
            changed[:,1:4]=2*model.cent[1:4]-p[:,1:4]
            y,evt=model(t.cat([h,h]),t.cat([p,changed]))
            a,b=y.chunk(2);ev=evt[:len(p)]
            ck.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      material_shift_2s_m=float((a[:,:232,:3]-b[:,:232,:3]).norm(dim=2).max()))
            report[path.stem]=ck
            seq=t.cat([t.cat([h,t.zeros(len(p),8,3)],2),t.cat([a,ev.sigmoid()],2)],1).numpy()
            data[path.stem]=seq
            pool.append((ck['score'],path.stem))
        key=min(pool)[1];report[m]=key
    Path(name+'.json').write_text(json.dumps(report,indent=2))
    print({m:report[m] for m in ['flat','graph','memory','factor']})
    np.savez_compressed(name+'-pred',**data)
if __name__=='__main__':
    import sys
    run(sys.argv[1])
