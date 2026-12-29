"""Second batch. Pick by development loss only, then measure on fresh groups."""
from predict import *
from score import stat,events
@t.no_grad()
def rollout():
    t.set_num_threads(5)
    raw=np.load('challenge.npz');h,p=[t.tensor(raw[k]) for k in ('h','p')]
    data={};meta={}
    for method,files in [('first',[Path('../out/factor32.pt')]),('wide',sorted(Path('out').glob('wide*.pt'))),('split',sorted(Path('out').glob('split*.pt')))]:
        candidates=[]
        for path in files:
            ck=t.load(path,map_location='cpu',weights_only=True)
            model=Net(ck['mode']);model.load_state_dict(ck.pop('net'));model.eval()
            ck.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            candidates.append((ck['score'],path.stem))
            meta[path.stem]=ck
            yy=[]
            for hist,props in zip(h.split(64),p.split(64)):
                a,ev=model(hist,props)
                y=t.cat([t.cat([hist,t.zeros(len(hist),8,3)],2),t.cat([a,ev.sigmoid()],2)],1)
                yy.append(y.numpy())
            data[path.stem]=np.concatenate(yy)
        meta[method]=min(candidates)[1]
    Path('blind.json').write_text(json.dumps(meta,indent=2))
    return data,meta
def measure(data,meta):
    test=np.load('hold.npz');x=test['s'];p=test['p']
    train=np.load('fit.npz');q=train['p'][64:]
    idx=np.linalg.norm((p[:,None]-q)/[.0145,.075,11000,4000,.1],axis=-1).argmin(axis=1)
    near=train['s'][64+idx].copy();near[:,:,25:]=events(near);data['nearest']=near
    # Explicit clock-only baseline selects a mean template for the known curb flag.
    clock=train['s'][64:].reshape(-1,2,480,28)
    avg=clock.mean(0);avg[:,:,25:]=events(clock.reshape(-1,480,28)).reshape(-1,2,480,3).mean(0)
    data['clock']=avg[p[:,4].astype(int)]
    report={}
    for name,g in [('inside',slice(0,224)),('outside',slice(224,None))]:
        report[name]={k:stat(x[g],v[g]) for k,v in data.items()}
        for k in ['first','wide','split','nearest','clock']:
            m=report[name][meta.get(k,k)]
            print(name,meta.get(k,k),*[round(float(m[v]),4) for v in ['a_m','roll_deg','end_deg','wrong_end','true_inverted','pred_inverted','roof_peak_mm','off_load_sequences']])
    worst=225+2*int(np.abs(x[225::2,-1,5]-data[meta['split']][225::2,-1,5]).argmax())
    report['worst']=int(test['g'][worst])
    rows=[0,1,worst]
    show={k:data[meta[k]][rows] for k in ('first','wide','split')}
    np.savez_compressed('display.npz',teacher=x[rows],**show)
    Path('scores.json').write_text(json.dumps(report,indent=2,default=lambda x:x.item()))
if __name__=='__main__':measure(*rollout())
