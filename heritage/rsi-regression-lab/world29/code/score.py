"""Pose, memory, event and intervention scores. All are destructive vetoes, never aesthetic approval."""
import numpy as np,json,sys
from pathlib import Path
T=np.array([250,1000,500])
def events(x):return x[:,:,25:]>T
def deg(x):return abs(np.rad2deg(x))
def stat(x,y):
    hit=events(x);pred=y[:,:,25:]>.5
    err=abs(x[:,:,0:25]-y[:,:,:25])
    d=err[:,8:]
    roll=deg(d[:,:,5])
    ep=hit.any(axis=1)&pred.any(axis=1)
    onset=abs(hit.argmax(axis=1)-pred.argmax(axis=1))
    onset=np.where(ep,onset,0)
    diff=np.diff(y[:,:,20:25],axis=1)>.00001
    actual=np.concatenate([hit[:,:-1,:1],np.repeat(hit[:,:-1,2:],4,2)],2)
    def flip(z):return deg(z[:,-1,5])>150
    return dict(a_m=np.linalg.norm(d[:,:,:3],axis=-1).mean(),b_m=np.linalg.norm(d[:,:,10:13],axis=-1).mean(),
        roll_deg=roll.mean(),curb_roll_deg=roll[1::2].mean(),end_deg=roll[1::2,-1].mean(),
        wrong_end=(flip(x)!=flip(y)).sum(),true_inverted=flip(x).sum(),pred_inverted=flip(y).sum(),
        false_no_curb=(deg(y[::2,:,5]).max(axis=1)>90).sum(),
        memory_mm=1000*d[:,:,20:].mean(),roof_peak_mm=1000*abs(x[1::2,:,21:25].max((1,2))-y[1::2,:,21:25].max((1,2))).mean(),
        door_after_1_6_mm=1000*abs(y[:,192:,20]-y[:,192:193,20]).max(),
        off_load_sequences=(diff&~actual).any((1,2)).sum(),early_roof=((y[:,:,21:25].max(-1)>.0001)&(hit[:,:,2].cumsum(1)==0)).any(1).sum(),
        no_roof_crush=((x[:,:,21:25].max((1,2))>.001)&(y[:,:,21:25].max((1,2))<.0001)).sum(),
        onset_mae=(onset.sum(0)/np.maximum(1,ep.sum(0))).tolist(),missing=((~pred.any(1))&hit.any(1)).sum(0).tolist(),
        spurious=((~hit.any(1))&pred.any(1)).sum(0).tolist(),event_f1=(2*(hit&pred).sum((0,1))/np.maximum(1,hit.sum((0,1))+pred.sum((0,1)))).tolist(),
        precursor_m=np.linalg.norm(y[1::2,:180,:3]-y[::2,:180,:3],axis=2).max())
def main(name):
    dev=name=='validation'
    fit=np.load('fit.npz');z=fit if dev else np.load('hold.npz')
    n=64 if dev else 48
    x,p=z['s'][:n],z['p'][:n]
    j=json.loads(Path(name+'.json').read_text())
    f=np.load(name+'-pred.npz')
    pred={m:f[k] for m,k in j.items() if type(k)==str}
    v=(x[:,7:8,:20]-x[:,0:1,:20])/7
    const=np.zeros_like(x);const[:,:8]=x[:,:8]
    const[:,8:,:20]=x[:,7:8,:20]+v*np.arange(1,473)[None,:,None]
    pred['inertia']=const
    idx=np.linalg.norm((p[:,None]-fit['p'][None,64:])/[.0065,.075,11000,4000,.1],axis=-1).argmin(axis=1)
    near=fit['s'][64+idx].copy();near[:,:,25:]=events(near);pred['nearest']=near
    report={}
    for m,y in pred.items():
        assert np.isfinite(y).all()
        row=stat(x,y)
        if m in j:row.update(material_shift_2s_m=j[j[m]]['material_shift_2s_m'])
        report[m]=row
        print(m,*[round(float(row[k]),5) for k in ['a_m','roll_deg','end_deg','wrong_end','memory_mm','off_load_sequences','early_roof','no_roof_crush','precursor_m']])
    for k in f.files:report[k]=stat(x,f[k])
    if not dev:
        report['canonical']={k:stat(x[:2],y[:2]) for k,y in pred.items()}
        report['outside']={k:stat(x[2:],y[2:]) for k,y in pred.items()}
        worst=1+int(deg(x[3::2,-1,5]-pred['factor'][3::2,-1,5]).argmax())
        report['worst_group']=worst
        np.savez_compressed('display.npz',**{k:y[[0,1,2*worst+1]] for k,y in dict(pred,teacher=x).items()})
    Path(name+'-scores.json').write_text(json.dumps(report,indent=2,default=lambda v:v.item()))
if __name__=='__main__':main(sys.argv[1])
