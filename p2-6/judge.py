"""Measure decoded pixels. Predictions provide ROIs, never phase labels for optical inference."""
import numpy as np,cv2 as c,json,sys,subprocess as sp
from pathlib import Path
c.setNumThreads(1)
def check(path,trace):
    from math import degrees
    vid=c.VideoCapture(str(path))
    phases=[];sharp=[];feet=[];identity=[];diff=[];plates=[];norm=[];ref=[];old=None;panels=[]
    assert round(vid.get(c.CAP_PROP_FPS))==120
    rays=np.arange(360)[None,:]*np.pi/180
    ru=np.arange(.069,.237,.018)[:,None];a=ru*np.cos(rays);b=ru*np.sin(rays)
    def polar(im,cen,sc):
        x,y=cen[:2]
        q=c.remap(im,np.float32(x+sc*a),np.float32(y+sc*b),1).astype(float)
        q-=q.mean(1,keepdims=True)
        return q
    def align(s,t):
        r=np.fft.irfft((np.fft.rfft(s)*np.fft.rfft(t).conj()).sum(0),n=360)
        peak=r.argmax()
        dx=.5*(r[peak-1]-r[(peak+1)%360])/(r[peak-1]-2*r[peak]+r[(peak+1)%360]+1.e-7)
        return (peak+dx+180)%360-180,r.max()/max(1,(np.sum(s*s)*np.sum(t*t))**.5)
    cap=json.loads(Path(trace).read_text())
    for i,p in enumerate(cap['frames']):
        ok,im=vid.read();assert ok
        grey=c.cvtColor(im,c.COLOR_BGR2GRAY)
        if old is not None:diff.append(float(c.absdiff(grey,old).mean()))
        old=grey
        scale=p['scale'];fx,rx=p['projected']
        if i in (0,120,240,360,479):
            panels.append(c.resize(im,(416,234),interpolation=c.INTER_AREA))
        yy,xx=np.mgrid[-94:-12:3,-182:182:3].astype('f')
        door=c.remap(grey,xx*scale/264+p['mid'],(yy+xx*p['pitch'])*scale/264+p['bottom']-scale*(.33+p['body']),1)
        if not i:base=door
        identity.append(float(np.corrcoef(door.flatten(),base.flatten())[0,1]))
        pvals=[];fvals=[];ener=[];quality=[]
        for j,w in enumerate((fx,rx)):
            seq=polar(grey,w,scale)
            if not i:ref.append(seq)
            ang,score=align(ref[j],seq)
            pvals.append(ang);quality.append(score);ener.append(float(np.std(seq)))
            x,y=round(w[0]),round(w[1]+w[2]);fvals.append(float(grey[y:y+3,x-7:x+7].mean()))
        phases.append(pvals);feet.append(fvals);sharp.append(ener);norm.append(quality)
    assert not vid.read()[0] and len(phases)==480
    theta=np.unwrap(np.deg2rad(np.array(phases)),axis=0)
    expect=np.array([[w[3] for w in p['projected']] for p in cap['frames']])
    err=np.abs(np.rad2deg(theta-expect));delta=np.rad2deg(np.diff(theta,axis=0))
    return dict(frames=len(phases),seconds=4,render_seconds=round(cap['seconds'],2),shutter=cap['shutter'],light=cap['light'],mist=cap['mist'],
        minimum_frame_difference=min(diff),turns_479=(theta[-1]/(np.pi*2)).tolist(),reverse=int(np.sum(delta<=0)),
        angle_p95_deg=float(np.percentile(err,95)),angle_max_deg=float(err.max()),step_error_p95=float(np.percentile(abs(delta-np.rad2deg(np.diff(expect,axis=0))),95)),
        spoke_rms=float(np.mean(sharp)),spoke_min_corr=float(np.min(norm)),contact_p95=float(np.percentile(feet,95)),door_min_corr=min(identity)),panels
if __name__=='__main__':
    x=Path(sys.argv[1]);rec,pics=check(x,x.with_suffix('.json'));print(x.name,{k:round(v,3)if isinstance(v,float)else v for k,v in rec.items()})
    x.with_suffix('.metrics').write_text(json.dumps(rec,indent=2)+'\n')
    c.imwrite(str(x.with_suffix('.jpg')),np.vstack(pics))
