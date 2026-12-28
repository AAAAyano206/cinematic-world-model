"""Measure the encoded take. Infer wheel angle from image-space spoke phase before reading predicted phase."""
import numpy as np,cv2 as cv,json,sys,hashlib
from pathlib import Path
cv.setNumThreads(1)
def check(f):
 d=json.loads(f.with_suffix('.json').read_text());vid=cv.VideoCapture(str(f))
 assert round(vid.get(5))==120 and int(vid.get(7))==480 and len(d['frames'])==480
 ref=[];old=None;rows=[];diff=[];sheet=[]
 a=np.arange(360)*np.pi/180
 rings=np.linspace(.22,.707,18)[:,None]*np.stack([np.cos(a),np.sin(a)])[:,None,:]
 for i,p in enumerate(d['frames']):
    ok,frame=vid.read();assert ok
    if i in (0,125,180,204,260,479):sheet.append(cv.resize(frame,(448,252),interpolation=3))
    grey=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    if i:diff.append(float(cv.absdiff(grey,old).mean()))
    old=grey;pair=[]
    for j,w in enumerate(p['wheels']):
        A=np.array(w['axes']);mx,my=w['hub']
        x,y=np.einsum('ij,jkl->ikl',A,rings)
        samples=cv.remap(grey,np.float32(mx+x),np.float32(my+y),1).astype(float)
        samples-=samples.mean(1,keepdims=True)
        if not i:ref.append(samples)
        freq=np.fft.rfft(ref[j])*np.fft.rfft(samples).conj()
        curve=np.fft.irfft(freq.sum(0),n=360)
        k=int(curve.argmax());a,b,c=curve[k-1],curve[k],curve[(k+1)%360]
        angle=(k+.5*(a-c)/(a-2*b+c+1.e-7)+180)%360-180
        corr=b/max(1.,np.linalg.norm(samples)*np.linalg.norm(ref[j]))
        fx,fy=[round(n) for n in w['foot']]
        pair.append([angle,corr,samples.std(),grey[fy:fy+3,fx-7:fx+7].mean(),np.linalg.cond(A),w['phase'],min(mx-abs(A[0]).sum(),1279-mx-abs(A[0]).sum())])
    rows.append(pair)
 vid.release()
 a=np.array(rows);meas=np.unwrap(np.deg2rad(a[:,:,0]),axis=0);expected=a[:,:,5]
 err=np.abs(np.rad2deg(meas-expected))
 result=dict(name=f.stem,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),**{k:v for k,v in d.items() if k!='frames'},
  min_corr=a[:,:,1].min(),mean_corr=a[:,:,1].mean(0).tolist(),rms=a[:,:,2].mean(),foot_p95=np.percentile(a[:,:,3],95),max_cond=a[:,:,4].max(),border_px=a[:,:,6].min(),reverse=int((np.diff(meas,axis=0)<-np.deg2rad(.15)).sum()),max_err=err.max(),worst=int(err.max(1).argmax()),min_delta=min(diff),max_delta=max(diff),frames=480)
 speed=np.array([p['speed']for p in d['frames']])
 stop=speed<.001
 if stop.any():
    assert stop[-1] and stop.sum()>=60 and not np.any(np.diff(stop.astype(int))<0)
    result['halt_frame']=int(np.argmax(stop))
    result['halt_wander_deg']=float(np.rad2deg(np.ptp(meas[stop],axis=0)).max())
    result['halt_distance_m']=float(np.ptp([p['X'] for p in d['frames'] if p['speed']<.001]))
    assert result['halt_wander_deg']<.25 and result['halt_distance_m']<1e-6
 result['moving_min_delta']=float(np.array(diff)[speed[1:]>1].min())
 result['valid']=bool(result['min_corr']>.83 and result['reverse']==0 and result['max_err']<1 and result['moving_min_delta']>.2 and result['min_delta']>0 and result['border_px']>12)
 f.with_suffix('.metrics').write_text(json.dumps(result,indent=2)+'\n')
 cv.imwrite(str(f.with_suffix('.jpg')),np.vstack([np.hstack(sheet[:3]),np.hstack(sheet[3:])]),[1,93])
 return result
if __name__=='__main__':
 for name in sys.argv[1:]:
    m=check(Path(name));print(m['name'],m['valid'],*[round(m[k],3)for k in ['min_corr','reverse','max_err','rms','border_px','max_cond','foot_p95']],flush=True)
