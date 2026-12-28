"""Check whether visible features follow a fixed mesh during a known camera move."""
from pathlib import Path
import cv2 as cv, numpy as np,sys,json
cv.setNumThreads(1)
def measure(file,vertices):
    records=json.loads(file.with_suffix('.json').read_text())['frames']
    video=cv.VideoCapture(str(file))
    frames={}
    for i in range(480):
        if i%12!=0 and i!=479:assert video.grab();continue
        ok,img=video.read();assert ok
        frames[i]=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    video.release()
    index=240;ref=frames[index]
    def project(i,X):
        p=np.array(records[i]['projection'])
        q=X@p.T
        return q[:,:2]/q[:,2:3],q[:,2]
    uv,z=project(index,vertices)
    depth=np.full(ref.shape,np.inf,'f')
    u,v=np.rint(uv).astype(int).T
    np.minimum.at(depth,(v,u),z)
    depth=cv.erode(depth,np.ones((5,5),'uint8'))
    mask=cv.erode(np.isfinite(depth).astype('uint8'),np.ones((17,17),'uint8'))
    features=cv.goodFeaturesToTrack(ref,700,.007,8,mask=mask)[:,0,:]
    u,v=features.astype(int).T
    P=np.array(records[index]['projection'])
    scene=(np.c_[features,np.ones(len(u))]*depth[v,u,None]-P[:,3])@np.linalg.inv(P[:,:3]).T
    # Only marks on the body. Exclude rolling contact patches.
    keep=(scene[:,1]>.29)&((scene[:,1]>.73)|(abs(abs(scene[:,2])-1.40)>.46))
    points=np.c_[scene[keep],np.ones(keep.sum())];features=features[keep]
    result=[]
    for sign in [-1,1]:
        live=np.ones(len(points),bool);p=features.copy();old=ref
        for i in sorted([i for i in frames if (i-index)*sign>0],reverse=sign<0):
            q,s,_=cv.calcOpticalFlowPyrLK(old,frames[i],p,None,winSize=(23,23),maxLevel=3)
            r,t,_=cv.calcOpticalFlowPyrLK(frames[i],old,q,None,winSize=(23,23),maxLevel=3)
            live&=(s.ravel()>0)&(t.ravel()>0)&(np.linalg.norm(r-p,axis=1)<1.25)
            pred,_=project(i,points)
            err=np.linalg.norm(pred-q,axis=1)
            if i in (0,120,360,479):
                assert live.sum()>=10
                result.append(dict(frame=i,alive=int(live.sum()),total=len(live),median=float(np.median(err[live])),p90=float(np.percentile(err[live],90)),over5=int((err[live]>5).sum())))
            p=q;old=frames[i]
    return result
if __name__=='__main__':
    v=np.load(sys.argv[1])['v'].astype('f')
    for name in sys.argv[2:]:
        print(json.dumps({Path(name).stem:measure(Path(name),v)}),flush=True)
