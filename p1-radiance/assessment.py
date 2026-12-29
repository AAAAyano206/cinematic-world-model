"""One fixed-width scorecard with held-out cameras. Neither RGB nor depth used to optimize."""
from film import *
from fitted import classify_parts
@t.no_grad()
def evaluate(keys,group,w=768):
    poses=np.load('align.npz');ref=np.load('base.npz');ids=ref['ids'];sel=np.flatnonzero(ref['group']==group)
    loc=Path('out')/('blind' if group==2 else 'dev');loc.mkdir(exist_ok=True)
    y,x=np.mgrid[:192,:256];uv=np.stack([(x+.5)*7.5-.5,(y+.5)*7.5-.5,np.ones_like(x)],-1)
    masks={};target={}
    for i in sel:
        d,_=depth(ids[i]);p=poses['poses'][i]
        xyz=(uv@np.linalg.inv(poses['ks'][i]).T*d.cpu().numpy()[...,None])@p[:3,:3].T+p[:3,3]
        q=classify_parts(xyz.reshape(-1,3)).reshape(192,256)
        masks[i]=t.as_tensor(cv.resize(q.astype('uint8'),(w,3*w//4),interpolation=cv.INTER_NEAREST),device=D)
        target[i]=load(ids[i],w).float()/255
    def thumb(x):return cv.resize((x.clamp(0,1)*255).byte().cpu().numpy()[:,:,::-1],(384,288),interpolation=cv.INTER_AREA)
    for key in keys:
        b=ref if key in ('m1','depth1','pose1','align1','shared1','parts1','gain1') else poses
        if key.startswith('rob'):b=np.load('robust.npz')
        proj=restore(key,b)
        V,K=cams(b,w)
        data={};pics=[]
        for i in sel:
            im,a=proj(V[i],K[i],w)
            metrics=dict(psnr=psnr(im,target[i]),sparse=float((a<.5).float().mean()))
            for j,name in enumerate(('other','wheel','glass','shell')):
                mask=masks[i]==j
                if mask.sum()>300:metrics[name]=float((im-target[i]).abs()[mask].mean()*255)
            data[str(ids[i])]=metrics
            pics.append(np.hstack([thumb(target[i]),thumb(im)]))
        stats={k:float(np.mean([r[k]for r in data.values()if k in r])) for k in sorted(set().union(*data.values()))}
        cv.imwrite(str(loc/(key+'.jpg')),np.vstack([np.hstack(pics[j:j+2])for j in range(0,len(sel),2)]),[1,94])
        (loc/(key+'.json')).write_text(json.dumps(dict(key=key,group=group,width=w,mean=stats,values=data),indent=1)+'\n')
        print(key,stats,flush=True)
if __name__=='__main__':evaluate(sys.argv[2:],int(sys.argv[1]))
