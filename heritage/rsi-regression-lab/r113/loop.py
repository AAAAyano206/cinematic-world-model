"""Recursive residual fitting under a parametric camera simulator. No test hubs on this host."""
from pathlib import Path
import torch as t, torch.nn as n
import json,sys,time,math
d=Path(__file__).resolve().parent
data=json.loads((d/'public-input.json').read_text())
seed=int(sys.argv[1]);t.manual_seed(seed);t.set_num_threads(1)
t.set_default_device('cuda'); t.set_float32_matmul_precision('high')
start=time.monotonic()
keys=['f_ground','r_ground','f_handle','r_handle','f_lamp','r_lamp','f_mirror','_b_top','_b_bottom','_sail']
car=t.tensor([data['shape']['l'+k]for k in keys+['f_hub','r_hub']])
observed=t.tensor([[data['cues'][i][side+k]for k in keys]for i,side in [('3','l'),('6','r')]]).float()
observed[1,:,0]=1536-observed[1,:,0]
# Independent simulator samples. Randomized body offsets, camera optics, pose and digitizing error.
def simulate(count):
    noise=t.randn(count,12,3)
    P=car+noise*t.tensor([.012,.021,.025])[None,None,:]
    P[:,:2,1]=0;P[:,:2,2]=car[:2,2]+noise[:,:2,2]*.011
    P[:,10:]=car[10:]
    P[:,10:,1]+=.008*noise[:,10:11,1]
    a=t.randn(count,1)*.088+math.pi/2
    pitch=t.randn(count,1)*.032+.038;roll=t.randn(count,1)*.014
    X,Y,Z=P.unbind(2);Y=Y-1.21
    u=X*a.cos()-Z*a.sin();v=X*a.sin()+Z*a.cos()
    z=v*pitch.cos()+Y*pitch.sin();v=v*pitch.sin()-Y*pitch.cos()
    dist=(t.randn(count,1)*1.85+10.2).clamp(7.5,17.)
    scale=(t.rand(count,1)*76+207)*dist/(dist-z)
    uv=t.stack([(u*roll.cos()-v*roll.sin())*scale+768+t.randn(count,1)*48,
                (u*roll.sin()+v*roll.cos())*scale+512+t.randn(count,1)*23],-1)
    x=uv[:,:10]+t.randn(count,10,2)*t.tensor([3.,3.,3.,3.,5.,5.,7.,3.,3.,4.])[None,:,None]
    return x,uv[:,10:]
def inputs(x,strict):
    p=x[:,2:]if strict else x
    xy=p.mean(1,True); scale=(p[:,3 if strict else 5,0]-p[:,2 if strict else 4,0]).abs()[:,None,None]/3.83
    q=(p-xy)/scale
    return q.flatten(1),xy,scale
def base(x,strict):
    if strict:
        p=x[:,2:];u=p[:,3:4,0]-p[:,2:3,0]
        return t.stack((p[:,2:3,0]+u*t.tensor([.10,.84]),p[:,2:3,1]+u*t.tensor([.114,.114])),2)
    return x[:,:2]-t.stack((t.zeros_like(x[:,:2,0]),(x[:,1:2,0]-x[:,0:1,0]).expand(-1,2)*car[10,1]/2.8),-1)
def criterion(err):
    r=err.norm(dim=-1);return t.stack([r.mean(),r.quantile(.95),r.max()])
def run(strict):
    x,y=simulate(32768);v,z=simulate(8192);test,truth=simulate(8192)
    feats,_,s=inputs(x,strict);g,_,sv=inputs(v,strict);ff,_,so=inputs(observed,strict);tt,_,st=inputs(test,strict)
    mu=feats.mean(0);sig=feats.std(0).clamp_min(.01)
    f,g,ff,tt=[(a-mu)/sig for a in (feats,g,ff,tt)]
    pred=base(x,strict);val=base(v,strict);actual=base(observed,strict);extra=base(test,strict)
    init=actual.tolist();log=[];scores=criterion(val-z)
    rec=[scores.tolist()];held=[criterion(extra-truth).tolist()]
    bad=0;pool=t.ones(len(x))
    for gen in range(8):
        # Persistent prediction history. Focus training on residual tails uncovered by the last pass.
        err=(y-pred)/(s*.05); corr=(err.flatten(1).T@f).abs().amax(0)/len(x)
        ids=corr.topk(min(5,len(corr))).indices
        def extend(q):
            u=q[:,ids];return t.cat((q,u.square()*.3,u*u.roll(1,1)*.3),1)if gen else q
        A,B,C,D=map(extend,(f,g,ff,tt))
        net=n.Sequential(n.Linear(A.shape[1],64),n.SiLU(),n.Linear(64,64),n.SiLU(),n.Linear(64,4))
        opt=t.optim.AdamW(net.parameters(),lr=.003)
        for step in range(420):
            idx=t.randint(len(x),(768,))
            e=net(A[idx])-err[idx].flatten(1)
            loss=(t.sqrt(1+e*e)*pool[idx,None]).mean()
            opt.zero_grad();loss.backward();opt.step()
        with t.no_grad():
            a,b,c,k=[net(q).reshape(-1,2,2)*.05 for q in (A,B,C,D)]
            trials=[]
            for rate in (1.,.5,.25,.1):
                quality=criterion(val+b*sv*rate-z)
                # Model promotion requires mean and p95 gains, with a bounded change of the extreme tail.
                if (quality[:2]<scores[:2]).all()and quality[2]<scores[2]*1.1:trials.append((float(quality[0]),rate,quality))
            item=dict(iteration=gen,features=ids.tolist(),candidate=criterion(val+b*sv-z).tolist())
            if trials:
                _,rate,scores=min(trials,key=lambda a:a[0])
                pred+=a*s*rate;val+=b*sv*rate;actual+=c*so*rate;extra+=k*st*rate
                rec.append(scores.tolist());held.append(criterion(extra-truth).tolist());bad=0
                item.update(promoted=True,rate=rate)
            else:bad+=1;item.update(promoted=False)
            pool=((pred-y).norm(dim=-1).mean(1)/scores[0]).clamp(.5,2.)**(.2+.2*bad)
            log.append(item)
            if bad==2:break
    actual[1,:,0]=1536-actual[1,:,0]
    return dict(strict=strict,sim_dev=rec,sim_test=held,xy=actual.tolist(),log=log)
out=dict(seed=seed,gpu=t.cuda.get_device_name(),torch=t.__version__,fits=[run(False),run(True)])
out['seconds']=time.monotonic()-start
(d/f'run-{seed}.json').write_text(json.dumps(out,indent=2)+'\n')
