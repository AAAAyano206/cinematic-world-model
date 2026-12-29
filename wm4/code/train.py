"""Eight observed poses -> 59 recurrent blocks of 8. No access to future end states."""
import sys, time, json
from pathlib import Path
import torch as T
from torch import nn
from torch.nn import functional as F
import numpy as np

S=[12,14,.55,.5,.12,3.2,40,40,40,40]*2+[.035,.02,.02,.025,.025]
class Net(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        if mode=='split':
            self.fate=nn.Sequential(nn.Linear(4,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1))
        self.register_buffer('scale',T.tensor(S))
        self.register_buffer('event',T.tensor([250.,1000.,500.]))
        self.register_buffer('cent',T.tensor([.3875,.215,30000.,15000.,.5]))
        self.register_buffer('span',T.tensor([.0065,.075,11000.,4000.,.5]))
        self.register_buffer('loc',T.tensor([25,5,1,1,1,1,70,70,70,70.]))
        t=T.arange(1,60).float()/59
        z=t[:,None]*T.arange(1,9)*T.pi
        self.register_buffer('clock',T.cat([t[:,None],z.cos(),z.sin()],1))
        self.embed=nn.Linear(24,48)
        self.attn=nn.MultiheadAttention(48,4,batch_first=True) if mode!='flat' else None
        self.encode=nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Linear(96,64))
        self.cell=nn.GRU(81,160,batch_first=True)
        self.head=nn.Sequential(nn.Linear(160,160),nn.SiLU(),nn.Linear(160,224))
    def forward(self,h,p):
        # A and B, curb and roof material tokens. Ignore all interval force labels.
        n=len(h)
        if self.mode in ('factor','split'):
            # Fork the world with no curb, then a curb but neutral roof, then all parameters.
            base=p.clone();base[:,1:4]=self.cent[1:4]
            free=base.clone();free[:,4]=0
            p=T.cat([free,base,p]);h=h.repeat(3,1,1)
        b=len(h)
        u=(p-self.cent)/self.span
        v=(h[:,-1,:20]-h[:,0,:20])/7
        cars=T.cat([h[:,-1,:20].view(b,2,10)/self.loc,v.view(b,2,10)],-1)
        e=T.eye(4,device=p.device)[None].expand(b,-1,-1)
        a=T.cat([cars,F.pad(u[:,4:5,None],(0,19)),F.pad(u[:,None,1:4],(0,17))],1)
        a=T.cat([a[:,:,0:19],F.pad(u[:,0:1,None],(0,0,0,3)),e],2)
        if self.mode=='split':
            # Learn an outcome latent only from parameters, with a neutral prefix.
            aux=self.fate(u[2*n:,:4])
            self.logit=aux
            a[2*n:,3,4]=4*T.tanh(aux[:,0]/3)
        a=self.embed(a)
        if self.attn is not None:a=a+self.attn(a,a,a,need_weights=False)[0]
        code=self.encode(a.flatten(1))
        f=self.cell(T.cat([code[:,None].expand(-1,59,-1),self.clock[None].expand(b,-1,-1)],2))[0]
        o=self.head(f).reshape(b,472,28)
        # Correct inertial extrapolation by integrating learned velocity residuals.
        pose=h[:,7:8,:20]+(v[:,None]+o[:,:,:20]*self.scale[:20]/120).cumsum(1)
        ev=o[:,:,25:]-3
        damage=F.relu(o[:,:,20:25])*self.scale[20:]/10
        if self.mode in ('factor','split'):
            free,trip,full=o.chunk(3)
            side=free[:,:,25:26]-3
            curb=trip[:,:,26:27]-3
            roof=trip[:,:,27:]-3
            curb=T.where(p[n:2*n,4,None,None]>0,curb,-20.)
            touched=F.pad((curb>0).float().cumsum(1)[:,:-1]>0,(0,0,1,0))
            roof=T.where(touched,roof,-20.)
            landed=F.pad((roof>0).float().cumsum(1)[:,:-1]>0,(0,0,1,0))
            # Integrate velocity from the applicable branch, not three absolute poses.
            pose=h[:n,7:8,:20]+(v[:n,None]+T.cat([T.where(landed,full[:,:,:10],
                T.where(touched,trip[:,:,:10],free[:,:,:10])),free[:,:,10:20]],2)*self.scale[:20]/120).cumsum(1)
            ev=T.cat([side,curb,T.where(landed,full[:,:,27:]-3,roof)],2)
            damage=F.softplus(T.cat([free[:,:,20:21],full[:,:,21:25]],2)*3-3)*self.scale[20:]/10
            h=h[:n]
        if self.mode in ('memory','factor','split'):
            hit=(ev>0).to(o.dtype)
            gate=(hit-ev.sigmoid()).detach()+ev.sigmoid()
            gate=F.pad(gate[:,:-1],(0,0,1,0))
            damage=damage*T.cat([gate[:,:,:1],gate[:,:,2:].expand(-1,-1,4)],2)
        return T.cat([pose,h[:,7:8,20:25]+damage.cumsum(1)],2),ev
    def loss(self,s,p):
        y,ev=self(s[:,:8,:25],p)
        gt=s[:,8:,:25]
        diff=(y-gt)/self.scale
        target=(s[:,8:,25:]>self.event).float()
        pos=diff.abs().mean()+diff[:,:,5].abs().mean()*.35
        vel=diff.diff(dim=1).abs().mean()*14
        cl=F.binary_cross_entropy_with_logits(ev,target)
        if self.mode in ('memory','factor','split'):
            inc=(gt[:,1:,20:]-gt[:,:-1,20:])/self.scale[20:]
            per=(diff[:,1:,20:]-diff[:,:-1,20:]).abs()
            local=(per*(inc>.0001)).sum()/((inc>.0001).sum()+1)
            base=pos+vel+.28*cl+.20*local+.5*diff[:,:,20:].abs().mean()
            if self.mode=='split':
                ce=F.binary_cross_entropy_with_logits(self.logit[:,0],(s[:,-1,5].abs()>2.618).float(),reduction='none')
                base=base+.024*(ce*p[:,4]).mean()
            return base
        return pos+vel+.18*cl

@T.no_grad()
def dev(net,s,p):
    y,ev=net(s[:,:8,:25],p);x=s[:,8:]
    err=y-x[:,:,:25]
    m=[err[:,:,:3].norm(dim=-1).mean(),err[:,:,5].abs().mean()*57.296,err[:,:,20:25].abs().mean()*1000,
       ((ev>0)!=(x[:,:,25:]>net.event)).float().mean(),(y[:,180:,20]-y[:,180:181,20]).abs().max()*1000]
    return [float(x) for x in m]
def train(mode,seed,steps,tag):
    T.manual_seed(seed)
    T.backends.cudnn.allow_tf32=True
    T.set_float32_matmul_precision('high')
    data=np.load('fit.npz')
    assert (data['g'].min(),data['g'][64],data['g'].max()) in ((24,56,287),(288,320,959))
    s,p=[T.tensor(data[k],device='cuda') for k in ('s','p')]
    net=Net(mode).cuda()
    if data['g'][0]==288:
        net.span[0]=.0145
    opt=T.optim.AdamW(net.parameters(),lr=.002,fused=True)
    sched=T.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00006)
    best=1e9
    start=time.time()
    for i in range(1,steps+1):
        idx=T.randint(64,len(p),(64,),device='cuda')
        opt.zero_grad(set_to_none=True)
        loss=net.loss(s[idx],p[idx]);loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),.7)
        opt.step();sched.step()
        if i%200==0 or i==steps:
            m=dev(net,s[:64],p[:64])
            score=m[0]+m[1]*.04+m[2]*.2+m[3]*3+m[4]*.1
            print(i,round(time.time()-start,2),round(loss.item(),5),[round(x,6) for x in m],round(score,5),flush=True)
            if score<best:
                best=score
                T.save(dict(net=net.state_dict(),mode=mode,seed=seed,step=i,score=score,dev=m),f'out/{tag}.pt')
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
