"""Adaptive residual-driven retraining and strict parent protection. Never read test scenes."""
from train import *
from score import stat
from copy import deepcopy

def goals(net,s,p):
    with T.no_grad():
        y,e=net(s[:,:8,:25],p)
        full=T.cat([s[:,:8],T.cat([y,e.sigmoid()],2)],1)
        return stat(s.cpu().numpy(),full.cpu().numpy())

@T.no_grad()
def weights(net,s,p):
    y,e=net(s[:,:8,:25],p)
    end=(y[:,-1,5]-s[:,-1,5]).abs()
    wrong=(y[:,-1,5].abs()>2.618)!=(s[:,-1,5].abs()>2.618)
    roof=((s[:,8:,27]>500)!=(e[:,:,2]>0)).float().mean(1)
    w=1+wrong.float()*2+end.clamp(max=1)+roof*12
    return w/w.sum()

def evolve(seed):
    T.manual_seed(seed)
    T.set_float32_matmul_precision('high')
    data=np.load('fit.npz')
    assert data['g'].min()==24 and data['g'][64]==56
    s,p=[T.tensor(data[k],device='cuda') for k in ('s','p')]
    state=T.load('out/factor32.pt',map_location='cuda',weights_only=True)
    net=Net('factor').cuda();net.load_state_dict(state['net'])
    record=[];anc=goals(net,s[:64],p[:64])
    keys=['wrong_end','off_load_sequences','early_roof','false_no_curb','no_roof_crush',
          'a_m','roll_deg','end_deg','door_after_1_6_mm','memory_mm','precursor_m']
    for gen in range(1,4):
        priority=max(['wrong_end','off_load_sequences'],key=lambda k:anc[k]/(1+sum(r['priority']==k for r in record)))
        child=deepcopy(net)
        opt=T.optim.AdamW(child.parameters(),lr=.00008/gen,fused=True)
        sch=T.optim.lr_scheduler.CosineAnnealingLR(opt,800,eta_min=.000003)
        for k in range(800):
            if not k%100:prob=weights(child,s[64:],p[64:])
            idx=T.multinomial(prob,48,replacement=True)+64
            y=s[idx];u=p[idx]
            loss=child.loss(y,u)
            a,e=child(y[:,:8,:25],u)
            if priority=='wrong_end':
                loss=loss+.015*(a[:,-50:,5]-y[:,-50:,5]).abs().mean()
            else:
                inc=a[:,1:,21:25]-a[:,:-1,21:25]
                loss=loss+20.*(inc*(y[:,8:-1,27:28]<=500)).sum()/len(idx)
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(child.parameters(),.5)
            opt.step();sch.step()
        trial=goals(child,s[:64],p[:64])
        regress=[k for k in keys if trial[k]>anc[k]+1e-7]
        accepted=not regress and trial[priority]<anc[priority]
        record.append(dict(generation=gen,priority=priority,measured=trial,regress=regress,accepted=bool(accepted)))
        print(gen,priority,regress,accepted,flush=True)
        if accepted:net=child;anc=trial
        T.save(child.state_dict(),f'trial-{seed}-{gen}.pt')
        Path(f'revision-{seed}.json').write_text(json.dumps(record,indent=2,default=lambda v:v.item()))
if __name__=='__main__':evolve(int(sys.argv[1]))
