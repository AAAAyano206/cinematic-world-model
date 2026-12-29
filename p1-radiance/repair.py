"""Closed-loop appearance experiment with an immutable geometry parent, no test RGB access."""
from assessment import *
from look import Look
from fitted import classify_parts

def report(key):
    return json.loads((Path('out/dev')/(key+'.json')).read_text())['mean']
def loop(parent,tag,steps):
    b=np.load('robust.npz' if parent.startswith('rob') else 'align.npz');tr=np.flatnonzero(b['group']==0)
    V,K=cams(b,768);frames={i:load(b['ids'][i],768)for i in tr}
    start=time.monotonic();rng=np.random.default_rng(2912);t.manual_seed(2912)
    base=report('ba-glass'); record=[];keys=['other','wheel','glass','shell']
    current=report(parent)
    gains=np.ones(4)
    for iteration in range(2):
        before=current.copy()
        name=tag+str(iteration);dest=Path('out')/name;dest.mkdir(exist_ok=True)
        ck=t.load(Path('out')/parent/'state.pt',weights_only=True,map_location=D);s=ck['s']
        x=s['xyz'].cpu().numpy()
        net=Look({'samples':x},4).to(D)
        if ck['mode']:net.load_state_dict(ck['look'])
        # A worse region gets capacity first, protected regions receive less gradient.
        priority=np.array([max(0,current[k]/base[k]-1) for k in keys])
        if priority.max()>0:priority/=priority.max()
        gain=np.clip((.22+.78*priority)*gains,.05,1.)
        gg=X(gain)[net.ids,None]
        # Use a buffer in the latent space so the scheduler changes the active update size.
        old=net.latent.detach().clone()
        opt=t.optim.Adam(net.rates(),fused=True)
        for j in range(steps):
            if not j%len(tr):rng.shuffle(tr)
            i=tr[j%len(tr)];opt.zero_grad(set_to_none=True)
            color=net(s,V[i])
            im,_=draw(s,V[i],K[i],768,color)
            target=frames[i].float()/255.
            loss=(im-target).abs().mean()+net.reg()
            loss.backward();opt.step()
            with t.no_grad():
                net.latent.copy_(old+gg*(net.latent-old))
                old.copy_(net.latent)
        t.save(dict(s=s,mode=4,look=net.state_dict()),dest/'state.pt')
        evaluate([name],1)
        after=report(name)
        # Any increase in a protected region rejects this update, regardless of mean PSNR.
        regressed=[k for k in keys if after[k]>before[k]]
        approved=not regressed and after['psnr']>before['psnr'] and after['sparse']<=before['sparse']+1e-7
        record.append(dict(parent=parent,name=name,before=before,after=after,gains=gain.tolist(),steps=steps,seconds=time.monotonic()-start,regressed=regressed,accepted=approved))
        if approved:parent,current=name,after
        for j,k in enumerate(keys):
            if k in regressed:gains[j]*=.35
            elif after[k]>base[k]:gains[j]*=1.25
        (Path('out')/(tag+'.json')).write_text(json.dumps(dict(history=record,selected=parent),indent=1)+'\n')
        print(name,regressed,parent,flush=True)
if __name__=='__main__':loop(sys.argv[1],sys.argv[2],int(sys.argv[3]))
