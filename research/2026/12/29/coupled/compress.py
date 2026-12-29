"""Move the clean latent estimate toward the crushed profile, never mix noisy adjacent frames."""
def adjust(t,v,packed,ids,step,sigma,cfg):
    quiet=dict(rows=0,changed=0)
    if step not in cfg['steps'] or not sigma:return v,quiet
    rows=[];factors=[]
    for pulse in cfg['events']:
        token,x,y,force=pulse
        assert 0<token<28 and 2<=x<40 and 1<=y<22
        for dy in (-1,0):
            for dx in range(-2,3):
                rows.append((token*24+y+dy)*42+x+dx)
                factors.append(force*(.5 if dy else 1.)*(1.-.14*dx**2))
    if not rows:return v,quiet
    assert len(rows)==len(set(rows))
    a=t.tensor(rows,device=v.device,dtype=t.long); b=a+42
    def clean(q):
        return packed.index_select(0,ids[q]).float()+v[q].float()*sigma
    # A positive upward displacement at the bearing edge samples the lower row.
    direction=clean(b)-clean(a)
    scale=t.tensor(factors,device=v.device)[:,None]*cfg['strength']/sigma
    proposal=direction*scale
    limit=cfg['bound']*v[a].float().norm(dim=1,keepdim=True)
    delta=proposal*(limit/proposal.norm(dim=1,keepdim=True).clamp_min(1.e-8)).clamp_max(1)
    out=v.clone();out[a]=(v[a].float()+delta).to(v.dtype)
    diff=(out.float()-v.float()).norm(dim=1)
    nonzero=int((diff>0).sum());diff[a]=0
    assert not bool(diff.any())
    return out,dict(rows=len(rows),changed=nonzero,other_changed=0,max_l2=float(delta.norm(dim=1).max()),
                    rms=float(delta.square().mean().sqrt()),first=int(a.min()),last=int(a.max()))
