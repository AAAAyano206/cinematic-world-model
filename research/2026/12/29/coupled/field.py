"""Small-displacement transport of x0 using a projected per-part solver field."""
def adjust(t,v,packed,ids,step,sigma,cfg):
    if step not in cfg['steps'] or not sigma:return v,dict(rows=0,changed=0)
    device=v.device
    evt=cfg['events'];delay=cfg['delay']
    assert all(0<e['token']+delay<28 and e['frame']==5*e['window'][0] for e in evt)
    rows=[];directions=[]
    for k in sorted({e['token'] for e in evt}):
        pulses=[e for e in evt if e['token']==k]
        pos=t.tensor([e['xy'] for e in pulses],device=device)
        d=t.tensor([e['vector'] for e in pulses],device=device)
        weights=t.tensor([e['weight'] for e in pulses],device=device)
        y,x=t.meshgrid(t.arange(1,23,device=device),t.arange(1,41,device=device),indexing='ij')
        grid=t.stack((x.flatten(),y.flatten()),1)
        dist=(grid[:,None]-pos).square().sum(2)
        kernel=t.exp(-.5*dist/.72**2)*weights[None,:]*(dist<3.24)
        mask=kernel.amax(1)>.045
        flow=(kernel@d)/kernel.sum(1,keepdim=True).clamp_min(.001)*kernel.amax(1,keepdim=True)
        rows.append(((k+delay)*1008+grid[:,0]+42*grid[:,1])[mask])
        directions.append(flow[mask])
    a=t.cat(rows);flow=t.cat(directions)
    def x0(q):return packed.index_select(0,ids[q]).float()+v[q].float()*sigma
    center=x0(a)
    # Upwind bilinear interpolation of CLEAN estimates at a displacement of
    # less than one grid cell. No transfer of raw noise, no temporal mixing.
    ix=t.sign(flow[:,0]).long();iy=t.sign(flow[:,1]).long()*42
    fx,fy=flow.abs().clamp_max(.8).split(1,dim=1)
    moved=t.lerp(t.lerp(center,x0(a-ix),fx),t.lerp(x0(a-iy),x0(a-ix-iy),fx),fy)
    p=(moved-center)*(cfg['strength']/sigma)
    limit=v[a].float().norm(dim=1,keepdim=True)*cfg['bound']
    delta=p*(limit/p.norm(dim=1,keepdim=True).clamp_min(1e-8)).clamp_max(1)
    out=v.clone();out[a]=(v[a].float()+delta).to(v.dtype)
    diff=(out.float()-v.float()).norm(dim=1);count=int((diff>0).sum());diff[a]=0
    assert not bool(diff.any()) and len(a)==a.unique().numel() and count>0
    return out,dict(rows=len(a),changed=count,other_changed=0,first=int(a.min()),last=int(a.max()),
      rms=float(delta.square().mean().sqrt()),max_l2=float(delta.norm(dim=1).max()),max_cells=float(flow.abs().max()))
