"""Per-request inference adapter. Operate after native forward, before RFVW and flow integration."""
import json,hashlib,os,time,runpy
from pathlib import Path
def digest(t):
    return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()
def run(guarded,cfg,kwargs):
    import torch
    log=Path('logs')/(cfg['name']+'.steps')
    def record(row):
        with log.open('a') as f:print(json.dumps(row,allow_nan=False),file=f)
    prior=kwargs.get('model_forward')
    layout=kwargs['positive']
    ids=layout.img_target_seq_idx.long()
    sigmas=list(map(float,kwargs['sigmas_video']))
    initial=kwargs['initial_video_rows'][layout.video_target_start:]
    implementation=Path('worker')/(cfg['algorithm']+'.py')
    adjust=runpy.run_path(str(implementation))['adjust']
    record(dict(noise=digest(initial),rows=list(initial.shape),steps=len(sigmas)-1,sigmas=sigmas,
        index_bounds=[int(ids.min()),int(ids.max())],unique=int(ids.unique().numel()),
        algorithm_sha256=hashlib.sha256(implementation.read_bytes()).hexdigest(),config=cfg,pid=os.getpid()))
    def hook(model,fk,step):
        va=prior(model,fk,step) if prior is not None else model(**fk)
        v=va[0]
        meta=dict(step=int(step),sigma=sigmas[step])
        try:
            if v.shape!=(32256,96) or initial.shape!=v.shape or len(ids)!=32256:raise ValueError('shape')
            if step==0:
                grid=fk['img_position_ids'][0].index_select(0,ids).view(32,24,42,3)
                if not all(bool((grid.diff(dim=j)[...,j]>0).all()) for j in range(3)):raise ValueError('grid')
                meta.update(grid=digest(grid),first=grid[0,0,0].tolist(),last=grid[-1,-1,-1].tolist(),v0=digest(v))
            if cfg['mode']=='empty':
                record(dict(meta,rows=0,changed=0))
                return va
            out,stats=adjust(torch,v,fk['x'][0],ids,step,sigmas[step],cfg)
            if not bool(torch.isfinite(out).all()):raise ValueError('invalid velocity')
            record(meta|stats)
            return (out,*va[1:])
        except Exception as e:
            record(dict(meta,error=repr(e)))
            raise
    kwargs['model_forward']=hook
    result=guarded(**kwargs)
    record(dict(final=digest(result[0][layout.video_target_start:])))
    return result
