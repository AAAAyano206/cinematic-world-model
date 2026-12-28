"""Bounded multi-objective camera search driven by decoded results and geometry."""
from pathlib import Path
import subprocess as sp,sys,json
import numpy as np
w=Path(sys.argv[1]).resolve();src,name,host,gpu=sys.argv[2:6]
root=Path(__file__).resolve().parent
def measure(label):
    j=json.loads((w/(label+'.json')).read_text())
    read=json.loads((w/(label+'.metrics')).read_text())
    f=j['frames'];cover=np.array([p['coverage'] for p in f])
    area=cover[:,:2]/np.maximum(1,cover[:,2:4])
    active=area[96:143]
    hit=active.min(0)
    a,b=area.min(0)
    roof=np.array([p['a']['roof_load'] for p in f])
    motion=float(read['min_motion'])
    assert np.isfinite(cover).all() and (roof[396:]>0).all() and len(f)==480
    partial=[i for i,row in enumerate(cover) if row[-1]>2]
    evidence=dict(name=label,az=j['az'],height=j['height'],fill=j['fill'],actor_min=a,other_min=b,
                  at_side=hit.tolist(),touch_edge_frames=len(partial),least_motion=motion,
                  bottom_max=max(p['a'].get('bottom_pixels',0) for p in f))
    evidence['pass']=bool(a>.82 and b>.55 and min(hit)>.58 and not partial and motion>.1 and evidence['bottom_max']>15000)
    return evidence
def propose(x):
    az,h,fill=x['az'],x['height'],x['fill']
    # Separate the silhouettes laterally with parallax before raising the line of sight.
    if x['other_min']<.55:
        az=max(-112.,az-6-12*(.55-x['other_min']))
        h=min(6.,h+1.35+1.7*(.55-x['other_min']))
    elif x['actor_min']<.82 or min(x['at_side'])<.58:h+=1.5
    if x['touch_edge_frames']:fill=max(.70,fill-.055)
    return [round(t,3) for t in (az,h,fill)]
history=[measure(src)]
for k in range(2):
    last=history[-1]
    if last['pass']:break
    params=propose(last)
    tag=name+str(k)
    if host=='archive':
        # Rerun decisions over measured results without hardware.
        raw=json.loads((w/(tag+'.json')).read_text())
        assert np.allclose(params,[raw['az'],raw['height'],raw['fill']])
    elif host=='local':
        import os
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu)
        clip=w/(tag+'.mp4')
        if clip.exists():raise FileExistsError(clip)
        sp.run([sys.executable,'-B',str(w/'render.py'),'42',tag,'hold','3',*map(str,params),'4','1'],check=True,env=env)
        sp.run([sys.executable,'-B',str(root/'readback.py'),str(clip)],check=True)
        sp.run(['bash',str(root/'conform.sh'),str(clip),str(w/(tag+'-slow.mp4'))],check=True)
    else:
        cmd=['bash',str(w/'job'),host,gpu,'42',tag,'hold','3',*map(str,params),'4','1']
        sp.run(cmd,check=True);sp.run(['bash',str(w/'analyze'),tag],check=True)
    now=measure(tag)
    now['parent']=last['name']
    now['regressions']=[key for key in ('actor_min','other_min') if now[key]+.015<last[key]]
    history.append(now)
    (w/(name+'.json')).write_text(json.dumps(history,indent=2)+'\n')
print(json.dumps(history))
