"""Feedback from decoded trials, automatic bounded motion-photography policy changes."""
from pathlib import Path
import sys,json,subprocess as sp,shutil
import judge
sys.argv[1]='6'
import film as f
d=f.d
def score(m):
    r=abs(m['spoke_rms']-31)/4
    return r+abs(m['door_min_corr']-.927)*20+max(0,m['contact_p95']-9)*.5
def valid(m):
    return m['frames']==480 and m['reverse']==0 and m['angle_max_deg']<.45 and m['spoke_min_corr']>.84 and m['door_min_corr']>.87 and m['contact_p95']<14 and m['minimum_frame_difference']>.8
m=json.loads((d/'phase5.metrics').read_text())
tag=f.name;gain=float(sys.argv[4]);sh=m['shutter'];l=m['light'];spray=float(sys.argv[5])
history=[];best=score(m)
for i in range(3):
    # Modify shutter after observing actual contrast of the angular samples. Adapt reflection amplitude independently.
    sh=min(.008,max(.0033,sh+gain*.00039*(m['spoke_rms']-31)))
    l=min(1.45,max(.8,l+gain*6*(m['door_min_corr']-.927)))
    f.name=tag+'-'+str(i)
    f.run(sh,l,spray)
    path=d/f'{f.name}.mp4';rec=path.with_suffix('.json')
    packet,pics=judge.check(path,rec)
    ok=bool(valid(packet) and score(packet)<best)
    history.append(dict(name=f.name,observed=packet,ok=ok,loss=score(packet)))
    if ok:
        m=packet;best=score(m)
        for ext in ['mp4','json']:shutil.copyfile(d/f'{f.name}.{ext}',d/f'{tag}.{ext}')
    else:
        gain*=.54;sh=m['shutter'];l=m['light']
    print(f.name,score(packet),ok,flush=True)
    (d/f'{tag}-loop.json').write_text(json.dumps(history,indent=2)+'\n')
    if best<.095:break
