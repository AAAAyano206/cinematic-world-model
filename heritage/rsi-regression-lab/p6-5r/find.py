"""Adapt steering amplitude from measured intrusion. Do not move the glass threshold."""
import sys,json,time
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'side'))
import solve as s
s.OUT=root
a,b=s.DRIVERS
def trial(g,hz):
 s.DRIVERS=(s.replace(a,lanes=((.60,1.82,-1.95+g),(1.82,3.12,-3.85))),b)
 d=s.simulate(False,hz)
 rows,diag,st,ev,*_=d
 z=dict(steer=g,events=len(ev),pillar=st[:,3].max(),permanent=st[-1,5],work=st[-1,7],yaw=float(np.abs(np.rad2deg(rows[:,:,3])).max()),load=rows[:,:,15:19].min(),gap=abs(rows[0,-1,2]-rows[1,-1,2]),station=ev[0]['contact_a_body_m'][0] if ev else -5,approach=ev[0]['approach_normal_ms'] if ev else 0)
 z['valid']=bool(len(ev)==1 and z['yaw']<21 and z['gap']>4.5 and z['load']>0 and -.98<z['station']<-.35)
 z['loss']=abs(.035-z['pillar'])+(.1 if not z['valid'] else 0)
 print(z,flush=True)
 return d,z
if __name__=='__main__':
 t=time.monotonic();hist=[];g=0.;delta=.22
 for i in range(9):
    d,z=trial(g,600);hist.append(z)
    if z['loss']<.001:break
    if i and z['loss']>hist[-2]['loss']:delta*=-.51
    if z['valid'] and i and (z['pillar']-.035)*(hist[-2]['pillar']-.035)<0:delta=-abs(delta)*np.sign(z['pillar']-.035)*.45
    g=round(float(np.clip(g+delta,-.15,1.6)),5)
    if g in [q['steer'] for q in hist]:break
 d,z=trial(min(hist,key=lambda j:j['loss'])['steer'],1200)
 assert z['valid']
 s.export(20,d)
 (root/'events.json').write_text(json.dumps({'20':d[3]},indent=2)+'\n')
 (root/'history.json').write_text(json.dumps(dict(search=hist,confirm=z,seconds=time.monotonic()-t),indent=2)+'\n')
