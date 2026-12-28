"""Condition the evasive command on observed closure. No lookahead in the trigger."""
import numpy as np,json,sys,importlib.util
from dataclasses import replace
from pathlib import Path
d=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location('duo',d.parent/'motion/generate.py')
g=importlib.util.module_from_spec(spec);sys.modules['duo']=g;spec.loader.exec_module(g)
a,b=g.CASES[4];idle=replace(b,lanes=((1.,2.,0.),))
def alarm(states):
 previous=None
 for i in range(0,states.shape[1],10):
    x,y=states[:,i];gap=g.signed_contact(x[1:4],y[1:4])[0]
    if previous is not None:
        rate=(previous-gap)*120
        if rate>.35 and gap/rate<.82 and 0.<x[1]-y[1]<4.6:return dict(frame=i//10,time=i/1200,gap=gap,closing=rate,ttc=gap/rate)
    previous=gap
def run(driver,response):
 raw=g.simulate((driver,idle))[0]
 event=alarm(raw)
 control=idle
 if event and response:
    s=event['time']+.18
    control=replace(idle,lanes=((s,s+1.,-1.15),))
 data,diag,events=g.simulate((driver,control))
 if event:assert np.array_equal(data[:,:event['frame']*10+1],raw[:,:event['frame']*10+1])
 gaps=np.array([g.signed_contact(x[1:4],y[1:4])[0]for x,y in zip(*data)])
 return data,dict(alarm=event,delay=.18,closest=float(gaps.min()),time=gaps.argmin()/1200,contacts=len(events),peak_steering_deg=float(np.rad2deg(abs(data[1,:,7])).max()),peak_B_lateral=float(abs(data[1,:,2]).max()))
result={}
for label,driver,respond in [('on',a,True),('off',a,False),('straight',replace(a,lanes=()),True)]:
 data,rec=run(driver,respond);print(label,rec,flush=True);result[label]=rec
 for j,l in enumerate('ab'):np.savetxt(d/('8'+l+('' if label=='on' else '-'+label)+'.csv'),data[j],delimiter=',',fmt='%.9f',comments='',header=g.p3.HEADER)
(d/'trigger.json').write_text(json.dumps(result,indent=2)+'\n')
