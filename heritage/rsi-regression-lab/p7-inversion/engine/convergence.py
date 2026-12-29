"""Find a rollover stable under time-step refinement, with frozen initial impact."""
from pathlib import Path
import sys,json,dataclasses,os,concurrent.futures
import numpy as np
r=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(r/'dynamics'))
from solve import Curb,Case,SHIFT,integrate,summarize
from avoid import projection_clearance
d=r/'dynamics';target=r/'refine';meta=json.loads((d/'37metrics.json').read_text())
def read(n,suffix):
 return np.loadtxt(d/f'{n}{suffix}.csv',delimiter=',',skiprows=1)
source={'a':read(31,'a'),'structure':read(31,'structure')[:,:8]}
def calc(args):
 scale,n,mu,tag,ixx,bevel,*extra=args
 damp=extra[0] if extra else 6000.
 import solve
 solve.INERTIA[0]=ixx
 curb=dataclasses.replace(Curb(**meta['curb']),bevel=bevel,damping=meta['curb']['damping']*scale)
 a,s,ledger=integrate(source,Case(curb,roof_mu=mu),substeps=n,roof_damping=damp,handoff=meta['handoff_a_s']+SHIFT)
 m=summarize(a,s,ledger)
 good=abs(m['final_roll_deg']+180)<6 and m['last_0_7_s_minimum_roof_load_n']>0 and m['maximum_absolute_euler_deg']['pitch']<15 and m['maximum_absolute_euler_deg']['yaw']<28
 if tag:
    b=read(36,'b')
    ix=np.flatnonzero(s[:,11]>0)[0]
    gap=projection_clearance(a[ix:],b[ix:]).min()
    m.update(component_margin_m=gap)
    assert gap>0
    s[:,12:20]=s[:,[13,12,15,14,17,16,19,18]]
    for k,z in [('a',a),('structure',s)]:
        header=(d/f'42{k}.csv').open().readline().strip()
        np.savetxt(target/f'{tag}{k}.csv',z,delimiter=',',header=header,comments='',fmt='%.9f')
 return dict(roof_damping=damp,ixx=ixx,bevel=bevel,scale=scale,n=n,mu=mu,tag=tag,ok=bool(good),**m)
if __name__=='__main__':
 target.mkdir(exist_ok=True)
 args=[(float(x),int(y),float(z),int(t),*(list(map(float,more)) if more else [645.,.6602095478396529])) for x,y,z,t,*more in [s.split(',') for s in sys.argv[2:]]]
 with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
    rows=[]
    for a in ex.map(calc,args):
        rows.append(a);print(a['ixx'],a['bevel'],a['scale'],a['n'],a['ok'],*(round(a[k],3) for k in ['final_roll_deg','peak_roof_set_m','last_0_7_s_travel_m','last_0_7_s_minimum_roof_load_n']),np.round(list(a['maximum_absolute_euler_deg'].values()),2),flush=True)
 (target/(sys.argv[1]+'.json')).write_text(json.dumps(rows,indent=2)+'\n')
