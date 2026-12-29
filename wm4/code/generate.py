"""Paired four-second teacher runs. Group, never window, is the split unit."""
import sys,time,json
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path.cwd()))
from cinematic_vehicle_dynamics import Config,simulate
def setting(i):
    if not i:return [.38726,.20,27500.,15000.]
    rng=np.random.default_rng(2026122900+i)
    lo,hi=(.381,.394) if i>=24 else ((.374,.380) if i%2 else (.395,.401))
    return [rng.uniform(lo,hi),rng.uniform(.14,.29),rng.uniform(19000,41000),rng.uniform(11500,19000)]
def build(i):
    p=Path('data')/f'{i:03}.npz'
    if p.exists():return
    steer,mu,yld,damp=setting(i);out=[];flags=[]
    try:
        for curb in (False,True):
            c=Config(steering_gain=steer,curb=curb,roof_mu=mu,roof_yield_n=yld,roof_damping=damp)
            r=simulate(c)
            # Position, yaw/pitch/roll, wheel phases (each car), permanent door and roof, contact peaks.
            def car(x):return x[:-1:10,[1,2,14,3,12,13,8,9,10,11]]
            d=r.damage
            peak=d[1:,[6,11,9]].reshape(480,10,3).max(axis=1)
            out.append(np.c_[car(r.a),car(r.b),d[:-1:10,[5,12,13,14,15]],peak])
            flags.append(r.metrics['qualified_clearance'])
        np.savez_compressed(p,s=np.array(out,dtype='f'),params=setting(i),ok=flags)
        print(i,flags,round(out[1][-1,5],2),flush=True)
    except (ValueError,ArithmeticError) as exc:print(i,'invalid',exc,flush=True)
if __name__=='__main__':
    Path('data').mkdir(exist_ok=True)
    start=time.time()
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:list(pool.map(build,range(*map(int,sys.argv[2:]))))
    print('elapsed',round(time.time()-start,1))
