"""Independent resampling after the first OOD failure. No old holdout labels in training."""
import generate as g
import sys,time,numpy as np
from pathlib import Path
def varied(i):
    r=np.random.default_rng(73190200+i)
    lo,hi=(.373,.402)
    if i>=1072:lo,hi=(.370,.3729) if i%2 else (.4021,.405)
    return [r.uniform(lo,hi),r.uniform(.14,.29),r.uniform(19000,41000),r.uniform(11500,19000)]
if __name__=='__main__':
    g.setting=varied
    start=time.time()
    with g.ProcessPoolExecutor(int(sys.argv[1])) as pool:list(pool.map(g.build,range(*map(int,sys.argv[2:]))))
    print('elapsed',round(time.time()-start,1))
