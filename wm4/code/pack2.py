import numpy as np
from pathlib import Path
for name,ran in [('fit',range(288,960)),('hold',range(960,1136))]:
    g=[];s=[];p=[]
    for i in ran:
        with np.load(f'data/{i:03}.npz') as z:
            assert z['ok'].all() and np.isfinite(z['s']).all()
            g.extend([i,i]);s.extend(z['s']);p.extend([list(z['params'])+[b] for b in (0,1)])
    s=np.array(s);p=np.array(p,dtype='f')
    assert (s[::2,:8]==s[1::2,:8]).all()
    np.savez_compressed(name,s=s,p=p,g=g)
    if name=='fit':print(len(g),np.percentile(s[1::2,-1,5],[0,25,50,75,100]))
    else:np.savez('challenge',h=s[:,:8,:25],p=p)
