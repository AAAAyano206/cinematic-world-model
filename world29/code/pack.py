"""Keep the test outcomes outside the learning workspace."""
from pathlib import Path
import numpy as np
import json,hashlib
for split,ids in [('fit',range(24,288)),('hold',range(24))]:
    pairs=[]; params=[]; groups=[]
    for i in ids:
        with np.load(f'data/{i:03}.npz') as z:
            if not z['ok'].all() or not np.isfinite(z['s']).all():
                print('excluded pair',i);continue
            assert z['s'].shape==(2,480,28)
            groups.extend([i,i]);pairs.extend(z['s']);params.extend([list(z['params'])+[b] for b in (0,1)])
    x=np.asarray(pairs,dtype='f')
    assert np.allclose(x[::2,:8],x[1::2,:8])
    np.savez_compressed(split,s=x,p=np.array(params,dtype='f'),g=groups)
    print(split,len(groups),hashlib.sha256(x.tobytes()).hexdigest())
    if split=='fit':
        print(np.percentile(x[1::2,-1,5],[0,5,25,50,75,95,100]))
        print(x.std((0,1)).round(4),x[:,0].std(0))
