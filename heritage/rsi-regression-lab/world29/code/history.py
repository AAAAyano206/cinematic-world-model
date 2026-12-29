import numpy as np
for name,source,rows in [('validation','fit',64),('challenge','hold',48)]:
    z=np.load(source+'.npz')
    np.savez(name,h=z['s'][:rows,:8,:25],p=z['p'][:rows])
