"""Guard the physics and uncut timeline across retakes. Run from a published checkout."""
from pathlib import Path
import gzip, json, hashlib
import numpy as np
r=Path(__file__).resolve().parents[1]
def read(folder,name):
    with gzip.open(r/f'p7-{folder}/{name}.json.gz') as f:
        return json.load(f)['frames']
ref=read('6b','master')
data=json.loads((r/'media.json').read_text())
for row in json.loads((r/'p7-6c/all.json').read_text()):
    label=row['name']
    v=read('6c',label)
    assert len(v)==len(ref)==480
    for i,(a,b) in enumerate(zip(ref,v)):
        assert a['time']==b['time']==i/120
        for car in ['a','b']:
            for key in ['X','Y','yaw','speed','pitch','roll','phases','loads','plastic_m','normal_force_n']:
                assert a[car][key]==b[car][key],(label,i,car,key)
        for key in ['roof_load','roof_m']:
            assert a['a'][key]==b['a'][key]
        if label=='line':
            assert a['camera']==b['camera'] and a['origin']==b['origin'] and a['scale']==b['scale']
    file='normal' if label=='line' else label
    assert row['sha256']==data['p7-6c/'+file+'.mp4']['sha256']
    print(label,'480/480')
s=np.genfromtxt(r/'refine/63structure.csv',delimiter=',',names=True)
off=np.flatnonzero(s['force']>0)[-1]+1
for key in ('door','front','pillar','sill','permanent','work'):
    assert np.ptp(s[key][off:])==0
for key in ('force','trip','load','roof'):
    print(key,s['t'][np.flatnonzero(s[key]>0)[0]],s[key].max())
assert s['roof'].max()>.01 and (s['load'][s['t']>=3.3]>0).all()
assert np.min(np.diff(s['roof']))>=0
assert not ((np.diff(s['roof'])>0)&(s['load'][1:]==0)).any()
print('Old damage constant from',s['t'][off],s['door'][-1],s['front'][-1])
