"""Deterministic regression experiment. A review triggers a source transformation, not model training."""
import sys
from pathlib import Path
base=Path(__file__).resolve().parents[1]
review=(base/'second-review/README.md').read_text()
assert ('轮底' in review and '淡灰亮边' in review) or '轮下灰影' in review
p=Path(sys.argv[1])/'contacttime.py'
s=p.read_text()
anchor="    m.underside=underside"
assert s.count(anchor)==1
s=s.replace(anchor,'''    # Replace moving image-space wheel blobs with shadows before tire occlusion.
    start=code.index(' shadow=t.exp(-sq(sq(localZ')
    end=code.index(' back=t.lerp(slab',start)
    code=code[:start]+""" shadow=t.exp(-sq(sq(localZ/2.22))-sq(localX/.94))
 street*=1-.66*shadow
 p['contact_axes']=[]
 for j in (0,1):
    steer=p['steer'] if not j else 0.
    angle=math.atan2(math.sin(steer),math.cos(steer)-.86/2.8*math.sin(steer))
    co,si=math.cos(angle),math.sin(angle)
    u0=localX-.7395;v0=localZ-(1.4-2.8*j)
    lat=co*u0-si*v0;longi=si*u0+co*v0
    r=.3392;drop=min(.06,max(0.,p['loads'][2*j]/245000.))
    L=math.sqrt(r*r-(r-drop)**2)
    p['contact_axes'].append([.126,L,angle])
    # Ground radiance reaches the camera only via rays not covered by the tire.
    penumbra=t.exp(-sq(lat/.211)-sq(longi/(L+.138)))
    core=t.exp(-sq(sq(lat/.137))-sq(sq(longi/(L+.025))))
    street*=1-.53*penumbra-.39*core
"""+code[end:]
    start=code.index('    wet=t.exp')
    end=code.index(' out=out*(1-.05',start)
    # Keep road marks. Suppress unoccluded screen-space mist and aft bloom.
    code=code[:start]+code[end:]
    m.underside=underside''')
compile(s,'grounded.py','exec')
(base/'camera/grounded.py').write_text(s)
