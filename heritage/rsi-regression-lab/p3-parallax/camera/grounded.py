"""Independent far-side tires and lower subframe, ray-intersected in the moving axle frame."""
import torch as t, numpy as np, math,inspect
from pathlib import Path
import render as m
def underside(i,P,B,p,back,ground,grain):
    sat=m.sat
    (cx,cy,cz),(dx,dy,dz)=m.rays(P)
    # A shallow extruded floor pan in the moving sprung body coordinates.
    (x,y,z),(u,v,w)=m.rays(B)
    front=m.x*0+.01;rear=front+50
    for origin,ray,a,b in [(x,u,-.685,.712),(y,v,.175,.435),(z,w,-1.99,1.94)]:
        ray=t.where(ray.abs()<1e-6,1.e-6,ray)
        l=(a-origin)/ray;h=(b-origin)/ray
        front=t.maximum(front,t.minimum(l,h));rear=t.minimum(rear,t.maximum(l,h))
    # Bevel the rocker ends, rear diffuser and cross-member corners.
    for sign in (-1,1):
        for sx,sy,sz,limit in [(0,-1,sign*.34,.34*1.50-.176),
                                (1,0,sign,2.34),(-1,0,sign,2.30),
                                (0,-1,sign*.59,.59*1.66-.237)]:
            c0=sx*x+sy*y+sz*z
            q=sx*u+sy*v+sz*w
            val=(limit-c0)/t.where(q.abs()<1e-6,1e-6,q)
            front=t.where(q<0,t.maximum(front,val),front)
            rear=t.where(q>0,t.minimum(rear,val),rear)
    a=sat((rear-front)*78)
    st=z+front*w
    albedo=(13+.65*t.cos(47*st)+.4*t.sin(25*st)+.026*grain)
    # Tangent-plane contact penumbrae at the actual right wheel positions.
    zground=(-cy/dy.clamp_max(-.000001)).clamp(0,90)
    gx=cx+dx*zground;gz=cz+dz*zground
    shadow=t.exp(-((gx+.739)/.235)**2-((gz.abs()-1.40)/.246)**2)
    back=back*(1.-.56*shadow)
    out=t.lerp(back,m.gpu([1.05,1.01,.95])[:,None,None]*albedo,a)
    depth=t.where(a>.5,front,front*0+100)
    tr=m.trace[i]
    p['far']=[]
    for j in [0,1]:
        steer=p['steer'] if not j else 0.
        angle=math.atan2(math.sin(steer),math.cos(steer)+.86/2.8*math.sin(steer))
        c,s=math.cos(angle),math.sin(angle)
        axle=-.739;station=1.4-2.8*j;load=p['loads'][2*j+1]
        r=.3392;centre=r-load/245000.
        # Coordinates of the ray, expressed along axle and rolling direction.
        x0=c*(cx-axle)-s*(cz-station);rx=c*dx-s*dz
        z0=s*(cx-axle)+c*(cz-station);rz=s*dx+c*dz
        y0=cy-centre
        aa=rz*rz+dy*dy;bb=z0*rz+y0*dy
        ds=bb*bb-aa*(z0*z0+y0*y0-r*r);root=t.sqrt(ds.clamp_min(0))
        enter=(-bb-root)/aa.clamp_min(1e-8);leave=(-bb+root)/aa.clamp_min(1e-8)
        rx=t.where(rx.abs()<1e-6,1e-6,rx)
        first=(-.119-x0)/rx;last=(.119-x0)/rx
        near=t.maximum(enter,t.minimum(first,last));far=t.minimum(leave,t.maximum(first,last))
        side=x0+near*rx;vert=cy+near*dy;along=z0+near*rz
        edge=sat((far-near)*90)*sat((vert+.003)*235)*sat(near*8)*sat((depth-near)*82)
        phase=float(tr[9+j*2])
        tread=sat((.116-side.abs())*230)
        ribs=5*t.exp(-((side.abs()-.054)/.009)**2)+3*t.exp(-(side/.007)**2)
        stance=sat(vert/.10)
        rubber=(19.+5.5*stance+tread*(1.4*t.sin(29*(t.atan2(vert-centre,along)+phase))-ribs)+.045*grain)
        rubber*=.56+.44*sat((.41-vert)*6)
        rubber*=.53+.47*sat(vert/.092)
        rubber+=3.8*t.exp(-((t.sqrt((vert-centre)**2+along**2)-.306)/.005)**2)*(1-tread)
        out=t.lerp(out,m.gpu([1.06,1.02,1.])[:,None,None]*rubber,edge)
        depth=t.where(edge>.5,near,depth)
        p['far'].append({'contact':m.xy(P,[axle,0,station]).tolist(),'hub_z':centre,'load':load,'angle':angle,'phase':phase})
    m.under_mask=(depth<70).to(t.float32)
    return out
def enable():
    code=inspect.getsource(m.render)
    code=code.replace(' U,V=chart(B);',' back=underside(i,P,B,p,back,ground,grain)\n U,V=chart(B);')
    assert code.count('underside(')==1
    code=code.replace("*(1-a)*(.95", "*(1-t.maximum(a,under_mask))*(.95")
    code=code.replace("aft*(1-a*.91)","aft*(1-t.maximum(a,under_mask)*.91)")
    code=code.replace(' # Distant reflections', ''' # Physical markings at a constant interval along the apron. Keep the full timebase.
 # Pair of fan stripes at the edge and centreline references.
 worn=sat(.80+.024*grain)
 rail=smooth((.082-((gy+1.35).abs()))*22)*smooth((1.6-((gx+.5)%5.-2.5).abs())*14)
 blocks=smooth((.28-((gx+2.5)%5.-2.5).abs())*13)
 border=smooth((.68-((gy+2.4)%4.8-2.4).abs())*23)
 stripe0=smooth((.058-((gy+2.4)%4.8-2.4).abs())*24.)
 street+=(blocks*border*95+stripe0*37+rail*80)*worn*(1-fade)
 # Fixed runway thresholds. Pairs spaced ten metres with a midpoint marker.
 if stage==6:
    dist=((gx+5.)%10.-5.).abs()
    full=smooth((.21-dist)*24)*smooth((1.9-((gy+2.)%4.-2.).abs())*16)
    half=smooth((dist-4.77)*24)*smooth((1.14-((gy+2.)%4.-2.).abs())*17)
    enamel=gpu([149.,158.,161.])[:,None,None]+.32*grain
    street=t.lerp(street,enamel,sat(full+half)*worn*.78*(1-fade))
 # Distant reflections''')
    code=code.replace("slab=tex(wall,fu,",'''# Keep distant rays inside the surveyed field. Beyond 150m compress azimuth continuously.
 fu=t.where(fu<1800.,1800.*t.exp(((fu-1800.)/1800.).clamp_max(0)),fu)
 slab=tex(wall,fu,''')
    start=code.index('    for a0 in trails:')
    end=code.index('    # Nominal',start)
    code=code[:start]+"""    for a0,lateral in zip(trails,(-.86,.86)):
        off,burn=tex(a0,400+gx*100,gy*0)
        # Each contact advances along world X. Do not show rubber before it is laid.
        behind=X-1.4*c-lateral*s-gx
        profile=t.exp(-sq((gy-off)/.087))
        touched=smooth((behind-.012)/.26)
        pigment=.32*profile*burn*touched*sat(.65+grain*.017)
        street*=1-pigment
""" +code[end:]
    code=code.replace("haze=t.exp", "haze=t.exp").replace("min(.47,abs(beta)*1.4+.04)", "min(.64,abs(beta)*1.76+.04)")
    code=code.replace("u*1.55","u*1.73")
    code=code.replace("(.11+zeta*.48)","(.13+zeta*.58)")
    code=code.replace(" # A weathered white",''' # A continuous yellow apron edge provides a fixed lateral reference.
 edge=smooth((.063-((gy-.925).abs()-.104).abs())*33)
 street+=edge*sat(.70+.026*grain)*gpu([0,56.,92.])[:,None,None]*(1-fade)
 # A weathered white''')
    # Replace moving image-space wheel blobs with shadows before tire occlusion.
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
    m.underside=underside
    exec(compile(code,'wheel-contact','exec'),m.__dict__)
