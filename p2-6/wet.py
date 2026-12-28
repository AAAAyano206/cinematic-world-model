"""P2. One exposure clock. World plane, measured facade, depth layers and articulated wheels."""
import os,sys,time,json,math,subprocess as sp
from pathlib import Path
import numpy as np,cv2 as cv,torch as t,torch.nn.functional as F,imageio_ffmpeg
d=Path(__file__).resolve().parent
start=time.monotonic();t.set_grad_enabled(False);t.set_num_threads(1);cv.setNumThreads(1)
stage=int(sys.argv[1]);name=sys.argv[2];mode=sys.argv[3]
def gpu(a):return t.as_tensor(a,device='cuda',dtype=t.float32)
def read(f):return cv.imread(str(d/f),-1)
def img(a):
 if a.ndim==2:a=a[...,None]
 return gpu(np.ascontiguousarray(a)).permute(2,0,1)[None].contiguous()
def tex(a,u,v,border='border'):
 h,w=a.shape[2:];return F.grid_sample(a,t.stack((u*(2/(w-1))-1,v*(2/(h-1))-1),-1)[None],align_corners=True,padding_mode=border)[0]
def sat(x):return x.clamp(0,1)
def smooth(x):
 a=sat(x);return a*a*(3-2*a)
def sq(x):return x*x
def blur(a,n):return F.avg_pool2d(a,(1,n),1,(0,n//2))
def plane(f,n):return blur(img(read(f)),n)
trace=np.loadtxt(d/'trace.csv',delimiter=',',skiprows=1)
zero=trace[120,3:5]
car=read('car.png');masks=[read(s+'.png') for s in ('body','glass','paint')]
Y0,X0=np.mgrid[440:865,150:1390]
alpha=masks[0]/255.
# Desaturate the interior of wheel wells so the original tyre does not follow suspension.
for cx,cy in [(399,750),(1139,749)]:
 dist=np.hypot(X0-cx,Y0-cy)
 cavity=(dist<96)&(Y0<789)
 car[cavity&(dist<91)]=np.array([11,10,10])
 alpha[cavity]=1.
cab=((X0>660)&(X0<822)&(Y0<583)&(Y0>501))
# Driver and seat are opaque in the near glass. External reflection remains.
masks[1][cab&(X0>753)&(Y0<582)&(Y0>506)]=0
masks[1][cab&(Y0>560)&(X0<756)]=0
chassis=img(np.dstack([car.astype('f'),alpha,masks[1]/255.,masks[2]/255.]).astype('f'))
source=img(read('car.png'));probe=plane('probe.jpg',15)
wall=plane('hangar.jpg',3);road=img(read('road.jpg'))
if stage>=6:
 road_kernels=[blur(road,k)for k in (5,9,13,17)]
 wall_kernels=[plane('hangar.jpg',k) for k in (3,5,7)]
H,W=720,1280
y,x=t.meshgrid(t.arange(H,device='cuda',dtype=t.float32),t.arange(W,device='cuda',dtype=t.float32),indexing='ij')
xx,yy=x[:224,:224],y[:224,:224]
pi=math.pi
def pose(T):
 p=float(np.clip(T*1200+120,0,len(trace)-1.01));i=int(p)
 s=trace[i]+(trace[i+1]-trace[i])*(p-i)
 _,distance,v,af,ar,b,pit,zf,zr,hf,hr,lf,lr=s.tolist()
 if stage==1:b=pit=zf=zr=hf=hr=0
 # Leftwards travel in world X. C tracks offset behind the optical subject.
 f=1770.;z=8.93;dx=-.16;hc=1.415;hor=238.
 if stage>=4:
    z+=.73*math.cos(T*1.5+.44)
    dx=-.07-.31*math.cos(1.49*T)+.04*math.sin(2.4*T)
    hc+=.044*math.cos(T*2.3)+.0029*math.sin(19*T)+.0017*math.sin(33*T)
    hor+=5.*math.sin(T*1.81)+.51*math.sin(17*T)+.31*math.sin(32*T)
 scale=f/z;mid=640-dx*scale;bottom=hor+hc*scale
 return dict(time=T,s=distance,v=v,pitch=pit,body=b,f=f,z=z,dx=dx,X=23-distance,mid=mid,bottom=bottom,scale=scale,h=hc,hor=hor,wheels=[[af-zero[0],zf,hf,lf],[ar-zero[1],zr,hr,lr]])
def wheel(frame,p,j,shutter):
 phase,hub,ground,load=p['wheels'][j]
 sc=p['scale'];r=sc/264.
 cx,cy=[(399.,750.),(1139.,749.)][j]
 wx=p['mid']+(-1.4+2.8*j)*sc;wy=p['bottom']-(.33+hub)*sc
 ix=int(wx)-112;iy=int(wy)-112
 u=(xx+ix-wx)/r;g=(yy+iy-wy)/r
 contact=(.33+hub-ground)*264
 # Loaded radius truncation and sidewall bulge. Static radial deflection from wheel load.
 deform=load/(228000 if j==0 else 242000)*264 if stage>=2 else 2.
 X=u/(1+(.006*deform)*sat((g-55)/31))
 R=(sq(X)+sq(g)+1e-6).sqrt();outer=87.12+deform*.96
 mask=sat((outer-R)*.84+.49)*sat((contact-g)*.93+.45)
 # Crown and rim rotate about the axle. Uniform inner rotor, fixed caliper at the trailing side.
 n=11 if stage>=4 else 3
 a=phase+(t.arange(n,device='cuda')[:,None,None]-(n-1)*.5)*(p['v']/.33*shutter/n)
 ca,sa=t.cos(a),t.sin(a)
 # Inverse map into the chart. Front contact velocity cancels world translation.
 ux=ca*X-sa*g;vy=sa*X+ca*g
 phaseScale=sat((R-70)/19)*.035+1
 spoke=tex(source,((cx-150)+ux/phaseScale).reshape(-1,224),((cy-440)+vy/phaseScale).reshape(-1,224))
 spoke=spoke.reshape(3,n,224,224).mean(1)
 side=tex(source,(cx-150)+X/phaseScale,(cy-440)+g/phaseScale)
 face=smooth((R-68)/7)
 rot=spoke*(1-face)+(side*.61+spoke*.39)*face
 rot*=1-.39*sat((-g-56)/34)-.25*sat((g-72)/17)
 if stage>=3:
    rot*=1+.1*math.sin(p['s']*.43+j*.92)*sat((80-R)/8)
    rot+=sat(1-(sq(X-39)+sq(g+36))/600)*4.5
 roi=frame[:,iy:iy+224,ix:ix+224]
 roi.copy_(roi*(1-mask)+rot*mask)
 return [float(wx),float(wy),float(contact*r),float(phase)]
def render(frame_id,sh,light,turb):
 T=frame_id/120.;p=pose(T)
 v=p['v'];sc=p['scale'];f=p['f'];bottom=p['bottom'];hor=p['hor'];mx=p['mid'];z=p['z'];r=sc/264
 X=p['X'];C=X+p['dx']
 # Perspective rays meet facade and ground. Blur each layer over exposure, with local depth.
 dx=x-640;dy=y-hor
 D=z+20;depth=(f*p['h']/dy.clamp_min(.01)).clamp(max=D)
 groundX=C+depth/f*dx
 if stage>=6:
    # Continuous exposure control and depth-correct motion kernels.
    sh=min(.00825,sh*(11.5/v)**.42)
 slab=tex(wall,(C+dx*D/f+44)*56,896-(p['h']-dy*D/f)*56)
 # Mirror only outside the field of travel at the distant pavement borders.
 tx=4199.5-((groundX*140).abs()-4199.5).abs()
 tx=t.where(groundX>0,4199.5+tx,4199.5-tx)
 if stage>=6:
    q=max(0,min(2.999,(sh*v*140-5)/4));k=int(q)
    street=t.lerp(tex(road_kernels[k],tx,(depth-z+5.4)*50),tex(road_kernels[k+1],tx,(depth-z+5.4)*50),q-k)
    q=max(0,min(1.999,(sh*v*56-3)/2));k=int(q)
    slab=t.lerp(tex(wall_kernels[k],(C+dx*D/f+44)*56,896-(p['h']-dy*D/f)*56),tex(wall_kernels[k+1],(C+dx*D/f+44)*56,896-(p['h']-dy*D/f)*56),q-k)
 else:street=tex(road_t,tx,(depth-z+5.4)*50)
 fade=sat((depth-z-4)/16)
 street=street*(1-.16*fade)+slab*.16*fade
 # Longitudinal wet specular streaks pick up colors reflected from the hangar.
 stream=tex(wall,(groundX+44)*56,820-(depth-z)*9)
 street+=((stream-96)*.095)*(1-fade)
 ground=smooth((dy-f*p['h']/D+7+1.8*t.sin(groundX*.78))/24)
 track=(groundX-X);cross=depth-z
 shade=t.exp(-sq((track/2.22)**2)-sq((cross-.38)/1.55))
 feet=t.exp(-sq((track.abs()-1.4)/.39)-sq(cross/.29))
 street*=1-.51*shade-.35*feet
 contactAO=t.exp(-sq((track.abs()-1.4)/.194)-sq(cross/.129))
 street*=1-.58*contactAO
 # Short dark, broken wheel reflections below the two wet contact patches.
 street*=1-.24*t.exp(-sq((track.abs()-1.4)/.287)-sq((cross+.55)/1.2))
 street*=1-.045*sat((y-600)/120)
 back=slab*(1-ground)+street*ground
 # Inverse camera map in local car coordinates. Front x is negative. Upward pitch raises the nose.
 s=(x-mx)/r;h=(y-bottom)/r+87.12
 pit=p['pitch'];U=s+h*pit+769;V=h-s*pit+749.5+p['body']*264
 # Different depths for door, glass and driver on a tracking dolly.
 depthLayer=smooth((591-V)/48)*.265
 if stage>=5:
    U=U+depthLayer*((p['dx']+.16)*264/z+(s/z)*(1-z/8.93))
    V=V+depthLayer*((p['h']-1.415)*264/z+((h+290)/z)*(1-z/8.93))
    V=V+smooth((U-685)/75)*smooth((817-U)/20)*smooth((585-V)/36)*(1.45*math.sin(6*T)-p['body']*129)
 obj=tex(chassis,U-150,V-440,'zeros')
 rgb=obj[:3];a=obj[3];glass=obj[4];paint=obj[5]
 if stage>=3:
    # View-dependent reflection coordinates move across curved paint and partially transmitting glass.
    line=U-769;au= (X+line/264)*56+2464+line*.87+27*t.sin(line*.016)+105*t.sin((V-580)*.034)
    av=788+97*t.sin((V-628)*.045)+line*.026
    reflection=tex(wall,au,av)
    trans=tex(wall,(C+dx*D/f+44)*56,896-(p['h']-dy*D/f)*56)
    refl=tex(probe,(line*.34+X*15+1160+14*t.sin(V*.028)),121+39*t.sin((V-515)*.038))
    rgb=rgb+light*paint*((reflection-89)*.125+(refl-111)*.047)
    rgb=rgb+glass*((trans-85)*.31+(reflection-82)*.093)*light
    rgb+=light*smooth((V-484)/25)*smooth((582-V)/12)*smooth((U-675)/35)*smooth((820-U)/15)*(reflection-90)*.055
    rgb*=1+.053*light*math.sin(X*.31)
 # Recessed chassis under sill. Contact occlusion underneath both axles.
 dark=smooth((795-V)/8)*smooth((V-706)/11)*smooth((505-(U-769).abs())/13)
 back=back*(1-dark)+dark*10.
 # Contact shadows are measured in screen coordinates for the near field.
 fineWet=tex(road,tx,(depth-z+5.4)*50)
 for sign in (-1,1):
    foot=sq((x-mx-sign*1.4*sc)/(.14*sc))+sq((y-bottom)/(.022*sc))
    back*=1-.86*t.exp(-foot*.82)
    local=(x-mx-sign*1.4*sc)/sc
    near=(y-bottom)/sc
    wet=t.exp(-sq(local/.33)-sq((near-.17)/.20))
    back*=1-.43*wet
    back+=wet*(.31*(fineWet-88)+4.7)*smooth(near*19)
 if stage>=6:
    # Ground mirror below the sill, roughness streaks along the moving road.
    rho=(y-bottom)/sc
    uv=tex(chassis,U-150+.28*(fineWet.mean(0)-88),837-440-(y-bottom)/r)
    spec=smooth(rho*10)*t.exp(-rho.clamp_min(0)*4)*uv[3]*.16
    # Moist, granular aggregate from the same ground material at a finer shutter.
    fine=tex(road,tx,(depth-z+5.4)*50)
    back+=(fine-street.mean(0).unsqueeze(0).clamp(58,138))*.06*ground
    back+=(fine-tex(road_t,tx,(depth-z+5.4)*50))*.29*ground
    back=back*(1-spec)+uv[:3]*spec
    # Narrow environmental glint across paint. Continuous illumination transfer on shoulder.
    shine=tex(probe,1450+line*.53+X*27,124+24*t.sin((V-593)*.078))
    rgb+=paint*t.exp(-sq((V-626+.03*line)/55))*(shine-118)*.085
    # Separate the baked lower crease highlight, transfer window radiance from above the wall base.
    band=paint*t.exp(-sq((V-737+.033*line)/20))*smooth((340-line.abs())/86)
    window=smooth((V-485)/16)*smooth((581-V)/12)*smooth((U-678)/60)*smooth((1114-U)/64)
    through=tex(wall,(C+dx*D/f+44)*56,728+dy*.83)
    panel=tex(wall,2464+X*56+line*1.68+65*t.sin(V*.05),655+104*t.sin(V*.046))
    sheen=sat((panel.mean(0)-47)/119)
    rgb=rgb*(1+band*(sheen*.61-.31)*light)
    rgb+=paint*(panel-98)*(.062*light)*t.exp(-sq((V-646)/67))
    rgb+=glass*(through-96)*(.21*light)
    rgb+=window*(through-102)*.074
    rgb+=window*(panel-94)*.048
    rgb=t.clamp(rgb,min=5)

 # Optical edge spread is small relative to the window trim.
 a=F.avg_pool2d(a[None,None],3,stride=1,padding=1)[0,0]*.34+a*.66
 out=back*(1-a)+rgb*a
 wf=wheel(out,p,0,sh);wr=wheel(out,p,1,sh)
 if stage>=5:
    # Fine camera response and soft wet-tyre spray behind the rolling contact patches.
    for wx,wy,rad,_ in [wf,wr]:
        q=(x-wx)/sc;b=(wy+rad-y)/sc
        trail=sat(q*3)*t.exp(-q.clamp_min(0)*1.85-sq((b-.048*q)/(.055+.072*q.clamp_min(0))))
        out+=trail*(v/13.)**2*turb*15
    out=out*(1-.04*(sq(dx/640)+sq((y-360)/360)))+1.1
    out+=t.randn_like(x)*1.12
 p['projected']=[wf,wr]
 return out,p
def setup(sh):
 global road_t
 road_t=blur(road,2*int(sh*11.7*140/2)+1)
def frame(i,sh,l,m):
 a,p=render(i,sh,l,m)
 return a.clamp_(0,255).round().byte().permute(1,2,0).contiguous().cpu().numpy(),p
def run(sh,l,m):
 t.manual_seed(116);setup(sh)
 if mode=='test':
    for i in [0,120,240,360,479]:
        a,p=frame(i,sh,l,m);cv.imwrite(str(d/f'{name}-{i}.jpg'),a,[1,95])
    return
 cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-f','rawvideo','-pixel_format','bgr24','-video_size','1280x720','-framerate','120','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-threads','3','-movflags','faststart','-y',str(d/f'{name}.mp4')]
 proc=sp.Popen(cmd,stdin=sp.PIPE)
 log=[]
 try:
    for i in range(480):
        a,p=frame(i,sh,l,m);proc.stdin.write(a.tobytes());log.append(p)
 finally:proc.stdin.close()
 assert proc.wait()==0
 (d/f'{name}.json').write_text(json.dumps(dict(stage=stage,driver=t.cuda.get_device_name(),torch=t.__version__,seconds=time.monotonic()-start,shutter=sh,light=l,mist=m,frames=log)))
if __name__=='__main__':run(*map(float,sys.argv[4:7]))
