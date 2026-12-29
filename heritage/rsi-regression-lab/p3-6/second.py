"""P3. Projective body charts, four-wheel clock, oblique rolling tires and wet apron."""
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
 h,w=a.shape[2:];return F.grid_sample(a,t.stack((u*(2/(w-1))-1,v*(2/max(h-1,1))-1),-1)[None],align_corners=True,padding_mode=border)[0]
def sat(x):return x.clamp(0,1)
def smooth(x):
 a=sat(x);return a*a*(3-2*a)
def sq(x):return x*x
def blur(a,n):return F.avg_pool2d(a,(1,n),1,(0,n//2))
def plane(f,n):return blur(img(read(f)),n)
def project(params):
    a,dist,h,f,aim,shift,roll=params
    yaw=np.radians(a);tilt=np.arctan2(h-aim,dist)
    eye=np.array([np.sin(yaw)*dist,h,np.cos(yaw)*dist])
    r=np.array([np.cos(yaw),0,-np.sin(yaw)])
    look=np.array([0,aim,0])-eye;look/=np.linalg.norm(look)
    down=np.cross(look,r);B=np.array([r,down,look])
    c,s=np.cos(np.radians(roll)),np.sin(np.radians(roll))
    R=np.array([[c,-s,0],[s,c,0],[0,0,1]])@B
    K=np.array([[f,0,768+shift],[0,f,512],[0,0,1.]])
    return K@np.column_stack([R,-R@eye])
def xy(P,X):
    y=np.asarray(X)@P[:,:3].T+P[:,3]
    return y[...,:2]/y[...,2:]
view=int(sys.argv[4]);gain=float(sys.argv[5]);exposure=float(sys.argv[6])
suffix=f'{view:02d}'
base=json.load(open(d/'cams.json'))[str(view)]
P0=project(base);trace=np.loadtxt(d/f'{stage}.csv',delimiter=',',skiprows=1)
trace=np.array([np.interp(np.arange(481)/120.,trace[:,0],row) for row in trace.T]).T
acc=np.gradient(trace[:,4])*120-trace[:,5]*trace[:,6]
brake=np.convolve(np.clip((-acc-1)/2,0,1),np.ones(11)/11,'same')
src=read('car.png');source=img(src)
if view==3:
 car=np.zeros((1024,1536,3),np.uint8);car[440:865,150:1390]=src
 def layer(n):
    a=np.zeros((1024,1536),np.uint8);a[440:865,150:1390]=read(n+'.png');return a
 body,glass,paint=map(layer,['body','glass','paint']);lamp=np.zeros_like(body);tire=lamp.copy()
 cv.fillPoly(lamp,[np.int32([[1307,605],[1341,600],[1346,621],[1322,623]])],255)
 wheels=[dict(hub=[cx,cy],outer=[cx,cy,89,89,0],ground=[cx,837])for cx,cy in ((399,750),(1139,749))]
else:
 car=read('car'+suffix+'.png')
 body,glass,paint,lamp,tire=[cv.imread(str(d/(k+suffix+'.png')),0) for k in ('body','glass','paint','lamp','tire')]
 wheels=json.load(open(d/('wheels'+suffix+'.json')))
cover=img((body.astype('f')/255.)*(1-tire/255.))
# Tangent-space trace Y of the two rear contacts for each world abscissa.
trails=[]
for l in (-.86,.86):
    heading=trace[:,3];cs=np.cos(heading);sn=np.sin(heading)
    xtrace=trace[:,1]-1.4*cs-l*sn;ytrace=trace[:,2]-1.4*sn+l*cs
    assert np.min(np.diff(xtrace))>0
    strength=np.clip((abs(trace[:,5]/trace[:,4])-.055)*4,0,1)
    axis=np.arange(16000)/100-4
    trails.append(img(np.stack([np.interp(axis,xtrace,arr,left=0,right=0)for arr in (ytrace,strength)],-1)[None]))
yy,xx=np.mgrid[:1024,:1536]
for w in wheels:
 cx,cy,rx,ry,deg=w['outer'];ax=np.radians(deg)
 u=xx-cx;v=yy-cy;rad=np.hypot((np.cos(ax)*u+np.sin(ax)*v)/rx,(np.cos(ax)*v-np.sin(ax)*u)/ry)
 cavity=((rad<1.045)|(tire>100))&(yy<cy+.45*ry)&(abs(u)<rx*2)
 car[cavity]=[11,10,10];body[cavity]=255
# Reflected light on front glass. Hold dark driver silhouette.
driver=((xx-[0,0,890,789,564][view])**2/46**2+(yy-538)**2/46**2<1)
glass[driver]=glass[driver]//5
chassis=img(np.dstack([car,body/255.,glass/255.,paint/255.,lamp/255.,cv.GaussianBlur(lamp,(0,0),7)/255.]).astype('f'))
wall=plane('field.jpg',7);probe=plane('probe.jpg',11)
a=read('road.jpg');a=np.clip(a[:,:,0:1].astype('f')*.75+a*.25,0,255)
a[(a[:,:,2]-a[:,:,0])>13]=90
road=img(a);streets=[blur(road,k) for k in (3,13,23,33)]
H,W=720,1280
y,x=t.meshgrid(t.arange(H,device='cuda',dtype=t.float32),t.arange(W,device='cuda',dtype=t.float32),indexing='ij')
xx,yy=x[:240,:240],y[:240,:240]
def rays(P):
 A=np.linalg.inv(P[:,:3]);return -A@P[:,3],[a*x+b*y+c for a,b,c in A.tolist()]
def pose(i):
 T,X,Y,yaw,v,w,rate,steer,fl,fr,rl,rr,pitch,roll,h,*loads=trace[i].tolist()
 beta=math.atan2(w,v);pan=-gain*(.44*yaw-.28*beta)+.018*math.sin(1.47*T-.7)
 cam=base.copy();cam[0]+=math.degrees(pan);cam[1]+=1.18*math.cos(1.45*T+.4)
 cam[2]+=.047*math.cos(2.68*T)+.003*math.sin(T*21)
 cam[6]=.19*math.sin(3.31*T)+.16*math.sin(T*1.1)
 zoom=[0,0,.79,.772,.868][view]
 cx=[0,0,800,770,722][view];cy=[0,0,574,580,585][view]
 ox=640+53*math.cos(1.61*T+.48)+43*math.sin(beta*4)
 oy=352+11*math.sin(2.14*T)+.58*math.sin(22*T)
 P=np.array([[zoom,0,ox-cx*zoom],[0,zoom,oy-cy*zoom],[0,0,1]])@project(cam)
 cr,sr=math.cos(roll),math.sin(roll);cp,sp=math.cos(pitch),math.sin(pitch)
 R=np.array([[cr,-sr,0],[sr,cr,0],[0,0,1]])@np.array([[1,0,0],[0,cp,sp],[0,-sp,cp]])
 M=np.eye(4);M[:3,:3]=R;M[:3,3]=np.array([0,.48+h,0])-R@[0,.48,0]
 return P,P@M,dict(time=T,X=X,Y=Y,yaw=yaw,speed=v,beta=beta,pan=pan,brake=float(brake[i]),pitch=pitch,roll=roll,steer=steer,phases=[fl,rl],loads=loads)
def chart(B):
 (cx,cy,cz),(dx,dy,dz)=rays(B)
 # Flank, roof shoulder and longitudinal end cap share a metric shell.
 dep=(.885-cx)/dx.clamp_max(-.06)
 if view!=3:
    sign=1 if view==2 else -1
    end=(2.24-cz*sign)/(dz*sign).clamp_max(-.08)
    dep=t.maximum(dep,end)
 roof=smooth((cy+dep*dy-.9)/.48);dep=dep+roof*.29
 X=cx+dep*dx;Y=cy+dep*dy;Z=cz+dep*dz
 u,v,z=[a*X+b*Y+c*Z+e for a,b,c,e in P0.tolist()]
 return u/z,v/z
def wheel(frame,P,j,p,omega,occlude):
 w=wheels[j];angle=p['steer'] if not j else 0.
 angle=math.atan2(math.sin(angle),math.cos(angle)-.86/2.8*math.sin(angle))
 phase=p['phases'][j];load=p['loads'][2*j];susp=(4100-load)/245000.
 center=np.array([.8655,.34162+susp,1.4-2.8*j])
 def basis(P,angle):
    mid=xy(P,center)
    end=xy(P,center+np.array([[-math.sin(angle),0,-math.cos(angle)],[0,-1,0],[-math.cos(angle),0,math.sin(angle)]])*.335)
    return mid,(end-mid).T
 mid,M=basis(P,angle);old,N=basis(P0,0.)
 cx,cy,rx,ry,deg=w['outer']
 bias=np.array([cx,cy])-old;ax=np.radians(deg)
 # Convert angular ellipse to a local down and longitudinal basis.
 Q=np.array([[np.cos(ax),-np.sin(ax)],[np.sin(ax),np.cos(ax)]])@np.diag([rx,ry])
 align=np.arctan2(N[1,0],N[0,0])-ax
 Q=Q@np.array([[np.cos(align),-np.sin(align)],[np.sin(align),np.cos(align)]])
 L=M[:,:2]@np.linalg.inv(N[:,:2]);A=L@Q
 wx,wy=mid+L@bias;ix,iy=int(wx)-120,int(wy)-120
 assert 0<=ix<=1040 and 0<=iy<=480,(ix,iy)
 u=xx+(ix-wx);v=yy+(iy-wy)
 (a,b),(c,e)=np.linalg.inv(A).tolist();U=u*a+v*b;V=u*c+v*e
 # Bulge at the bottom of a loaded wheel. Swept tread cylinder behind it.
 U=U/(1+.031*(load/4100)*sat((V-.62)*3));R=(U*U+V*V+1e-6).sqrt()
 tx,ty=np.linalg.inv(A)@M[:,2]*.545
 k=sat((tx*U+ty*V)/max(.0001,tx*tx+ty*ty))
 rimdist=t.sqrt(sq(U-k*tx)+sq(V-k*ty)+1e-6)
 radius=1+load/245000/.33*.70
 mask=sat((radius-rimdist)*58+.37)*sat((1.002-(v/np.linalg.norm(A[1])))*55+.6)
 n=11;aperture=min(exposure*omega,.118) if exposure<.003 else exposure*omega
 angles=phase+(t.arange(n,device='cuda')[:,None,None]-(n-1)*.5)*aperture/n
 ca,sa=t.cos(angles),t.sin(angles)
 X=U*87.3;G=V*87.3;uu=ca*X-sa*G;vv=sa*X+ca*G
 cx,cy=[(249.,310.),(989.,309.)][j]
 rot=tex(source,cx+uu.reshape(-1,240),cy+vv.reshape(-1,240)).reshape(3,n,240,240).mean(1)
 side=tex(source,cx+X,cy+G)
 face=smooth((R-.78)/.067)
 rubber=side*.57+rot*.43
 rubber=rubber*(1-sat((R-.937)*24))+sat((R-.937)*24)*18.
 rot=rot*(1-face)+rubber*face
 rot*=1-.46*sat((-V-.61)*2.6)-.38*sat((V-.73)*3.7)+.066*math.cos(p['X']*.36+j)
 tread=16+4*t.sin(k*27)+2*t.sin(k*49)-7*sat(V)
 m=smooth((radius-R)*31);col=rot*m+tread*(1-m)
 mask*=1-occlude[iy:iy+240,ix:ix+240]*smooth((.55-V)*3)*smooth((R-.83)*8)
 roi=frame[:,iy:iy+240,ix:ix+240];roi.copy_(roi*(1-mask)+col*mask)
 return dict(hub=[wx,wy],axes=A.tolist(),phase=phase,aperture=aperture,steer=angle,foot=(mid+L@bias+A@(A[1]/np.linalg.norm(A[1]))).tolist())
def render(i):
 P,B,p=pose(i);X=p['X'];Y=p['Y'];v=p['speed'];yaw=p['yaw'];beta=p['beta'];s=math.sin(yaw);c=math.cos(yaw)
 (cx,cy,cz),(dx,dy,dz)=rays(P)
 ux,uy=c*dz-s*dx,s*dz+c*dx
 mx,my=X+c*cz-s*cx,Y+s*cz+c*cx
 D=((-28-my)/uy.clamp_max(-.02)).clamp(9,240)
 dep=(cy/(-dy).clamp_min(.002)).minimum(D)
 gx=mx+dep*ux;gy=my+dep*uy
 localZ=cz+dep*dz;localX=cx+dep*dx
 # Hangars in world space. Extend the airfield beyond either end of the source plate.
 fu=(45-(mx+D*ux)+176)*42;fv=896-(cy+D*dy)*56
 slab=tex(wall,fu,fv.clamp(0,895),'border')
 sky=tex(probe,1600+ux*370,77+dy*220)
 slab=t.lerp(slab,sky,smooth((D-65)/130)*.64)
 ground=smooth((-(cy+D*dy)+.08)/.36)
 tx=4200-gx*140;ty=630-gy*50
 q=min(2.999,max(0,(v*.005*140-3)/10));j=int(q)
 street=t.lerp(tex(streets[j],tx,ty,'reflection'),tex(streets[j+1],tx,ty,'reflection'),q-j)
 grain=tex(road,tx,ty,'reflection').mean(0)-90
 street=street+grain*.18
 fade=sat((dep-11)/38.)
 street=street*(1-.21*fade)+slab*.21*fade
 # A weathered white runway stripe and twin taxi markings, fixed in metres.
 line=gy+3.4-.021*gx
 dash=smooth((2.25-((gx+6)%12-6).abs())/.24)
 dash*=smooth((.16-line.abs())*23)
 taxi=smooth((.092-(((gy-3.22+.027*gx)%14-7).abs()-.15).abs())*28)
 sep=smooth((.14-((gx+.26*gy+4)%8-4).abs())*7)
 street*=1-.155*sep
 if stage in (3,5,6):
    for a0 in trails:
        off,burn=tex(a0,400+gx*100,gy*0)
        lane=t.exp(-sq((gy-off)/.142))
        street*=1-lane*burn*smooth((-1.31-localZ)*7)*.51
    # Nominal scrub rubber streaks are attached to measured slip, never drawn ahead.
 stripe=smooth((.077-((gy-1.5+gx*.031)%6-3).abs())*29)
 street+=stripe*26*sat((30-dep)*.13)
 street+=((dash*83)[None]+taxi*gpu([4,61,84])[:,None,None])*(.77+.018*grain).clamp(.4,1.)*(1-fade)
 # Distant reflections and damp contact shadow cast by the same car.
 street+=(tex(wall,(176+45-gx)*42,802-gy*4,'reflection')-105)*.084
 shadow=t.exp(-sq(sq(localZ/2.32))-sq(localX/1.41))
 street*=1-.74*shadow-.42*t.exp(-sq((localZ.abs()-1.4)/.33)-sq((localX.abs()-.86)/.34))
 back=t.lerp(slab,street,ground)
 U,V=chart(B);obj=tex(chassis,U,V,'zeros')
 rgb,a,gl,paint,lamp,bloom=obj[:3],*obj[3:]
 env=tex(wall,(176+45-X)*42+(U-770)*1.28+92*t.sin(V*.034),720+82*t.sin(V*.046)+.04*(U-770),'reflection')
 shine=tex(probe,1450+(U-768)*.54-X*22+700*yaw,114+29*t.sin((V-605)*.068),'reflection')
 rgb=rgb+paint*((env-97)*.166+(shine-122)*.092)+gl*((slab-90)*.19+(env-95)*.14)
 rgb*=1+.043*math.sin(X*.29)
 if view!=2:rgb=rgb+gpu([14,22,192])[:,None,None]*p['brake']*(lamp+bloom*.74)
 else:rgb+=lamp*53
 rgb=rgb.clamp(5,255)
 a=a*.76+.24*F.avg_pool2d(a[None,None],3,1,1)[0,0]
 out=t.lerp(back,rgb,a)
 occlude=tex(cover,U,V,'zeros')[0]
 p['wheels']=[]
 for j in [0,1]:
    k=8+j*2;omega=(trace[i+1,k]-trace[i,k])*120
    wh=wheel(out,P,j,p,float(omega),occlude);p['wheels'].append(wh)
    fx,fy=wh['foot'];rr=wh['axes'][1][1]
    u=(x-fx)/rr;g=(y-fy)/rr
    shadow=t.exp(-sq(u/.58)-sq(g/.104))*.5+t.exp(-sq(u/1.03)-sq((g-.24)/.56))*.23
    out*=1-shadow*smooth((g+.046)*25)
    aft=sat(u*1.25)*t.exp(-u.clamp_min(0)*.57-sq((g+.105*u)/(.115+.13*u.clamp_min(0))))
    out+=aft*(1-a*.91)*(.65+abs(beta)*9*j)*(v/26)**1.3*29*(.94+.011*grain)
 out=out*(1-.05*(sq((x-640)/640)+sq((y-360)/360)))+1.4+t.randn_like(x)*1.09
 return out.clamp_(0,255).round().byte().permute(1,2,0).contiguous().cpu().numpy(),p
def run():
 t.manual_seed(117)
 if mode=='test':
    for i in [0,120,240,360,479]:
        a,p=render(i);cv.imwrite(str(d/f'{name}-{i}.jpg'),a,[1,95])
    return
 cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-f','rawvideo','-pixel_format','bgr24','-video_size','1280x720','-framerate','120','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-threads','3','-movflags','faststart','-y',str(d/f'{name}.mp4')]
 proc=sp.Popen(cmd,stdin=sp.PIPE)
 log=[]
 try:
    for i in range(480):
        a,p=render(i);proc.stdin.write(a.tobytes());log.append(p)
 finally:proc.stdin.close()
 assert proc.wait()==0
 meta=dict(stage=stage,driver=t.cuda.get_device_name(),torch=t.__version__,seconds=time.monotonic()-start,view=view,gain=gain,exposure=exposure,frames=log)
 (d/f'{name}.json').write_text(json.dumps(meta))
if __name__=='__main__':run()
